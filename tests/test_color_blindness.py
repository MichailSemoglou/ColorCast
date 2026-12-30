"""Tests for color-blindness simulation, error maps, and Daltonization."""

from typing import get_args

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from skimage import color as skcolor

from colorcast.analysis.appearance import ICtCpSpace
from colorcast.analysis.daltonization import (
    _compute_chromaticity_weight,
    apply_daltonization,
    daltonize,
)
from colorcast.analysis.error_map import (
    ErrorMap,
    get_error_map,
    plot_error_heatmap,
    summarize_error_map,
)
from colorcast.processing.simulation import (
    SUPPORTED_DEFICIENCIES,
    ColorBlindSimulator,
    DeficiencyType,
)


def _make_error_map(
    chroma_error,
    signed_chroma_ab=None,
    *,
    signed=None,
    absolute=None,
) -> ErrorMap:
    chroma_error_array = np.asarray(chroma_error, dtype=np.float32)
    height, width = chroma_error_array.shape
    if signed_chroma_ab is None:
        chroma_ab_array = np.zeros((height, width, 2), dtype=np.float32)
    else:
        chroma_ab_array = np.asarray(signed_chroma_ab, dtype=np.float32)
    if signed is None:
        signed_array = np.zeros((height, width, 3), dtype=np.float32)
    else:
        signed_array = np.asarray(signed, dtype=np.float32)
    if absolute is None:
        absolute_array = np.abs(signed_array).astype(np.float32)
    else:
        absolute_array = np.asarray(absolute, dtype=np.float32)
    return ErrorMap(
        signed=signed_array,
        absolute=absolute_array,
        chroma_error=chroma_error_array,
        signed_chroma_ab=chroma_ab_array,
        orig_l_star=np.zeros((height, width), dtype=np.float32),
    )


def _suptitle_text(fig):
    """Return the figure suptitle text on Matplotlib 3.5 and newer."""
    getter = getattr(fig, "get_suptitle", None)
    if callable(getter):
        return getter()
    suptitle = getattr(fig, "_suptitle", None)
    return "" if suptitle is None else suptitle.get_text()


class TestColorBlindSimulator:
    """Tests for ColorBlindSimulator."""

    @pytest.fixture
    def simulator(self):
        return ColorBlindSimulator()

    @pytest.fixture
    def rgb_image(self):
        return np.random.default_rng(0).random((32, 32, 3)).astype(np.float32)

    @pytest.mark.parametrize("deficiency", ["protanopia", "deuteranopia", "tritanopia"])
    def test_transform_returns_correct_shape_and_range(self, simulator, rgb_image, deficiency):
        result = simulator.transform_color_space(rgb_image, deficiency)

        assert result.shape == rgb_image.shape
        assert result.dtype == np.float32
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)
        assert np.all(np.isfinite(result))

    @pytest.mark.parametrize("deficiency", ["protanopia", "deuteranopia", "tritanopia"])
    def test_uint8_input_matches_float_equivalent(self, simulator, deficiency):
        rng = np.random.default_rng(5)
        image = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
        result = simulator.transform_color_space(image, deficiency)
        expected = simulator.transform_color_space(
            image.astype(np.float32) / 255.0,
            deficiency,
        )

        assert result.dtype == np.float32
        np.testing.assert_allclose(result, expected, atol=1e-6)

    def test_unknown_deficiency_raises(self, simulator, rgb_image):
        with pytest.raises(ValueError, match="Unknown deficiency type"):
            simulator.transform_color_space(rgb_image, "achromatopsia")

    @pytest.mark.parametrize(
        "bad_shape",
        [(16, 16), (16, 16, 1), (16, 16, 4)],
        ids=["grayscale-2d", "single-channel", "rgba"],
    )
    def test_non_rgb_shape_raises(self, simulator, bad_shape):
        image = np.zeros(bad_shape, dtype=np.float32)

        with pytest.raises(ValueError, match="shape.*\\(H, W, 3\\)"):
            simulator.transform_color_space(image, "deuteranopia")

    def test_supported_deficiencies_single_source(self):
        """The alias, the runtime tuple, and the projection registry stay in sync."""
        assert set(SUPPORTED_DEFICIENCIES) == set(get_args(DeficiencyType))
        assert set(SUPPORTED_DEFICIENCIES) == set(ColorBlindSimulator._PROJECTION)

    def test_uniform_gray_is_preserved(self, simulator):
        gray = np.full((16, 16, 3), 0.5, dtype=np.float32)
        result = simulator.transform_color_space(gray, "deuteranopia")
        np.testing.assert_allclose(result, gray, atol=1e-5)

    def test_simulation_changes_colorful_image(self, simulator, rgb_image):
        simulated = simulator.transform_color_space(rgb_image, "deuteranopia")
        assert not np.allclose(simulated, rgb_image, atol=1e-3)

    @pytest.mark.parametrize("deficiency", ["protanopia", "deuteranopia", "tritanopia"])
    def test_white_and_gray_are_preserved(self, simulator, deficiency):
        """Achromatic inputs must map to themselves (white-point invariant)."""
        white = np.ones((8, 8, 3), dtype=np.float32)
        gray = np.full((8, 8, 3), 0.5, dtype=np.float32)

        for neutral in [white, gray]:
            simulated = simulator.transform_color_space(neutral, deficiency)
            np.testing.assert_allclose(
                simulated,
                neutral,
                atol=1e-5,
                err_msg=f"{deficiency} does not preserve achromatic input",
            )

    def test_uint16_matches_normalized_float(self, simulator):
        """Full-range uint16 input must produce the same simulation as its
        float32 equivalent, confirming normalize_to_float32 scales by 65535."""
        rng = np.random.default_rng(42)
        float_img = rng.random((16, 16, 3)).astype(np.float32)
        uint16_img = (float_img * 65535).astype(np.uint16)

        result_float = simulator.transform_color_space(float_img, "deuteranopia")
        result_uint16 = simulator.transform_color_space(uint16_img, "deuteranopia")

        np.testing.assert_allclose(result_uint16, result_float, atol=5e-4)


class TestErrorMap:
    """Tests for error map computation."""

    @pytest.fixture
    def rgb_image(self):
        return np.random.default_rng(1).random((32, 32, 3)).astype(np.float32)

    def test_zero_error_for_identical_images(self, rgb_image):
        error_map = get_error_map(rgb_image, rgb_image)

        assert isinstance(error_map, ErrorMap)
        np.testing.assert_array_almost_equal(error_map.signed, 0.0, decimal=5)
        np.testing.assert_array_almost_equal(error_map.absolute, 0.0, decimal=5)
        np.testing.assert_array_almost_equal(error_map.chroma_error, 0.0, decimal=4)
        np.testing.assert_array_almost_equal(error_map.signed_chroma_ab, 0.0, decimal=4)

    def test_error_map_shapes_and_types(self, rgb_image):
        simulator = ColorBlindSimulator()
        simulated = simulator.transform_color_space(rgb_image, "deuteranopia")
        error_map = get_error_map(rgb_image, simulated)

        assert error_map.signed.shape == rgb_image.shape
        assert error_map.absolute.shape == rgb_image.shape
        assert error_map.chroma_error.shape == rgb_image.shape[:2]
        assert error_map.signed_chroma_ab.shape == (rgb_image.shape[0], rgb_image.shape[1], 2)
        assert error_map.orig_l_star.shape == rgb_image.shape[:2]

        assert error_map.signed.dtype == np.float32
        assert error_map.absolute.dtype == np.float32
        assert error_map.chroma_error.dtype == np.float32
        assert error_map.signed_chroma_ab.dtype == np.float32
        assert error_map.orig_l_star.dtype == np.float32

    def test_single_pixel_known_values(self):
        original = np.array([[[0.2, 0.4, 0.6]]], dtype=np.float32)
        simulated = np.array([[[0.6, 0.4, 0.2]]], dtype=np.float32)
        error_map = get_error_map(original, simulated, compute_dE00=True)

        expected_signed = original - simulated
        np.testing.assert_allclose(error_map.signed, expected_signed)
        np.testing.assert_allclose(error_map.absolute, np.abs(expected_signed))

        orig_lab = skcolor.rgb2lab(original)
        sim_lab = skcolor.rgb2lab(simulated)
        expected_ab = np.stack(
            [
                (orig_lab[..., 1] - sim_lab[..., 1]).astype(np.float32),
                (orig_lab[..., 2] - sim_lab[..., 2]).astype(np.float32),
            ],
            axis=-1,
        )
        np.testing.assert_allclose(
            error_map.signed_chroma_ab,
            expected_ab,
            rtol=1e-5,
            atol=1e-5,
        )
        expected_chroma = np.sqrt(expected_ab[..., 0] ** 2 + expected_ab[..., 1] ** 2)
        np.testing.assert_allclose(
            error_map.chroma_error,
            expected_chroma,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            error_map.orig_l_star,
            orig_lab[..., 0].astype(np.float32),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_chroma_error_non_negative(self, rgb_image):
        simulator = ColorBlindSimulator()
        simulated = simulator.transform_color_space(rgb_image, "deuteranopia")
        error_map = get_error_map(rgb_image, simulated)

        assert np.all(error_map.chroma_error >= 0.0)
        assert np.all(error_map.absolute >= 0.0)

    def test_compute_dE00_optional_output(self, rgb_image):
        simulator = ColorBlindSimulator()
        simulated = simulator.transform_color_space(rgb_image, "deuteranopia")

        error_map_default = get_error_map(rgb_image, simulated)
        error_map_enabled = get_error_map(rgb_image, simulated, compute_dE00=True)

        assert error_map_default.chroma_error_dE00 is None
        assert error_map_enabled.chroma_error_dE00.shape == rgb_image.shape[:2]
        assert error_map_enabled.chroma_error_dE00.dtype == np.float32
        assert np.isfinite(error_map_enabled.chroma_error_dE00).all()
        assert np.all(error_map_enabled.chroma_error_dE00 >= 0.0)

        identical = np.array([[[0.2, 0.1, 0.3]]], dtype=np.float32)
        identical_error_map = get_error_map(identical, identical, compute_dE00=True)
        np.testing.assert_array_equal(
            identical_error_map.chroma_error_dE00,
            np.zeros((1, 1), dtype=np.float32),
        )

        original = np.array([[[0.2, 0.1, 0.3]]], dtype=np.float32)
        simulated_pair = np.array([[[0.8, 0.2, 0.1]]], dtype=np.float32)
        orig_lab = skcolor.rgb2lab(original)
        sim_lab = skcolor.rgb2lab(simulated_pair)
        orig_lab[:, :, 0] = 50.0
        sim_lab[:, :, 0] = 50.0
        expected = skcolor.deltaE_ciede2000(orig_lab, sim_lab).astype(np.float32)

        pair_error_map = get_error_map(original, simulated_pair, compute_dE00=True)
        np.testing.assert_allclose(pair_error_map.chroma_error_dE00, expected, rtol=1e-5, atol=1e-5)

    def test_preferred_metric_priority(self, rgb_image):
        simulator = ColorBlindSimulator()
        simulated = simulator.transform_color_space(rgb_image, "deuteranopia")

        base = get_error_map(rgb_image, simulated)
        assert base.preferred_metric() is base.chroma_error

        with_de00 = get_error_map(rgb_image, simulated, compute_dE00=True)
        assert with_de00.preferred_metric() is with_de00.chroma_error_dE00

        space = ICtCpSpace()
        with_appearance = get_error_map(
            rgb_image,
            simulated,
            compute_dE00=False,
            appearance=space,
        )
        assert with_appearance.appearance_delta_name == "ICtCp"
        expected_delta = space.delta_E(rgb_image, simulated).values
        np.testing.assert_allclose(with_appearance.appearance_delta, expected_delta)
        assert with_appearance.preferred_metric() is with_appearance.appearance_delta

    def test_shape_mismatch_raises(self, rgb_image):
        other = np.zeros((16, 16, 3), dtype=np.float32)

        with pytest.raises(ValueError, match="Shape mismatch"):
            get_error_map(rgb_image, other)

    def test_non_rgb_raises(self):
        gray = np.zeros((32, 32), dtype=np.float32)

        with pytest.raises(ValueError, match="Expected.*3"):
            get_error_map(gray, gray)

    def test_summary_statistics_known_answer(self):
        ce = np.array([[0.0, 1.0, 2.0]], dtype=np.float32)
        signed = np.full((1, 3, 3), 0.5, dtype=np.float32)
        error_map = _make_error_map(ce, signed=signed)
        stats = summarize_error_map(error_map)

        assert set(stats.keys()) == {
            "mean_chroma_error",
            "max_chroma_error",
            "p95_chroma_error",
            "mean_rgb_error",
            "max_rgb_error",
        }
        assert stats["mean_chroma_error"] == pytest.approx(1.0)
        assert stats["max_chroma_error"] == pytest.approx(2.0)
        assert stats["p95_chroma_error"] == pytest.approx(1.9, rel=1e-5)
        assert stats["mean_rgb_error"] == pytest.approx(1.5)
        assert stats["max_rgb_error"] == pytest.approx(1.5)

    def test_plot_error_heatmap_with_images(self):
        original = np.array([[[0.2, 0.4, 0.6]]], dtype=np.float32)
        simulated = np.array([[[0.6, 0.4, 0.2]]], dtype=np.float32)
        error_map = get_error_map(original, simulated)
        fig = plot_error_heatmap(error_map, original, simulated)
        try:
            assert _suptitle_text(fig) == "Color-Blindness Error Map"
            titled_axes = [ax for ax in fig.axes if ax.get_title()]
            assert len(titled_axes) == 4
            assert titled_axes[0].get_title() == "Original"
            assert titled_axes[1].get_title() == "Simulated"
            assert titled_axes[2].get_title().startswith("Chromaticity Error")
            assert titled_axes[3].get_title().startswith("Total RGB Magnitude")
            np.testing.assert_allclose(
                np.asarray(titled_axes[2].images[0].get_array()),
                error_map.chroma_error,
            )
            np.testing.assert_allclose(
                np.asarray(titled_axes[3].images[0].get_array()),
                error_map.absolute.sum(axis=2),
            )
            np.testing.assert_allclose(
                np.asarray(titled_axes[0].images[0].get_array()),
                original,
            )
            np.testing.assert_allclose(
                np.asarray(titled_axes[1].images[0].get_array()),
                simulated,
            )
        finally:
            plt.close(fig)

    def test_plot_error_heatmap_without_images(self):
        original = np.array([[[0.2, 0.4, 0.6]]], dtype=np.float32)
        simulated = np.array([[[0.6, 0.4, 0.2]]], dtype=np.float32)
        error_map = get_error_map(original, simulated)
        fig = plot_error_heatmap(error_map)
        try:
            titled_axes = [ax for ax in fig.axes if ax.get_title()]
            assert len(titled_axes) == 2
            assert titled_axes[0].get_title().startswith("Chromaticity Error")
            assert titled_axes[1].get_title().startswith("Total RGB Magnitude")
        finally:
            plt.close(fig)


class TestDaltonization:
    """Tests for Daltonization."""

    @pytest.fixture
    def rgb_image(self):
        return np.random.default_rng(2).random((32, 32, 3)).astype(np.float32)

    @pytest.mark.parametrize("deficiency", ["protanopia", "deuteranopia", "tritanopia"])
    def test_daltonize_zero_intensity_returns_simulation_baseline(self, rgb_image, deficiency):
        simulated = ColorBlindSimulator().transform_color_space(rgb_image, deficiency)
        result = daltonize(rgb_image, deficiency, intensity=0.0)

        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, simulated)

    def test_intensity_zero_contract_matches_apply_daltonization(self, rgb_image):
        simulator = ColorBlindSimulator()
        simulated = simulator.transform_color_space(rgb_image, "deuteranopia")
        error_map = get_error_map(rgb_image, simulated)

        wrapped_zero = daltonize(rgb_image, "deuteranopia", intensity=0.0)
        np.testing.assert_array_equal(wrapped_zero, simulated)

        apply_simulated_zero = apply_daltonization(
            rgb_image,
            error_map,
            "deuteranopia",
            intensity=0.0,
            simulated_img=simulated,
        )
        np.testing.assert_array_equal(apply_simulated_zero, simulated)

        apply_original_zero = apply_daltonization(
            rgb_image,
            error_map,
            "deuteranopia",
            intensity=0.0,
        )
        np.testing.assert_allclose(apply_original_zero, rgb_image, atol=1e-6)

    @pytest.mark.parametrize("deficiency", ["protanopia", "deuteranopia", "tritanopia"])
    def test_daltonize_output_range_and_changes_baseline(self, rgb_image, deficiency):
        simulator = ColorBlindSimulator()
        simulated = simulator.transform_color_space(rgb_image, deficiency)
        result = daltonize(rgb_image, deficiency, intensity=1.0)

        assert result.shape == rgb_image.shape
        assert result.dtype == np.float32
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)
        assert np.all(np.isfinite(result))
        assert not np.allclose(result, simulated, atol=1e-3)

    @pytest.mark.parametrize("bad_intensity", [float("nan"), np.float32("nan")])
    def test_nan_intensity_raises(self, rgb_image, bad_intensity):
        simulator = ColorBlindSimulator()
        simulated = simulator.transform_color_space(rgb_image, "deuteranopia")
        error_map = get_error_map(rgb_image, simulated)

        with pytest.raises(ValueError, match="NaN"):
            daltonize(rgb_image, "deuteranopia", intensity=bad_intensity)
        with pytest.raises(ValueError, match="NaN"):
            apply_daltonization(
                rgb_image,
                error_map,
                "deuteranopia",
                intensity=bad_intensity,
            )

    def test_intensity_is_clipped_after_validation(self, rgb_image):
        simulator = ColorBlindSimulator()
        simulated = simulator.transform_color_space(rgb_image, "deuteranopia")
        error_map = get_error_map(rgb_image, simulated)

        full = daltonize(rgb_image, "deuteranopia", intensity=1.0)
        np.testing.assert_array_equal(
            daltonize(rgb_image, "deuteranopia", intensity=4.0),
            full,
        )
        np.testing.assert_array_equal(
            daltonize(rgb_image, "deuteranopia", intensity=-0.5),
            simulated,
        )

        full_apply = apply_daltonization(
            rgb_image,
            error_map,
            "deuteranopia",
            intensity=1.0,
            simulated_img=simulated,
        )
        over_apply = apply_daltonization(
            rgb_image,
            error_map,
            "deuteranopia",
            intensity=2.5,
            simulated_img=simulated,
        )
        under_apply = apply_daltonization(
            rgb_image,
            error_map,
            "deuteranopia",
            intensity=-1.0,
            simulated_img=simulated,
        )
        np.testing.assert_array_equal(over_apply, full_apply)
        np.testing.assert_array_equal(under_apply, simulated)

    def test_daltonize_zero_intensity_unknown_deficiency_raises(self, rgb_image):
        with pytest.raises(ValueError, match="Unknown deficiency type"):
            daltonize(rgb_image, "achromatopsia", intensity=0.0)

    def test_daltonize_unknown_deficiency_raises(self, rgb_image):
        with pytest.raises(ValueError, match="Unknown deficiency type"):
            daltonize(rgb_image, "achromatopsia")

    def test_apply_daltonization_with_error_map(self, rgb_image):
        simulator = ColorBlindSimulator()
        simulated = simulator.transform_color_space(rgb_image, "deuteranopia")
        error_map = get_error_map(rgb_image, simulated)

        result = apply_daltonization(rgb_image, error_map, "deuteranopia", intensity=0.8)

        assert result.shape == rgb_image.shape
        assert result.dtype == np.float32
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)
        assert np.all(np.isfinite(result))
        assert not np.allclose(result, simulated, atol=1e-3)

    def test_apply_daltonization_changes_image(self, rgb_image):
        simulator = ColorBlindSimulator()
        simulated = simulator.transform_color_space(rgb_image, "deuteranopia")
        error_map = get_error_map(rgb_image, simulated)

        result = apply_daltonization(rgb_image, error_map, "deuteranopia", intensity=1.0)
        assert not np.allclose(result, rgb_image, atol=1e-3)

    @pytest.mark.parametrize(
        ("deficiency", "ab_error", "expected_shift"),
        [
            ("deuteranopia", (10.0, 0.0), (0.0, 3.5)),
            ("protanopia", (10.0, 0.0), (0.0, 4.0)),
            ("tritanopia", (0.0, 10.0), (3.5, 0.0)),
        ],
    )
    def test_apply_daltonization_additive_lab_shift_known_answer(
        self, deficiency, ab_error, expected_shift
    ):
        gray = np.full((2, 2, 3), 0.5, dtype=np.float32)
        chroma_ab = np.zeros((2, 2, 2), dtype=np.float32)
        chroma_ab[..., 0] = ab_error[0]
        chroma_ab[..., 1] = ab_error[1]
        error_map = _make_error_map(
            np.ones((2, 2), dtype=np.float32),
            chroma_ab,
            signed=np.full((2, 2, 3), 0.25, dtype=np.float32),
        )

        result = apply_daltonization(gray, error_map, deficiency, intensity=1.0)

        expected_lab = skcolor.rgb2lab(gray)
        expected_lab[..., 1] += expected_shift[0]
        expected_lab[..., 2] += expected_shift[1]
        expected = np.clip(skcolor.lab2rgb(expected_lab), 0.0, 1.0).astype(np.float32)
        np.testing.assert_allclose(result, expected, atol=1e-6)
        np.testing.assert_allclose(
            skcolor.rgb2lab(result)[..., 0],
            skcolor.rgb2lab(gray)[..., 0],
            atol=1e-3,
        )

    def test_apply_daltonization_scales_shift_with_intensity(self):
        gray = np.full((2, 2, 3), 0.5, dtype=np.float32)
        chroma_ab = np.zeros((2, 2, 2), dtype=np.float32)
        chroma_ab[..., 0] = 10.0
        error_map = _make_error_map(np.ones((2, 2), dtype=np.float32), chroma_ab)

        result = apply_daltonization(gray, error_map, "deuteranopia", intensity=0.5)

        expected_lab = skcolor.rgb2lab(gray)
        expected_lab[..., 2] += 0.35 * 10.0 * 0.5
        expected = np.clip(skcolor.lab2rgb(expected_lab), 0.0, 1.0).astype(np.float32)
        np.testing.assert_allclose(result, expected, atol=1e-6)

    def test_tritanopia_correction_changes_simulation_baseline(self):
        image = np.zeros((16, 16, 3), dtype=np.float32)
        image[:, :, 2] = 1.0
        simulated = ColorBlindSimulator().transform_color_space(image, "tritanopia")
        corrected = daltonize(image, "tritanopia", intensity=1.0)

        assert corrected.dtype == np.float32
        assert np.all((corrected >= 0.0) & (corrected <= 1.0))
        assert not np.allclose(corrected, simulated, atol=1e-3)


class TestDaltonizationGuards:
    """Regression tests for Daltonization and error-map input validation."""

    @pytest.fixture
    def rgb_image(self):
        return np.random.default_rng(3).random((32, 32, 3)).astype(np.float32)

    @staticmethod
    def _empty_error_map() -> ErrorMap:
        return ErrorMap(
            signed=np.empty((0, 0, 3), dtype=np.float32),
            absolute=np.empty((0, 0, 3), dtype=np.float32),
            chroma_error=np.empty((0, 0), dtype=np.float32),
            signed_chroma_ab=np.empty((0, 0, 2), dtype=np.float32),
            orig_l_star=np.empty((0, 0), dtype=np.float32),
        )

    def test_apply_daltonization_shape_mismatch_raises(self, rgb_image):
        """An error map computed for a different image size must be rejected."""
        simulator = ColorBlindSimulator()
        small = rgb_image[:16, :16]
        simulated = simulator.transform_color_space(small, "deuteranopia")
        mismatched = get_error_map(small, simulated)

        with pytest.raises(ValueError, match="does not match"):
            apply_daltonization(rgb_image, mismatched, "deuteranopia")

    def test_chromaticity_weight_percentile_known_answer(self):
        chroma_error = np.full((10, 10), 2.0, dtype=np.float32)
        chroma_error.flat[:5] = 1.0
        weight = _compute_chromaticity_weight(_make_error_map(chroma_error))

        expected = np.where(chroma_error == 1.0, 0.5, 1.0).astype(np.float32)
        assert weight.shape == (10, 10, 1)
        np.testing.assert_allclose(weight[..., 0], expected)

    def test_chromaticity_weight_uses_full_map_without_stride_aliasing(self):
        chroma_error = np.zeros((300, 300), dtype=np.float32)
        chroma_error[:, 1::2] = 1.0
        weight = _compute_chromaticity_weight(_make_error_map(chroma_error))

        np.testing.assert_array_equal(weight[..., 0], chroma_error)
        assert weight[0, 0, 0] == 0.0
        assert weight[0, 1, 0] == 1.0

    def test_chromaticity_weight_zero_map_returns_zeros(self):
        chroma_error = np.zeros((4, 3), dtype=np.float32)
        weight = _compute_chromaticity_weight(_make_error_map(chroma_error))
        assert weight.shape == (4, 3, 1)
        np.testing.assert_array_equal(weight, 0.0)

    def test_chromaticity_weight_empty_error_map_raises(self):
        with pytest.raises(ValueError, match="empty"):
            _compute_chromaticity_weight(self._empty_error_map())

    def test_summarize_error_map_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            summarize_error_map(self._empty_error_map())
