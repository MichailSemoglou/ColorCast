"""Tests for color appearance spaces and color-difference metrics."""

import numpy as np
import pytest

from colorcast.analysis.appearance import (
    CIELABSpace,
    ICtCpSpace,
    _pq_eotf_inv,
    make_appearance_space,
)
from colorcast.utils.color_utils import srgb_to_linear

WHITE = np.ones((1, 1, 3), dtype=np.float32)
BLACK = np.zeros((1, 1, 3), dtype=np.float32)
RED = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)


class TestPQTransfer:
    """Tests for the ST 2084 perceptual quantizer inverse EOTF."""

    def test_known_reference_luminance_values(self):
        values = np.array([0.0, 100.0, 10000.0], dtype=np.float64)
        result = _pq_eotf_inv(values)

        np.testing.assert_allclose(
            result,
            [7.30955903e-07, 0.508078421517399, 1.0],
            rtol=1e-6,
            atol=1e-9,
        )

    def test_negative_luminance_clamps_to_zero(self):
        negative = _pq_eotf_inv(np.array([-10.0], dtype=np.float64))
        zero = _pq_eotf_inv(np.array([0.0], dtype=np.float64))

        np.testing.assert_array_equal(negative, zero)
        assert negative[0] == pytest.approx(7.30955903e-07, rel=1e-6)


class TestCIELABSpace:
    """Tests for the CIELAB appearance backend."""

    def test_from_rgb_matches_known_primaries(self):
        space = CIELABSpace()

        white = space.from_rgb(WHITE)
        red = space.from_rgb(RED)
        black = space.from_rgb(BLACK)

        assert white.shape == (1, 1, 3)
        assert white.dtype == np.float32
        assert red.shape == (1, 1, 3)
        assert red.dtype == np.float32
        np.testing.assert_allclose(white[0, 0], [100.0, -0.002454938, 0.004653421], atol=1e-3)
        np.testing.assert_allclose(red[0, 0], [53.24059, 80.09231, 67.20275], atol=1e-3)
        np.testing.assert_allclose(black, 0.0, atol=1e-6)

    def test_from_rgb_preserves_spatial_shape(self):
        rng = np.random.default_rng(10)
        rgb = rng.random((16, 32, 3)).astype(np.float32)

        lab = CIELABSpace().from_rgb(rgb)

        assert lab.shape == (16, 32, 3)
        assert lab.dtype == np.float32
        assert np.all(np.isfinite(lab))

    @pytest.mark.parametrize(
        "metric, red_black_expected",
        [("cie76", 117.32667), ("ciede2000", 50.41123)],
    )
    def test_delta_matches_known_black_and_white_and_red(self, metric, red_black_expected):
        space = CIELABSpace(metric=metric)

        white_black = space.delta_E(WHITE, BLACK)
        black_white = space.delta_E(BLACK, WHITE)
        red_black = space.delta_E(RED, BLACK)

        assert white_black.space_name == f"CIELAB ({metric})"
        assert white_black.values.shape == (1, 1)
        assert white_black.values.dtype == np.float32
        np.testing.assert_allclose(white_black.values[0, 0], 100.0, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(black_white.values[0, 0], 100.0, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(red_black.values[0, 0], red_black_expected, rtol=1e-5, atol=1e-4)

    @pytest.mark.parametrize("metric", ["cie76", "ciede2000"])
    def test_delta_is_symmetric_and_zero_for_identical_images(self, metric):
        rng = np.random.default_rng(11)
        first = rng.random((6, 5, 3)).astype(np.float32)
        second = rng.random((6, 5, 3)).astype(np.float32)
        space = CIELABSpace(metric=metric)

        forward = space.delta_E(first, second)
        reverse = space.delta_E(second, first)
        identical = space.delta_E(first, first)

        assert forward.values.shape == (6, 5)
        assert forward.values.dtype == np.float32
        assert forward.space_name == f"CIELAB ({metric})"
        np.testing.assert_allclose(forward.values, reverse.values, rtol=1e-5, atol=1e-5)
        assert np.all(identical.values >= 0.0)
        assert np.max(identical.values) < 1e-5

    def test_from_rgb_does_not_mutate_input(self):
        rgb = np.array([[[0.2, 0.4, 0.6]]], dtype=np.float64)
        original = rgb.copy()

        _ = CIELABSpace().from_rgb(rgb)

        np.testing.assert_array_equal(rgb, original)

    @pytest.mark.parametrize(
        "bad_rgb",
        [
            np.array([[[-0.01, 0.0, 0.0]]], dtype=np.float32),
            np.array([[[1.01, 0.0, 0.0]]], dtype=np.float32),
        ],
    )
    def test_from_rgb_rejects_out_of_range_values(self, bad_rgb):
        with pytest.raises(ValueError, match=r"CIELABSpace\.from_rgb.*\[0, 1\]"):
            CIELABSpace().from_rgb(bad_rgb)

    def test_delta_rejects_invalid_inputs_in_either_position(self):
        space = CIELABSpace()
        bad = np.array([[[0.5, 0.5, 1.2]]], dtype=np.float32)
        nan_image = np.array([[[np.nan, 0.0, 0.0]]], dtype=np.float32)

        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            space.delta_E(bad, WHITE)
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            space.delta_E(WHITE, bad)
        with pytest.raises(ValueError, match="finite"):
            space.delta_E(nan_image, WHITE)

    def test_metric_names_are_normalized_and_distinct(self):
        default = CIELABSpace()
        cie76 = CIELABSpace(metric="CIE76")

        assert default.name == "CIELAB (ciede2000)"
        assert cie76.name == "CIELAB (cie76)"
        assert cie76.metric == "cie76"
        assert default.name != cie76.name

    def test_rejects_unknown_metric(self):
        with pytest.raises(ValueError, match="unsupported metric"):
            CIELABSpace(metric="unknown")


class TestICtCpSpace:
    """Tests for the ITU-R BT.2100 ICtCp appearance backend."""

    def test_from_rgb_matches_known_primaries(self):
        space = ICtCpSpace()

        black = space.from_rgb(BLACK)
        white = space.from_rgb(WHITE)
        red = space.from_rgb(RED)

        assert black.shape == (1, 1, 3)
        assert black.dtype == np.float32
        np.testing.assert_allclose(
            black[0, 0],
            [7.3095589e-07, 0.0, 0.0],
            rtol=1e-5,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            white[0, 0],
            [0.5080784, 0.0, 0.0],
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            red[0, 0],
            [0.36380333, -0.10233135, 0.25833663],
            rtol=1e-5,
            atol=1e-5,
        )

    def test_transfer_function_controls_gray_intensity(self):
        gray = np.full((1, 1, 3), 0.5, dtype=np.float32)

        srgb = ICtCpSpace(transfer_function="srgb").from_rgb(gray)
        linear = ICtCpSpace(transfer_function="linear").from_rgb(gray)

        linear_gray = srgb_to_linear(np.array([0.5], dtype=np.float64))[0]
        expected_srgb = _pq_eotf_inv(np.array([100.0 * linear_gray]))
        expected_linear = _pq_eotf_inv(np.array([50.0]))
        assert srgb[0, 0, 0] == pytest.approx(expected_srgb[0], rel=1e-5, abs=1e-6)
        assert linear[0, 0, 0] == pytest.approx(expected_linear[0], rel=1e-5, abs=1e-6)
        assert linear[0, 0, 0] > srgb[0, 0, 0]
        np.testing.assert_allclose(srgb[0, 0, 1:], 0.0, atol=1e-6)
        np.testing.assert_allclose(linear[0, 0, 1:], 0.0, atol=1e-6)

    def test_peak_luminance_scales_white_intensity(self):
        default_white = ICtCpSpace().from_rgb(WHITE)
        bright_white = ICtCpSpace(peak_luminance=200.0).from_rgb(WHITE)
        expected = _pq_eotf_inv(np.array([200.0]))[0]

        assert bright_white[0, 0, 0] == pytest.approx(expected, rel=1e-5, abs=1e-6)
        assert bright_white[0, 0, 0] > default_white[0, 0, 0]
        np.testing.assert_allclose(bright_white[0, 0, 1:], 0.0, atol=1e-6)

    def test_delta_matches_known_white_black_and_red(self):
        space = ICtCpSpace()

        white_black = space.delta_E(WHITE, BLACK)
        red_black = space.delta_E(RED, BLACK)

        assert white_black.space_name == "ICtCp"
        assert white_black.values.shape == (1, 1)
        assert white_black.values.dtype == np.float32
        np.testing.assert_allclose(white_black.values[0, 0], 365.81592, rtol=1e-5, atol=1e-3)
        np.testing.assert_allclose(red_black.values[0, 0], 323.36584, rtol=1e-5, atol=1e-3)

    def test_delta_matches_bt2124_formula(self):
        rng = np.random.default_rng(21)
        first = rng.random((6, 7, 3)).astype(np.float32)
        second = rng.random((6, 7, 3)).astype(np.float32)
        space = ICtCpSpace()

        delta = space.delta_E(first, second)
        ic1 = space.from_rgb(first)
        ic2 = space.from_rgb(second)
        diff = ic1 - ic2
        expected = (
            720.0 * np.sqrt(diff[..., 0] ** 2 + (0.5 * diff[..., 1]) ** 2 + diff[..., 2] ** 2)
        ).astype(np.float32)

        assert delta.values.shape == (6, 7)
        assert delta.values.dtype == np.float32
        np.testing.assert_allclose(delta.values, expected, rtol=1e-5, atol=1e-4)

    def test_delta_is_symmetric_and_zero_for_identical_images(self):
        rng = np.random.default_rng(22)
        first = rng.random((8, 6, 3)).astype(np.float32)
        second = rng.random((8, 6, 3)).astype(np.float32)
        space = ICtCpSpace()

        forward = space.delta_E(first, second)
        reverse = space.delta_E(second, first)
        identical = space.delta_E(first, first)

        assert forward.values.shape == (8, 6)
        assert forward.values.dtype == np.float32
        np.testing.assert_allclose(forward.values, reverse.values, rtol=1e-5, atol=1e-5)
        assert np.all(identical.values >= 0.0)
        assert np.max(identical.values) < 1e-5

    def test_delta_is_monotonic_with_distortion(self):
        rng = np.random.default_rng(23)
        rgb = rng.random((32, 32, 3)).astype(np.float32)
        space = ICtCpSpace()

        delta_small = space.delta_E(rgb, rgb * 0.95)
        delta_large = space.delta_E(rgb, rgb * 0.80)

        assert np.mean(delta_small.values) > 0.0
        assert np.mean(delta_small.values) < np.mean(delta_large.values)

    def test_rejects_unknown_transfer_function(self):
        with pytest.raises(ValueError, match="unsupported transfer function"):
            ICtCpSpace(transfer_function="unknown")

    @pytest.mark.parametrize("peak_luminance", [0.0, -10.0])
    def test_rejects_non_positive_peak_luminance(self, peak_luminance):
        with pytest.raises(ValueError, match="peak_luminance must be positive"):
            ICtCpSpace(peak_luminance=peak_luminance)

    @pytest.mark.parametrize(
        "bad_shape",
        [(8, 8), (8, 8, 4), (3,), ()],
        ids=["grayscale-2d", "four-channels", "single-pixel-vector", "scalar"],
    )
    def test_from_rgb_rejects_non_rgb_shape(self, bad_shape):
        space = ICtCpSpace()
        with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
            space.from_rgb(np.zeros(bad_shape, dtype=np.float32))

    @pytest.mark.parametrize(
        "bad_rgb",
        [
            np.array([[["a", "b", "c"]]]),
            np.zeros((1, 1, 3), dtype=np.complex64),
        ],
        ids=["string", "complex"],
    )
    def test_from_rgb_rejects_non_numeric_data(self, bad_rgb):
        with pytest.raises(ValueError, match="expected numeric RGB data"):
            ICtCpSpace().from_rgb(bad_rgb)

    @pytest.mark.parametrize("transfer_function", ["srgb", "linear"])
    @pytest.mark.parametrize(
        "bad_rgb, message",
        [
            (np.array([[[1.5, 0.0, 0.0]]], dtype=np.float32), r"must lie in \[0, 1\]"),
            (np.array([[[-0.1, 0.0, 0.0]]], dtype=np.float32), r"must lie in \[0, 1\]"),
            (np.array([[[np.nan, 0.0, 0.0]]], dtype=np.float32), "finite"),
            (np.array([[[np.inf, 0.0, 0.0]]], dtype=np.float32), "finite"),
            (np.array([[[255, 0, 0]]], dtype=np.uint8), r"must lie in \[0, 1\]"),
        ],
        ids=["above-one", "below-zero", "nan", "infinity", "uint8-unscaled"],
    )
    def test_rejects_out_of_range_and_non_finite_inputs(self, transfer_function, bad_rgb, message):
        space = ICtCpSpace(transfer_function=transfer_function)

        with pytest.raises(ValueError, match=message):
            space.from_rgb(bad_rgb)
        with pytest.raises(ValueError, match=message):
            space.delta_E(bad_rgb, np.zeros(bad_rgb.shape, dtype=np.float32))
        with pytest.raises(ValueError, match=message):
            space.delta_E(np.zeros(bad_rgb.shape, dtype=np.float32), bad_rgb)

    @pytest.mark.parametrize("transfer_function", ["srgb", "linear"])
    def test_from_rgb_does_not_mutate_input(self, transfer_function):
        rng = np.random.default_rng(24)
        rgb = rng.random((16, 16, 3)).astype(np.float64)
        original = rgb.copy()

        result = ICtCpSpace(transfer_function=transfer_function).from_rgb(rgb)

        np.testing.assert_array_equal(rgb, original)
        assert result.shape == (16, 16, 3)
        assert result.dtype == np.float32


class TestAppearanceFactory:
    """Tests for make_appearance_space."""

    @pytest.mark.parametrize("name", ["cielab", "CIELAB", "CiELab"])
    def test_make_appearance_space_returns_cielab(self, name):
        space = make_appearance_space(name)

        assert isinstance(space, CIELABSpace)
        assert space.metric == "ciede2000"
        assert space.name == "CIELAB (ciede2000)"

    @pytest.mark.parametrize("name", ["ictcp", "ICtCp"])
    def test_make_appearance_space_returns_ictcp(self, name):
        space = make_appearance_space(name)

        assert isinstance(space, ICtCpSpace)
        assert space.transfer_function == "srgb"
        assert space.peak_luminance == 100.0
        assert space.name == "ICtCp"

    def test_make_appearance_space_rejects_unknown(self):
        with pytest.raises(ValueError, match="unsupported appearance space"):
            make_appearance_space("unknown")

    def test_space_names_are_distinct(self):
        names = {
            CIELABSpace().name,
            CIELABSpace(metric="cie76").name,
            ICtCpSpace().name,
        }
        assert names == {"CIELAB (ciede2000)", "CIELAB (cie76)", "ICtCp"}
