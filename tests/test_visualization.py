"""Tests for visualization functions."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from colorcast.analysis.visualization import (
    create_side_by_side_comparison,
    visualize_color_channels,
    visualize_method_comparison,
    visualize_transfer_result,
)


@pytest.fixture(autouse=True)
def close_figures():
    """Close all Matplotlib figures after each test to prevent resource leaks."""
    yield
    plt.close("all")


@pytest.fixture
def float_images():
    rng = np.random.default_rng(0)
    return (
        rng.random((24, 32, 3)).astype(np.float32),
        rng.random((24, 32, 3)).astype(np.float32),
        rng.random((24, 32, 3)).astype(np.float32),
    )


def _axes_by_title(fig):
    return {ax.get_title(): ax for ax in fig.axes if ax.get_title()}


def _image_array(ax):
    return np.asarray(ax.images[0].get_array())


def _suptitle_text(fig):
    """Return the figure suptitle text on Matplotlib 3.5 and newer."""
    getter = getattr(fig, "get_suptitle", None)
    if callable(getter):
        return getter()
    suptitle = getattr(fig, "_suptitle", None)
    return "" if suptitle is None else suptitle.get_text()


class TestVisualizeTransferResult:
    """Tests for visualize_transfer_result."""

    def test_float_input_layout_and_images(self, float_images):
        source, reference, result = float_images
        fig = visualize_transfer_result(
            source,
            reference,
            result,
            "Method",
            show_histograms=False,
            show_difference=False,
        )

        assert isinstance(fig, Figure)
        assert _suptitle_text(fig) == "Color Transfer Analysis"
        axes = _axes_by_title(fig)
        assert set(axes) == {"Source Image", "Reference (Style) Image", "Result (Method)"}
        np.testing.assert_allclose(_image_array(axes["Source Image"]), source)
        np.testing.assert_allclose(_image_array(axes["Reference (Style) Image"]), reference)
        np.testing.assert_allclose(_image_array(axes["Result (Method)"]), result)

    def test_float_histograms_have_known_bins(self):
        source = np.zeros((8, 8, 3), dtype=np.float32)
        reference = np.full((8, 8, 3), 0.5, dtype=np.float32)
        result = np.ones((8, 8, 3), dtype=np.float32)
        fig = visualize_transfer_result(
            source,
            reference,
            result,
            "Method",
            show_histograms=True,
            show_difference=False,
        )

        axes = _axes_by_title(fig)
        assert {
            "Red Channel Histogram",
            "Green Channel Histogram",
            "Blue Channel Histogram",
        } <= set(axes)
        red_axes = axes["Red Channel Histogram"]
        lines = red_axes.get_lines()
        assert [line.get_label() for line in lines] == ["Source", "Reference", "Result"]
        counts = [np.asarray(line.get_ydata()) for line in lines]
        assert [int(array.sum()) for array in counts] == [64, 64, 64]
        assert [int(array.argmax()) for array in counts] == [0, 25, 49]

    def test_uint8_inputs_are_normalized_for_images_and_histograms(self):
        source = np.zeros((8, 8, 3), dtype=np.uint8)
        reference = np.full((8, 8, 3), 128, dtype=np.uint8)
        result = np.full((8, 8, 3), 255, dtype=np.uint8)
        fig = visualize_transfer_result(
            source,
            reference,
            result,
            "Method",
            show_histograms=True,
            show_difference=False,
        )

        axes = _axes_by_title(fig)
        np.testing.assert_allclose(_image_array(axes["Source Image"]), 0.0)
        np.testing.assert_allclose(
            _image_array(axes["Reference (Style) Image"]),
            np.full((8, 8, 3), 128.0 / 255.0, dtype=np.float32),
            atol=1e-6,
        )
        np.testing.assert_allclose(_image_array(axes["Result (Method)"]), 1.0)

        lines = axes["Red Channel Histogram"].get_lines()
        counts = [np.asarray(line.get_ydata()) for line in lines]
        assert [int(array.sum()) for array in counts] == [64, 64, 64]
        assert [int(array.argmax()) for array in counts] == [0, 25, 49]

    def test_uint8_difference_is_normalized(self):
        source = np.full((8, 8, 3), 255, dtype=np.uint8)
        reference = np.zeros((8, 8, 3), dtype=np.uint8)
        result = np.full((8, 8, 3), 128, dtype=np.uint8)
        fig = visualize_transfer_result(
            source,
            reference,
            result,
            "Method",
            show_histograms=False,
            show_difference=True,
        )

        axes = _axes_by_title(fig)
        diff_ax = axes["Difference from Reference"]
        expected = np.full((8, 8, 3), 128.0 / 255.0, dtype=np.float32)
        np.testing.assert_allclose(_image_array(diff_ax), expected, atol=1e-6)

        hidden = [ax for ax in fig.axes if not ax.get_visible()]
        visible = [ax for ax in fig.axes if ax.get_visible()]
        assert len(hidden) == 2
        assert sum(len(ax.images) > 0 for ax in visible) == 4

    def test_float_histograms_and_difference_layout(self, float_images):
        source, reference, result = float_images
        fig = visualize_transfer_result(
            source,
            reference,
            result,
            "Method",
            show_histograms=True,
            show_difference=True,
        )

        assert isinstance(fig, Figure)
        axes = _axes_by_title(fig)
        assert "Difference from Reference" in axes
        np.testing.assert_allclose(
            _image_array(axes["Difference from Reference"]),
            np.abs(result - reference),
        )
        for title in (
            "Red Channel Histogram",
            "Green Channel Histogram",
            "Blue Channel Histogram",
        ):
            assert len(axes[title].get_lines()) == 3
        assert len(fig.axes) == 8

    def test_default_figsize_matches_content(self, float_images):
        source, reference, result = float_images
        fig = visualize_transfer_result(
            source,
            reference,
            result,
            "Method",
            show_histograms=True,
            show_difference=True,
        )
        np.testing.assert_allclose(fig.get_size_inches(), (18.0, 14.0))

    def test_custom_figsize(self, float_images):
        source, reference, result = float_images
        fig = visualize_transfer_result(
            source,
            reference,
            result,
            "Method",
            figsize=(10, 8),
        )
        np.testing.assert_allclose(fig.get_size_inches(), (10.0, 8.0))

    def test_rejects_grayscale_input(self, float_images):
        source, reference, result = float_images
        gray = np.zeros((8, 8), dtype=np.float32)
        with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
            visualize_transfer_result(gray, reference, result, "Method")


class TestVisualizeMethodComparison:
    """Tests for visualize_method_comparison."""

    def test_float_images_and_known_differences(self):
        reference = np.zeros((8, 8, 3), dtype=np.float32)
        images = {
            "A": np.full((8, 8, 3), 0.75, dtype=np.float32),
            "B": np.full((8, 8, 3), 0.25, dtype=np.float32),
        }
        fig = visualize_method_comparison(
            images,
            reference,
            show_difference=True,
            show_histograms=False,
        )

        assert isinstance(fig, Figure)
        assert _suptitle_text(fig) == "Transfer Method Comparison"
        axes = _axes_by_title(fig)
        assert set(axes) == {
            "Reference Image",
            "A",
            "B",
            "A (Difference)",
            "B (Difference)",
        }
        np.testing.assert_allclose(_image_array(axes["Reference Image"]), reference)
        np.testing.assert_allclose(_image_array(axes["A"]), images["A"])
        np.testing.assert_allclose(_image_array(axes["B"]), images["B"])
        np.testing.assert_allclose(
            _image_array(axes["A (Difference)"]),
            np.full((8, 8, 3), 0.75, dtype=np.float32),
        )
        np.testing.assert_allclose(
            _image_array(axes["B (Difference)"]),
            np.full((8, 8, 3), 0.25, dtype=np.float32),
        )

    def test_float_histograms_have_known_bins(self):
        reference = np.zeros((8, 8, 3), dtype=np.float32)
        images = {
            "A": np.full((8, 8, 3), 0.5, dtype=np.float32),
            "B": np.ones((8, 8, 3), dtype=np.float32),
        }
        fig = visualize_method_comparison(
            images,
            reference,
            show_difference=False,
            show_histograms=True,
        )

        axes = _axes_by_title(fig)
        expected_bins = {
            "Reference Green": 0,
            "A Green": 25,
            "B Green": 49,
        }
        for title, expected_bin in expected_bins.items():
            counts = np.asarray(axes[title].get_lines()[0].get_ydata())
            assert int(counts.sum()) == 64
            assert int(counts.argmax()) == expected_bin

    def test_uint8_inputs_are_normalized_for_images_and_histograms(self):
        reference = np.full((8, 8, 3), 255, dtype=np.uint8)
        images = {
            "A": np.zeros((8, 8, 3), dtype=np.uint8),
            "B": np.full((8, 8, 3), 255, dtype=np.uint8),
        }
        fig = visualize_method_comparison(
            images,
            reference,
            show_difference=False,
            show_histograms=True,
        )

        axes = _axes_by_title(fig)
        np.testing.assert_allclose(_image_array(axes["Reference Image"]), 1.0)
        np.testing.assert_allclose(_image_array(axes["A"]), 0.0)
        np.testing.assert_allclose(_image_array(axes["B"]), 1.0)

        expected_bins = {
            "Reference Red": 49,
            "A Red": 0,
            "B Red": 49,
        }
        for title, expected_bin in expected_bins.items():
            counts = np.asarray(axes[title].get_lines()[0].get_ydata())
            assert int(counts.sum()) == 64
            assert int(counts.argmax()) == expected_bin

    def test_custom_figsize(self):
        reference = np.zeros((4, 4, 3), dtype=np.float32)
        images = {"A": np.ones((4, 4, 3), dtype=np.float32)}
        fig = visualize_method_comparison(images, reference, figsize=(15, 10))
        np.testing.assert_allclose(fig.get_size_inches(), (15.0, 10.0))

    def test_empty_images_raises(self):
        reference = np.zeros((4, 4, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="at least one"):
            visualize_method_comparison({}, reference)


class TestVisualizeColorChannels:
    """Tests for visualize_color_channels."""

    def test_float_channels_match_input(self):
        image = np.zeros((4, 4, 3), dtype=np.float32)
        image[..., 0] = 0.2
        image[..., 1] = 0.5
        image[..., 2] = 0.8
        fig = visualize_color_channels(image, title="Channels")

        assert isinstance(fig, Figure)
        assert _suptitle_text(fig) == "Channels"
        axes = _axes_by_title(fig)
        assert set(axes) == {"RGB", "Red", "Green", "Blue"}
        np.testing.assert_allclose(_image_array(axes["RGB"]), image)
        for index, name in enumerate(["Red", "Green", "Blue"]):
            np.testing.assert_allclose(_image_array(axes[name]), image[..., index])

    def test_uint8_input_is_normalized(self):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        image[..., 0] = 255
        image[..., 1] = 128
        fig = visualize_color_channels(image)

        axes = _axes_by_title(fig)
        expected = np.stack(
            [
                np.ones((4, 4), dtype=np.float32),
                np.full((4, 4), 128.0 / 255.0, dtype=np.float32),
                np.zeros((4, 4), dtype=np.float32),
            ],
            axis=-1,
        )
        np.testing.assert_allclose(_image_array(axes["RGB"]), expected, atol=1e-6)
        np.testing.assert_allclose(_image_array(axes["Red"]), expected[..., 0], atol=1e-6)
        np.testing.assert_allclose(_image_array(axes["Green"]), expected[..., 1], atol=1e-6)
        np.testing.assert_allclose(_image_array(axes["Blue"]), expected[..., 2])

    def test_custom_figsize(self):
        image = np.zeros((4, 4, 3), dtype=np.float32)
        fig = visualize_color_channels(image, figsize=(8, 2))
        np.testing.assert_allclose(fig.get_size_inches(), (8.0, 2.0))


class TestCreateSideBySideComparison:
    """Tests for create_side_by_side_comparison."""

    def test_float_images_and_labels(self):
        image1 = np.full((4, 5, 3), 0.25, dtype=np.float32)
        image2 = np.full((4, 5, 3), 0.75, dtype=np.float32)
        fig = create_side_by_side_comparison(
            image1,
            image2,
            label1="Original",
            label2="Styled",
        )

        assert isinstance(fig, Figure)
        axes = _axes_by_title(fig)
        assert set(axes) == {"Original", "Styled"}
        np.testing.assert_allclose(_image_array(axes["Original"]), image1)
        np.testing.assert_allclose(_image_array(axes["Styled"]), image2)

    def test_uint8_inputs_are_normalized(self):
        image1 = np.zeros((4, 5, 3), dtype=np.uint8)
        image2 = np.full((4, 5, 3), 255, dtype=np.uint8)
        fig = create_side_by_side_comparison(image1, image2)

        axes = _axes_by_title(fig)
        assert set(axes) == {"Before", "After"}
        np.testing.assert_allclose(_image_array(axes["Before"]), 0.0)
        np.testing.assert_allclose(_image_array(axes["After"]), 1.0)

    def test_custom_figsize(self):
        image = np.zeros((4, 4, 3), dtype=np.float32)
        fig = create_side_by_side_comparison(image, image, figsize=(8, 4))
        np.testing.assert_allclose(fig.get_size_inches(), (8.0, 4.0))

    def test_rejects_signed_integer_input(self):
        image = np.zeros((4, 4, 3), dtype=np.int16)
        with pytest.raises(TypeError, match="Signed integer dtype"):
            create_side_by_side_comparison(image, image)
