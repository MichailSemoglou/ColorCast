"""Tests for color transfer methods."""

import numpy as np
import pytest

from colorcast.processing.transfer_methods import (
    color_transfer_lab,
    color_transfer_meanstd,
    lut_transfer_with_curve,
    match_histograms_multichannel,
    selective_color_transfer,
    validate_and_resize_images,
)


class TestHistogramMatching:
    """Tests for histogram matching."""

    def test_basic_histogram_matching(self):
        """Test basic histogram matching functionality."""
        source = np.random.rand(100, 100, 3)
        reference = np.random.rand(100, 100, 3)

        result = match_histograms_multichannel(source, reference)

        assert result.shape == source.shape
        assert result.dtype == np.float32
        assert np.all(result >= 0) and np.all(result <= 1)

    def test_histogram_matching_different_sizes(self):
        """Test that reference image is resized correctly."""
        source = np.random.rand(100, 100, 3)
        reference = np.random.rand(200, 200, 3)

        result = match_histograms_multichannel(source, reference)

        assert result.shape == source.shape

    def test_histogram_matching_invalid_input_2d(self):
        """Test that 2D image raises appropriate errors."""
        source = np.random.rand(100, 100)  # 2D image
        reference = np.random.rand(100, 100, 3)

        with pytest.raises(ValueError):
            match_histograms_multichannel(source, reference)

    def test_histogram_matching_invalid_input_4d(self):
        """Test that 4D image raises appropriate errors."""
        source = np.random.rand(100, 100, 3, 2)  # 4D image
        reference = np.random.rand(100, 100, 3)

        with pytest.raises(ValueError):
            match_histograms_multichannel(source, reference)


class TestMeanStdTransfer:
    """Tests for mean/std transfer."""

    def test_mean_std_basic(self):
        """Test basic mean/std transfer."""
        source = np.random.rand(100, 100, 3)
        reference = np.random.rand(100, 100, 3)

        result = color_transfer_meanstd(source, reference)

        assert result.shape == source.shape
        # Verify result is in valid range
        assert np.all(result >= 0) and np.all(result <= 1)

    def test_mean_std_statistics(self):
        """Test that result matches reference statistics approximately."""
        source = np.random.rand(100, 100, 3)
        reference = np.random.rand(100, 100, 3)

        result = color_transfer_meanstd(source, reference)

        # Verify result matches reference statistics (with tolerance)
        for i in range(3):
            assert abs(np.mean(result[:, :, i]) - np.mean(reference[:, :, i])) < 0.01

    def test_mean_std_zero_std(self):
        """Test handling of zero standard deviation."""
        source = np.ones((100, 100, 3)) * 0.5  # Zero std
        reference = np.random.rand(100, 100, 3)

        result = color_transfer_meanstd(source, reference)

        assert result.shape == source.shape
        assert np.all(result >= 0) and np.all(result <= 1)

    def test_mean_std_solid_source_uses_reference_mean(self):
        """A solid source maps to the reference mean without noise."""
        source = np.full((32, 32, 3), 0.4, dtype=np.float32)
        reference = np.full((32, 32, 3), 0.8, dtype=np.float32)

        result = color_transfer_meanstd(source, reference)

        assert result.dtype == np.float32
        np.testing.assert_allclose(result, 0.8, atol=1e-6)

    def test_mean_std_solid_source_with_textured_reference(self):
        """Every pixel of a solid channel maps to the reference channel mean."""
        rng = np.random.default_rng(0)
        source = np.full((64, 64, 3), 0.4, dtype=np.float32)
        reference = rng.random((64, 64, 3), dtype=np.float32)

        result = color_transfer_meanstd(source, reference)

        for channel in range(3):
            expected = float(np.mean(reference[:, :, channel].astype(np.float64)))
            np.testing.assert_allclose(result[:, :, channel], expected, atol=1e-6)

    def test_mean_std_near_constant_source_uses_reference_mean(self):
        """A source with sub-threshold variance maps to the reference mean."""
        rng = np.random.default_rng(1)
        base = np.full((32, 32, 3), 0.4, dtype=np.float32)
        source = (base + rng.normal(0.0, 1e-7, size=base.shape)).astype(np.float32)
        reference = np.full((32, 32, 3), 0.8, dtype=np.float32)

        result = color_transfer_meanstd(source, reference)

        np.testing.assert_allclose(result, 0.8, atol=1e-6)

    def test_mean_std_near_constant_source_with_textured_reference(self):
        """Sub-threshold source variance collapses to each reference channel mean."""
        rng = np.random.default_rng(2)
        base = np.full((32, 32, 3), 0.4, dtype=np.float32)
        source = (base + rng.normal(0.0, 1e-7, size=base.shape)).astype(np.float32)
        reference = rng.random((32, 32, 3), dtype=np.float32)

        result = color_transfer_meanstd(source, reference)

        for channel in range(3):
            expected = float(np.mean(reference[:, :, channel].astype(np.float64)))
            np.testing.assert_allclose(result[:, :, channel], expected, atol=1e-6)


class TestLutTransfer:
    """Tests for LUT transfer with curves."""

    @pytest.mark.parametrize("curve_type", ["linear", "s-curve", "contrast"])
    def test_lut_transfer_curve_types(self, curve_type):
        """Test all curve types."""
        source = np.random.rand(100, 100, 3)
        reference = np.random.rand(100, 100, 3)

        result = lut_transfer_with_curve(source, reference, curve_type)

        assert result.shape == source.shape
        assert np.all(result >= 0) and np.all(result <= 1)

    def test_lut_transfer_invalid_curve(self):
        """Test invalid curve type."""
        source = np.random.rand(100, 100, 3)
        reference = np.random.rand(100, 100, 3)

        with pytest.raises(ValueError):
            lut_transfer_with_curve(source, reference, "invalid")


class TestSelectiveTransfer:
    """Tests for selective color transfer."""

    def test_shadow_region_transfer(self):
        """Test selective transfer in shadow regions."""
        source = np.random.rand(100, 100, 3) * 0.2  # Dark image
        reference = np.random.rand(100, 100, 3)

        result = selective_color_transfer(source, reference, mode="shadows")

        assert result.shape == source.shape
        assert np.all(result >= 0) and np.all(result <= 1)

    def test_midtone_region_transfer(self):
        """Test selective transfer in midtone regions."""
        source = np.random.rand(100, 100, 3) * 0.5 + 0.25  # Mid tones
        reference = np.random.rand(100, 100, 3)

        result = selective_color_transfer(source, reference, mode="midtones")

        assert result.shape == source.shape
        assert np.all(result >= 0) and np.all(result <= 1)

    def test_highlight_region_transfer(self):
        """Test selective transfer in highlight regions."""
        source = np.random.rand(100, 100, 3) * 0.2 + 0.8  # Bright image
        reference = np.random.rand(100, 100, 3)

        result = selective_color_transfer(source, reference, mode="highlights")

        assert result.shape == source.shape
        assert np.all(result >= 0) and np.all(result <= 1)

    def test_full_mode_transfer(self):
        """Test full mode (should behave like histogram matching)."""
        source = np.random.rand(100, 100, 3)
        reference = np.random.rand(100, 100, 3)

        result = selective_color_transfer(source, reference, mode="full")

        assert result.shape == source.shape
        assert np.all(result >= 0) and np.all(result <= 1)

    @pytest.mark.parametrize("mode", ["shadows", "midtones", "highlights", "full"])
    def test_all_selective_modes(self, mode):
        """Test all selective transfer modes."""
        source = np.random.rand(100, 100, 3)
        reference = np.random.rand(100, 100, 3)

        result = selective_color_transfer(source, reference, mode=mode)

        assert result.shape == source.shape
        assert np.all(result >= 0) and np.all(result <= 1)

    def test_invalid_mode(self):
        """Test invalid mode."""
        source = np.random.rand(100, 100, 3)
        reference = np.random.rand(100, 100, 3)

        with pytest.raises(ValueError):
            selective_color_transfer(source, reference, mode="invalid")

    def test_invalid_mode_checked_before_thresholds(self):
        """An invalid mode raises a mode error before threshold validation runs."""
        source = np.random.rand(20, 20, 3)
        reference = np.random.rand(20, 20, 3)

        with pytest.raises(ValueError, match="Invalid mode"):
            selective_color_transfer(
                source,
                reference,
                mode="invalid",
                shadow_threshold=-1.0,
                highlight_threshold=2.0,
            )

    @pytest.mark.parametrize("shadow_threshold", [0.7, 0.8, 1.0])
    def test_shadows_accepts_thresholds_at_or_above_default_highlight(self, shadow_threshold):
        """Shadows mode validates only shadow_threshold, ignoring highlight_threshold."""
        source = np.random.rand(20, 20, 3)
        reference = np.random.rand(20, 20, 3)

        result = selective_color_transfer(
            source, reference, mode="shadows", shadow_threshold=shadow_threshold
        )

        assert result.shape == source.shape
        assert np.all(result >= 0) and np.all(result <= 1)

    @pytest.mark.parametrize("shadow_threshold", [-0.1, 1.1])
    def test_shadows_rejects_out_of_range_shadow_threshold(self, shadow_threshold):
        """Shadows mode rejects shadow_threshold outside [0, 1]."""
        source = np.random.rand(20, 20, 3)
        reference = np.random.rand(20, 20, 3)

        with pytest.raises(ValueError, match="shadow_threshold"):
            selective_color_transfer(
                source, reference, mode="shadows", shadow_threshold=shadow_threshold
            )

    @pytest.mark.parametrize("highlight_threshold", [0.0, 0.2, 0.3])
    def test_highlights_accepts_thresholds_at_or_below_default_shadow(self, highlight_threshold):
        """Highlights mode validates only highlight_threshold, ignoring shadow_threshold."""
        source = np.random.rand(20, 20, 3)
        reference = np.random.rand(20, 20, 3)

        result = selective_color_transfer(
            source, reference, mode="highlights", highlight_threshold=highlight_threshold
        )

        assert result.shape == source.shape
        assert np.all(result >= 0) and np.all(result <= 1)

    @pytest.mark.parametrize("highlight_threshold", [-0.1, 1.1])
    def test_highlights_rejects_out_of_range_highlight_threshold(self, highlight_threshold):
        """Highlights mode rejects highlight_threshold outside [0, 1]."""
        source = np.random.rand(20, 20, 3)
        reference = np.random.rand(20, 20, 3)

        with pytest.raises(ValueError, match="highlight_threshold"):
            selective_color_transfer(
                source, reference, mode="highlights", highlight_threshold=highlight_threshold
            )

    @pytest.mark.parametrize(
        "shadow_threshold,highlight_threshold",
        [(0.8, 0.2), (-0.5, 1.5)],
    )
    def test_full_mode_ignores_thresholds(self, shadow_threshold, highlight_threshold):
        """Full mode ignores thresholds, including inverted or out-of-range values."""
        source = np.random.rand(20, 20, 3)
        reference = np.random.rand(20, 20, 3)

        expected = selective_color_transfer(source, reference, mode="full")
        result = selective_color_transfer(
            source,
            reference,
            mode="full",
            shadow_threshold=shadow_threshold,
            highlight_threshold=highlight_threshold,
        )

        np.testing.assert_allclose(result, expected)

    def test_midtones_accepts_valid_ordering(self):
        """Midtones mode accepts shadow_threshold < highlight_threshold within [0, 1]."""
        source = np.random.rand(20, 20, 3)
        reference = np.random.rand(20, 20, 3)

        result = selective_color_transfer(
            source,
            reference,
            mode="midtones",
            shadow_threshold=0.0,
            highlight_threshold=1.0,
        )

        assert result.shape == source.shape
        assert np.all(result >= 0) and np.all(result <= 1)

    def test_custom_thresholds(self):
        """Test custom threshold values."""
        source = np.random.rand(100, 100, 3)
        reference = np.random.rand(100, 100, 3)

        result = selective_color_transfer(
            source, reference, mode="midtones", shadow_threshold=0.4, highlight_threshold=0.8
        )

        assert result.shape == source.shape
        assert np.all(result >= 0) and np.all(result <= 1)

    @pytest.mark.parametrize(
        "shadow_threshold,highlight_threshold",
        [(0.7, 0.3), (0.5, 0.5), (-0.1, 0.7), (0.3, 1.1)],
    )
    def test_invalid_thresholds_raise(self, shadow_threshold, highlight_threshold):
        """Thresholds must satisfy 0 <= shadow_threshold < highlight_threshold <= 1."""
        source = np.random.rand(20, 20, 3)
        reference = np.random.rand(20, 20, 3)

        with pytest.raises(ValueError, match="[Tt]hreshold"):
            selective_color_transfer(
                source,
                reference,
                mode="midtones",
                shadow_threshold=shadow_threshold,
                highlight_threshold=highlight_threshold,
            )


class TestValidateAndResize:
    """Tests for shared input validation."""

    @pytest.mark.parametrize("shape", [(0, 10, 3), (10, 0, 3), (0, 0, 3)])
    def test_zero_area_source_raises(self, shape):
        """Zero-area source images are rejected with a clear error."""
        source = np.zeros(shape, dtype=np.float32)
        reference = np.random.rand(10, 10, 3).astype(np.float32)

        with pytest.raises(ValueError, match="non-zero area"):
            validate_and_resize_images(source, reference)

    def test_zero_area_reference_raises(self):
        """Zero-area reference images are rejected with a clear error."""
        source = np.random.rand(10, 10, 3).astype(np.float32)
        reference = np.zeros((0, 10, 3), dtype=np.float32)

        with pytest.raises(ValueError, match="non-zero area"):
            validate_and_resize_images(source, reference)

    def test_zero_area_raises_via_public_entry(self):
        """The guard surfaces through the public transfer functions."""
        source = np.zeros((0, 10, 3), dtype=np.float32)
        reference = np.random.rand(10, 10, 3).astype(np.float32)

        with pytest.raises(ValueError, match="non-zero area"):
            color_transfer_meanstd(source, reference)


class TestLabTransfer:
    """Tests for Lab-space transfer guards."""

    def test_nan_alpha_raises(self):
        """NaN alpha is rejected instead of silently skipping the blend."""
        source = np.random.rand(20, 20, 3)
        reference = np.random.rand(20, 20, 3)

        with pytest.raises(ValueError, match="alpha"):
            color_transfer_lab(source, reference, alpha=np.nan)
