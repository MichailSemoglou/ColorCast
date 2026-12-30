"""Tests for image blending."""

import numpy as np
import pytest

from colorcast.processing.blending import blend_images


class TestBlending:
    """Tests for image blending functionality."""

    def test_blend_full_intensity(self):
        """Test blending with full intensity (should be styled)."""
        original = np.random.rand(100, 100, 3)
        styled = np.random.rand(100, 100, 3)

        result = blend_images(original, styled, 1.0)

        assert result.shape == original.shape
        # With full intensity, result should equal styled
        np.testing.assert_array_almost_equal(result, styled)

    def test_blend_zero_intensity(self):
        """Test blending with zero intensity (should be original)."""
        original = np.random.rand(100, 100, 3)
        styled = np.random.rand(100, 100, 3)

        result = blend_images(original, styled, 0.0)

        assert result.shape == original.shape
        # With zero intensity, result should equal original
        np.testing.assert_array_almost_equal(result, original)

    def test_blend_half_intensity(self):
        """Test blending with half intensity."""
        original = np.ones((100, 100, 3)) * 0.2
        styled = np.ones((100, 100, 3)) * 0.8

        result = blend_images(original, styled, 0.5)

        assert result.shape == original.shape
        # Half intensity should give midpoint
        np.testing.assert_array_almost_equal(result, np.ones((100, 100, 3)) * 0.5)

    def test_blend_clamps_above_one(self):
        """Test that intensity > 1.0 is clamped to 1.0."""
        original = np.random.rand(100, 100, 3)
        styled = np.random.rand(100, 100, 3)

        result = blend_images(original, styled, 1.5)

        # Should be clamped to full styled
        np.testing.assert_array_almost_equal(result, styled)

    def test_blend_clamps_below_zero(self):
        """Test that intensity < 0.0 is clamped to 0.0."""
        original = np.random.rand(100, 100, 3)
        styled = np.random.rand(100, 100, 3)

        result = blend_images(original, styled, -0.5)

        # Should be clamped to original
        np.testing.assert_array_almost_equal(result, original)

    def test_blend_various_intensities(self):
        """Test blending with various intensity values."""
        original = np.ones((100, 100, 3)) * 0.0
        styled = np.ones((100, 100, 3)) * 1.0

        for intensity in [0.0, 0.25, 0.5, 0.75, 1.0]:
            result = blend_images(original, styled, intensity)
            assert result.shape == original.shape
            np.testing.assert_array_almost_equal(result, np.ones((100, 100, 3)) * intensity)

    def test_blend_nan_intensity_raises(self):
        """NaN intensity is rejected instead of producing a NaN image."""
        original = np.random.rand(10, 10, 3)
        styled = np.random.rand(10, 10, 3)

        with pytest.raises(ValueError, match="intensity"):
            blend_images(original, styled, float("nan"))

    @pytest.mark.parametrize("bad_intensity", ["half", None, [0.5], 1 + 2j])
    def test_blend_non_numeric_intensity_raises_value_error(self, bad_intensity):
        """Non-numeric intensities raise ValueError instead of TypeError."""
        original = np.random.rand(10, 10, 3)
        styled = np.random.rand(10, 10, 3)

        with pytest.raises(ValueError, match="intensity"):
            blend_images(original, styled, bad_intensity)

    def test_blend_uint8_inputs_are_normalized(self):
        """Unsigned integer images are normalized to the zero-to-one range."""
        original = np.zeros((4, 4, 3), dtype=np.uint8)
        styled = np.full((4, 4, 3), 255, dtype=np.uint8)

        result = blend_images(original, styled, 0.5)

        assert result.dtype == np.float32
        np.testing.assert_allclose(result, 0.5, atol=1e-6)

    def test_blend_uint8_preserves_zero_and_full_intensity(self):
        """Normalized uint8 inputs match the zero and one contract."""
        original = np.full((4, 4, 3), 64, dtype=np.uint8)
        styled = np.full((4, 4, 3), 192, dtype=np.uint8)

        at_zero = blend_images(original, styled, 0.0)
        at_full = blend_images(original, styled, 1.0)

        np.testing.assert_allclose(at_zero, 64 / 255.0, atol=1e-6)
        np.testing.assert_allclose(at_full, 192 / 255.0, atol=1e-6)

    def test_blend_signed_integer_inputs_raise(self):
        """Signed integer image inputs are rejected clearly."""
        original = np.zeros((4, 4, 3), dtype=np.int16)
        styled = np.ones((4, 4, 3), dtype=np.int16)

        with pytest.raises(TypeError, match="Signed integer"):
            blend_images(original, styled, 0.5)
