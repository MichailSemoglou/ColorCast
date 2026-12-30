"""
Property-based tests using Hypothesis.

These tests verify core properties of color transfer algorithms
across a wide range of randomly generated inputs.
"""

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from colorcast import (
    apply_curve,
    blend_images,
    color_transfer_meanstd,
    lut_transfer_with_curve,
    match_histograms_multichannel,
    selective_color_transfer,
)

# Disable too large data health check for these tests
custom_settings = settings(
    suppress_health_check=[HealthCheck.data_too_large],
    max_examples=50,  # Reduce examples for faster testing
    derandomize=True,
)

# Alias functions to more descriptive names for tests
histogram_matching = match_histograms_multichannel
mean_std_transfer = color_transfer_meanstd
lut_transfer = lut_transfer_with_curve
selective_transfer = selective_color_transfer


def _rank_to_unit_interval(image: np.ndarray) -> np.ndarray:
    """Return the pixel ranks of an image spread evenly over (0, 1).

    Histogram matching maps every tied source value to a single output
    value, so an image with heavy ties cannot serve as the input of a
    testable matching property. Hypothesis float arrays are tie-heavy by
    design, so the drawn values are only used to rank the pixels. The
    spatial arrangement still comes from the drawn image.
    """
    flat = image.ravel()
    order = np.argsort(flat, kind="stable")
    ranks = np.empty(flat.size, dtype=np.float64)
    ranks[order] = np.arange(flat.size, dtype=np.float64)
    return ((ranks + 0.5) / flat.size).reshape(image.shape)


class TestHistogramMatchingProperties:
    """Tests for histogram matching properties."""

    @given(
        source=arrays(
            np.float64,
            shape=(100, 100, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        reference=arrays(
            np.float64,
            shape=(100, 100, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
    )
    @settings(custom_settings)
    def test_preserves_shape(self, source, reference):
        """Histogram matching should preserve image shape."""
        result = histogram_matching(source, reference)
        assert result.shape == source.shape
        assert result.dtype == np.float32

    @given(
        source=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        reference=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
    )
    @settings(custom_settings)
    def test_values_in_valid_range(self, source, reference):
        """Result values should be in valid range [0, 1]."""
        result = histogram_matching(source, reference)
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)

    @given(
        source=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        reference=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        shape=st.one_of(st.floats(0.4, 0.66), st.floats(1.5, 2.5)),
    )
    @settings(custom_settings)
    def test_same_histogram_as_reference(self, source, reference, shape):
        """Result histogram should match the reference histogram.

        The source is rank-transformed to a tie-free continuous-tone
        image, and the reference to a continuous-tone image with a
        non-uniform gamma-shaped distribution in [0.05, 0.95]. A natural
        drawn reference cannot be used: Hypothesis float arrays are
        tie-heavy and cluster at subnormal or float32-adjacent values,
        and histogram matching interpolates linearly between reference
        quantiles, so a correct match then legitimately diverges from
        the reference CDF (between support points, and through float32
        rounding of the interpolated ramp). The shaped reference has 2500
        distinct, float32-resolvable values per channel, so a correct
        match reproduces its CDF almost exactly.

        The empirical CDFs are compared at the reference's own values.
        The 0.02 bound is calibrated, not arbitrary: a correct match
        agrees up to the rank resolution (about 2 in 2500 pixels), while
        an implementation that returns the source unchanged or matches
        to a differently shaped reference leaves a CDF gap of at least
        0.12 anywhere in the drawn shape range.
        """
        source = _rank_to_unit_interval(source)
        reference = 0.05 + 0.9 * _rank_to_unit_interval(reference) ** shape

        result = histogram_matching(source, reference)

        # The library normalizes inputs to float32; compare on that grid.
        reference32 = reference.astype(np.float32)
        for i in range(3):
            ref_sorted = np.sort(reference32[:, :, i].ravel())
            result_sorted = np.sort(result[:, :, i].ravel())
            n = ref_sorted.size
            ref_cdf = np.searchsorted(ref_sorted, ref_sorted, side="right") / n
            result_cdf = np.searchsorted(result_sorted, ref_sorted, side="right") / n
            cdf_gap = float(np.max(np.abs(ref_cdf - result_cdf)))
            assert cdf_gap <= 0.02


class TestMeanStdTransferProperties:
    """Tests for mean/std transfer properties."""

    @given(
        source=arrays(
            np.float64,
            shape=(100, 100, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        reference=arrays(
            np.float64,
            shape=(100, 100, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
    )
    @settings(custom_settings)
    def test_preserves_shape(self, source, reference):
        """Mean/std transfer should preserve image shape."""
        result = mean_std_transfer(source, reference)
        assert result.shape == source.shape
        assert result.dtype == np.float32

    @given(
        source=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        reference=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
    )
    @settings(custom_settings)
    def test_values_in_valid_range(self, source, reference):
        """Result values should be in valid range [0, 1]."""
        result = mean_std_transfer(source, reference)
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)

    @given(
        source=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        reference=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
    )
    @settings(custom_settings)
    def test_matches_reference_statistics(self, source, reference):
        """Result should have similar mean and std as the reference.

        The reference is contracted toward 0.5 before the transfer so
        that its statistics differ from the source statistics. Without
        this step both images are drawn from the same distribution and
        an implementation that ignores the reference would pass.

        A channel is only checked in the contraction regime
        (source_std >= ref_std). When the transfer expands the dynamic
        range the result is clipped to [0, 1], and the clipped result
        cannot reproduce the reference spread. Degenerate references
        (std < 0.01) are skipped as well.

        The bounds are calibrated, not arbitrary: over 500 Hypothesis
        examples the correct implementation deviates by at most 0.0003
        (mean) and 0.012 (std), while an implementation that returns the
        source unchanged misses the reference mean by more than 0.02 in
        98 percent of the checked channels.
        """
        # Contract toward 0.5; values stay in [0.375, 0.625].
        reference = 0.5 + (reference - 0.5) * 0.25
        result = mean_std_transfer(source, reference)

        for i in range(3):
            ref_std = float(np.std(reference[:, :, i]))
            source_std = float(np.std(source[:, :, i]))

            if ref_std < 0.01 or source_std < ref_std:
                continue

            ref_mean = float(np.mean(reference[:, :, i]))
            result_mean = float(np.mean(result[:, :, i]))
            result_std = float(np.std(result[:, :, i]))

            assert abs(result_mean - ref_mean) <= 0.02
            assert abs(result_std - ref_std) <= 0.05


class TestLUTTransferProperties:
    """Tests for LUT-based transfer properties."""

    @given(
        source=arrays(
            np.float64,
            shape=(100, 100, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        reference=arrays(
            np.float64,
            shape=(100, 100, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        method=st.sampled_from(["linear", "s-curve", "contrast"]),
    )
    @settings(custom_settings)
    def test_preserves_shape(self, source, reference, method):
        """LUT transfer should preserve image shape."""
        result = lut_transfer(source, reference, curve_type=method)
        assert result.shape == source.shape
        assert result.dtype == np.float32

    @given(
        source=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        reference=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        method=st.sampled_from(["linear", "s-curve", "contrast"]),
    )
    @settings(custom_settings)
    def test_values_in_valid_range(self, source, reference, method):
        """Result values should be in valid range [0, 1]."""
        result = lut_transfer(source, reference, curve_type=method)
        assert result.dtype == np.float32
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)


class TestSelectiveTransferProperties:
    """Tests for selective transfer properties."""

    @given(
        source=arrays(
            np.float64,
            shape=(100, 100, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        reference=arrays(
            np.float64,
            shape=(100, 100, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        transfer_mode=st.sampled_from(["shadows", "midtones", "highlights", "full"]),
    )
    @settings(custom_settings)
    def test_preserves_shape(self, source, reference, transfer_mode):
        """Selective transfer should preserve image shape."""
        result = selective_transfer(source, reference, mode=transfer_mode)
        assert result.shape == source.shape
        assert result.dtype == np.float32

    @given(
        source=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        reference=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        transfer_mode=st.sampled_from(["shadows", "midtones", "highlights", "full"]),
    )
    @settings(custom_settings)
    def test_values_in_valid_range(self, source, reference, transfer_mode):
        """Result values should be in valid range [0, 1]."""
        result = selective_transfer(source, reference, mode=transfer_mode)
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)


class TestBlendingProperties:
    """Tests for image blending properties."""

    @given(
        source=arrays(
            np.float64,
            shape=(100, 100, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        modified=arrays(
            np.float64,
            shape=(100, 100, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        intensity=st.floats(0, 1, allow_nan=False, allow_infinity=False),
    )
    @settings(custom_settings)
    def test_preserves_shape(self, source, modified, intensity):
        """Blending should preserve image shape."""
        result = blend_images(source, modified, intensity)
        assert result.shape == source.shape
        assert result.dtype == source.dtype

    @given(
        source=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        modified=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        intensity=st.floats(0, 1, allow_nan=False, allow_infinity=False),
    )
    @settings(custom_settings)
    def test_values_in_valid_range(self, source, modified, intensity):
        """Result values should be in valid range."""
        result = blend_images(source, modified, intensity)
        assert np.all(result >= 0)
        assert np.all(result <= 1)

    @given(
        source=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
        modified=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        ),
    )
    @settings(custom_settings)
    def test_zero_intensity_returns_source(self, source, modified):
        """Blending with intensity 0 should return source."""
        result = blend_images(source, modified, intensity=0.0)
        np.testing.assert_array_equal(result, source)

    @given(
        source=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        )
    )
    @settings(custom_settings)
    def test_full_intensity_returns_modified(self, source):
        """Blending with intensity 1.0 should return modified."""
        modified = 1.0 - source  # Different, but still in [0, 1]
        result = blend_images(source, modified, intensity=1.0)
        np.testing.assert_array_equal(result, modified)

    @given(
        source=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(0, 1, allow_nan=False, allow_infinity=False),
        )
    )
    @settings(custom_settings)
    def test_blending_is_linear(self, source):
        """Blending should be linear with intensity."""
        modified = source.copy() * 0.5 + 0.2  # Different, but stays in [0, 1]

        # Test at several intensity levels
        for intensity in [0.0, 0.5, 1.0]:
            result = blend_images(source, modified, intensity)
            expected = source * (1 - intensity) + modified * intensity
            np.testing.assert_allclose(result, expected, rtol=1e-10)

    @given(
        source=arrays(
            np.uint8,
            shape=(20, 20, 3),
            elements=st.integers(0, 255),
        ),
        modified=arrays(
            np.uint8,
            shape=(20, 20, 3),
            elements=st.integers(0, 255),
        ),
        intensity=st.floats(0, 1, allow_nan=False, allow_infinity=False),
    )
    @settings(custom_settings)
    def test_unsigned_integer_blending_normalizes_to_unit_range(self, source, modified, intensity):
        """Unsigned integer blends should match normalized float blends."""
        result = blend_images(source, modified, intensity)
        expected = blend_images(
            source.astype(np.float32) / 255.0,
            modified.astype(np.float32) / 255.0,
            intensity,
        )
        assert result.dtype == np.float32
        assert result.shape == source.shape
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)
        np.testing.assert_allclose(result, expected, atol=1e-6)


class TestCurveProperties:
    """Tests for tone curve properties."""

    @given(
        values=arrays(
            np.float64,
            shape=(50, 50, 3),
            elements=st.floats(-0.5, 1.5, allow_nan=False, allow_infinity=False),
        )
    )
    @settings(custom_settings)
    def test_contrast_curve_clips_to_unit_range(self, values):
        """The contrast curve should clip inputs and outputs to [0, 1]."""
        result = apply_curve(values, "contrast")
        assert result.shape == values.shape
        assert np.all(np.isfinite(result))
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
