"""Performance benchmarks for ColorCast transfer methods."""

import gc
import time
import tracemalloc

import numpy as np
import pytest

from colorcast import (
    color_transfer_meanstd,
    lut_transfer_with_curve,
    match_histograms_multichannel,
    selective_color_transfer,
)
from colorcast.processing.cache import StyleTransferCache


@pytest.fixture
def small_image():
    """Small deterministic image for fast testing (256x256)."""
    return np.random.default_rng(101).random((256, 256, 3), dtype=np.float32)


@pytest.fixture
def medium_image():
    """Medium deterministic image (1024x1024)."""
    return np.random.default_rng(102).random((1024, 1024, 3), dtype=np.float32)


@pytest.fixture
def large_image():
    """Large deterministic image (2048x2048)."""
    return np.random.default_rng(103).random((2048, 2048, 3), dtype=np.float32)


@pytest.fixture
def style_image():
    """Small deterministic style image for transfer benchmarks."""
    rng = np.random.default_rng(201)
    return rng.random((256, 256, 3), dtype=np.float32) * 0.5 + 0.25


@pytest.fixture
def medium_style_image():
    """Medium deterministic style image for medium transfer benchmarks."""
    rng = np.random.default_rng(202)
    return rng.random((1024, 1024, 3), dtype=np.float32) * 0.5 + 0.25


@pytest.mark.benchmark
class TestMethodPerformance:
    """Benchmark individual transfer method performance."""

    def test_histogram_matching_small(self, small_image, style_image, benchmark):
        """Benchmark histogram matching on small image."""
        benchmark(
            match_histograms_multichannel,
            small_image,
            style_image,
        )

    def test_histogram_matching_medium(self, medium_image, medium_style_image, benchmark):
        """Benchmark histogram matching on medium image."""
        benchmark(
            match_histograms_multichannel,
            medium_image,
            medium_style_image,
        )

    def test_mean_std_small(self, small_image, style_image, benchmark):
        """Benchmark mean/std transfer on small image."""
        benchmark(
            color_transfer_meanstd,
            small_image,
            style_image,
        )

    def test_mean_std_medium(self, medium_image, medium_style_image, benchmark):
        """Benchmark mean/std transfer on medium image."""
        benchmark(
            color_transfer_meanstd,
            medium_image,
            medium_style_image,
        )

    def test_lut_linear_small(self, small_image, style_image, benchmark):
        """Benchmark LUT with linear curve on small image."""
        benchmark(
            lut_transfer_with_curve,
            small_image,
            style_image,
            "linear",
        )

    def test_lut_scurve_small(self, small_image, style_image, benchmark):
        """Benchmark LUT with S-curve on small image."""
        benchmark(
            lut_transfer_with_curve,
            small_image,
            style_image,
            "s-curve",
        )

    def test_lut_contrast_small(self, small_image, style_image, benchmark):
        """Benchmark LUT with contrast curve on small image."""
        benchmark(
            lut_transfer_with_curve,
            small_image,
            style_image,
            "contrast",
        )

    def test_selective_full_small(self, small_image, style_image, benchmark):
        """Benchmark selective full transfer on small image."""
        benchmark(
            selective_color_transfer,
            small_image,
            style_image,
            "full",
        )

    def test_selective_shadows_small(self, small_image, style_image, benchmark):
        """Benchmark selective shadows transfer on small image."""
        benchmark(
            selective_color_transfer,
            small_image,
            style_image,
            "shadows",
        )

    def test_selective_midtones_small(self, small_image, style_image, benchmark):
        """Benchmark selective midtones transfer on small image."""
        benchmark(
            selective_color_transfer,
            small_image,
            style_image,
            "midtones",
        )

    def test_selective_highlights_small(self, small_image, style_image, benchmark):
        """Benchmark selective highlights transfer on small image."""
        benchmark(
            selective_color_transfer,
            small_image,
            style_image,
            "highlights",
        )


@pytest.mark.benchmark
class TestCachePerformance:
    """Benchmark cache performance."""

    def test_cache_hit_small(self, small_image, style_image, benchmark):
        """Benchmark cache hit on small image."""
        cache = StyleTransferCache(max_size=10)

        # Pre-fill cache
        cache.get_or_compute(
            key="test",
            compute_func=lambda: match_histograms_multichannel(small_image, style_image),
        )

        # Benchmark cache hit
        benchmark(
            cache.get_or_compute,
            key="test",
            compute_func=lambda: match_histograms_multichannel(small_image, style_image),
        )

    def test_cache_miss_small(self, small_image, style_image, benchmark):
        """Benchmark cache miss on small image."""
        cache = StyleTransferCache(max_size=10)

        # Benchmark cache miss
        benchmark(
            cache.get_or_compute,
            key="test",
            compute_func=lambda: match_histograms_multichannel(small_image, style_image),
        )

    @pytest.mark.skip(
        reason="Micro-benchmarks with time.time() are unreliable; use pytest-benchmark instead"
    )
    def test_cache_effectiveness(self, medium_image, medium_style_image):
        """Measure cache effectiveness."""
        cache = StyleTransferCache(max_size=5)

        # First access - miss
        result1 = cache.get_or_compute(
            key="test1",
            compute_func=lambda: match_histograms_multichannel(medium_image, medium_style_image),
        )

        # Second access - hit
        result2 = cache.get_or_compute(
            key="test1",
            compute_func=lambda: match_histograms_multichannel(medium_image, medium_style_image),
        )

        # Verify same result
        assert np.allclose(result1, result2)


class TestScalingPerformance:
    """Benchmark performance scaling with image size."""

    @pytest.mark.skip(
        reason="Micro-benchmarks with time.time() are unreliable; use pytest-benchmark instead"
    )
    def test_histogram_scaling(self, small_image, medium_image, large_image, style_image):
        """Test performance scaling for histogram matching."""
        times = {}

        for name, img in [("small", small_image), ("medium", medium_image)]:
            start = time.time()
            match_histograms_multichannel(img, style_image)
            times[name] = time.time() - start

        # Medium should be slower than small
        assert times["medium"] > times["small"]

        # Calculate scaling factor
        # Medium has 16x more pixels (1024^2 / 256^2 = 16)
        # But due to NumPy vectorization and modern CPU optimization,
        # scaling is sub-linear. Expect 1.5x to 8x slowdown.
        scaling = times["medium"] / times["small"]
        assert 1.2 < scaling < 10, f"Unexpected scaling: {scaling:.2f}x"

    @pytest.mark.skip(
        reason="Micro-benchmarks with time.time() are unreliable; use pytest-benchmark instead"
    )
    def test_mean_std_scaling(self, small_image, medium_image, medium_style_image):
        """Test performance scaling for mean/std transfer."""
        # Warmup run to initialize NumPy/caches
        color_transfer_meanstd(small_image, medium_style_image)

        times = {}

        for name, img in [("small", small_image), ("medium", medium_image)]:
            start = time.time()
            color_transfer_meanstd(img, medium_style_image)
            times[name] = time.time() - start

        # Medium should be slower than small
        assert times["medium"] > times["small"]

        # Calculate scaling factor
        # Due to vectorized operations, expect sub-linear scaling
        scaling = times["medium"] / times["small"]
        assert 1.2 < scaling < 10, f"Unexpected scaling: {scaling:.2f}x"


class TestMemoryPerformance:
    """Test memory efficiency."""

    @pytest.mark.slow
    def test_large_image_processing(self, large_image, style_image):
        """Process a 2048x2048 image to exercise large-array handling.

        The large size is required to exercise the full-size path, so the
        test is marked slow to keep the default test run fast.
        """
        result = match_histograms_multichannel(large_image, style_image)
        assert result.shape == large_image.shape
        assert result.dtype == large_image.dtype
        assert np.all(result >= 0.0) and np.all(result <= 1.0)

    def test_multiple_operations_memory(self, small_image, style_image):
        """Repeated transfers should not retain per-call buffers."""
        # Warm up lazy imports and one-time allocations before tracing.
        match_histograms_multichannel(small_image, style_image)
        gc.collect()

        tracemalloc.start()
        try:
            gc.collect()
            retained_before, _ = tracemalloc.get_traced_memory()
            for _ in range(10):
                result = match_histograms_multichannel(small_image, style_image)
                assert result.shape == small_image.shape
                assert result.dtype == small_image.dtype
                del result
            gc.collect()
            retained_after, _ = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        retained_growth = retained_after - retained_before
        assert retained_growth < small_image.nbytes, (
            f"Repeated transfers retained {retained_growth} bytes; "
            "expected less than one image buffer"
        )
