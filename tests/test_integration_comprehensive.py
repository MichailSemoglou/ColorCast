"""End-to-end integration tests for ColorCast.

These tests verify end-to-end workflows and real-world usage scenarios.
"""

import gc
import shutil
import tempfile
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from colorcast import (
    ColorBlindSimulator,
    MethodComparison,
    blend_images,
    color_transfer_lab,
    color_transfer_meanstd,
    daltonize,
    load_image,
    lut_transfer_with_curve,
    match_histograms_multichannel,
    save_image,
    selective_color_transfer,
)
from colorcast.processing.batch import BatchProcessor
from colorcast.processing.cache import StyleTransferCache


@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    temp = tempfile.mkdtemp()
    yield Path(temp)
    shutil.rmtree(temp)


class TestIntegrationWorkflows:
    """Test complete end-to-end workflows."""

    @pytest.fixture
    def sample_images(self, temp_dir):
        """Create deterministic content and style image files."""
        rng = np.random.default_rng(2026)
        content_pixels = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
        style_pixels = rng.integers(140, 231, size=(512, 512, 3), dtype=np.uint8)

        content_path = temp_dir / "content.png"
        style_path = temp_dir / "style.png"

        Image.fromarray(content_pixels).save(content_path)
        Image.fromarray(style_pixels).save(style_path)

        return content_path, style_path

    def test_full_workflow_load_to_save(self, sample_images, temp_dir):
        """Test complete workflow from file loading to saving."""
        content_path, style_path = sample_images
        output_path = temp_dir / "output.png"

        content = load_image(str(content_path))
        style = load_image(str(style_path))
        assert content.shape == (512, 512, 3)
        assert style.shape == (512, 512, 3)

        result = color_transfer_meanstd(content, style)
        assert result.shape == content.shape
        assert result.dtype == np.float32
        assert np.all(result >= 0) and np.all(result <= 1)
        np.testing.assert_allclose(
            result.mean(axis=(0, 1)),
            style.mean(axis=(0, 1)),
            atol=0.01,
        )
        assert not np.allclose(result, content, atol=0.05)

        blended = blend_images(content, result, intensity=0.7)
        assert blended.shape == content.shape
        assert blended.dtype == content.dtype
        expected = content * 0.3 + result * 0.7
        np.testing.assert_allclose(blended, expected, atol=1e-6)
        assert np.all(blended >= 0) and np.all(blended <= 1)

        save_image(blended, str(output_path))
        assert output_path.exists()
        assert output_path.stat().st_size > 0

        loaded_result = load_image(str(output_path))
        assert loaded_result.shape == content.shape
        # PNG is lossless, so only uint8 quantization remains.
        np.testing.assert_allclose(loaded_result, blended, atol=0.005)

    def test_multiple_methods_workflow(self, sample_images, temp_dir):
        """Test applying multiple transfer methods sequentially."""
        content_path, style_path = sample_images

        content = load_image(str(content_path))
        style = load_image(str(style_path))

        results = {}
        methods = {
            "histogram": match_histograms_multichannel,
            "meanstd": color_transfer_meanstd,
            "lab": lambda s, r: color_transfer_lab(s, r, alpha=0.8),
            "lut_linear": lambda s, r: lut_transfer_with_curve(s, r, "linear"),
            "lut_scurve": lambda s, r: lut_transfer_with_curve(s, r, "s-curve"),
        }

        for name, method in methods.items():
            result = method(content, style)
            results[name] = result

            assert result.shape == content.shape
            assert result.dtype == np.float32
            assert np.all(result >= 0) and np.all(result <= 1)

            output_path = temp_dir / f"result_{name}.jpg"
            save_image(result, str(output_path))
            assert output_path.exists()

        np.testing.assert_allclose(results["lut_linear"], results["histogram"], atol=1e-6)
        for name in ["meanstd", "lab", "lut_scurve"]:
            assert not np.allclose(results[name], results["histogram"], atol=1e-4)

    def test_caching_workflow(self, sample_images):
        """Test caching integration with workflow."""
        content_path, style_path = sample_images

        content = load_image(str(content_path))
        style = load_image(str(style_path))
        cache = StyleTransferCache(max_size=5)
        calls = 0

        def compute():
            nonlocal calls
            calls += 1
            return color_transfer_meanstd(content, style)

        result1 = cache.get_or_compute(key="test_key", compute_func=compute)
        result2 = cache.get_or_compute(key="test_key", compute_func=compute)

        assert calls == 1
        assert result1 is not result2
        assert result1.shape == content.shape
        assert result1.dtype == np.float32
        expected = color_transfer_meanstd(content, style)
        np.testing.assert_allclose(result1, expected, atol=1e-6)
        assert cache.stats() == {"hits": 1, "misses": 1, "size": 1}

    def test_batch_processing_workflow(self, temp_dir):
        """Test complete batch processing workflow."""
        content_dir = temp_dir / "content"
        content_dir.mkdir()
        rng = np.random.default_rng(2030)

        for i in range(5):
            pixels = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(content_dir / f"img_{i}.jpg")

        style_pixels = rng.integers(140, 231, size=(128, 128, 3), dtype=np.uint8)
        style_path = temp_dir / "style.jpg"
        Image.fromarray(style_pixels).save(style_path)
        style = load_image(str(style_path))

        output_dir = temp_dir / "output"
        processor = BatchProcessor(
            transfer_method=color_transfer_meanstd,
            max_workers=2,
        )

        results = processor.process_directory(
            content_dir=content_dir,
            style_image=style_path,
            output_dir=output_dir,
        )

        expected_names = {f"styled_img_{i}.jpg" for i in range(5)}
        assert processor.failed_files == []
        assert len(results) == 5
        assert {result_path.name for result_path in results} == expected_names
        for result_path in results:
            assert result_path.exists()
            processed = load_image(str(result_path))
            assert processed.shape == (128, 128, 3)
            assert np.all(processed >= 0) and np.all(processed <= 1)
            np.testing.assert_allclose(
                processed.mean(axis=(0, 1)),
                style.mean(axis=(0, 1)),
                atol=0.02,
            )

    def test_selective_transfer_workflow(self, sample_images, temp_dir):
        """Test selective transfer with different modes."""
        content_path, style_path = sample_images

        content = load_image(str(content_path))
        style = load_image(str(style_path))
        expected_full = match_histograms_multichannel(content, style)

        results = {}
        for mode in ["shadows", "midtones", "highlights", "full"]:
            result = selective_color_transfer(content, style, mode=mode)
            results[mode] = result

            assert result.shape == content.shape
            assert result.dtype == np.float32
            assert np.all(result >= 0) and np.all(result <= 1)

            output_path = temp_dir / f"selective_{mode}.jpg"
            save_image(result, str(output_path))
            assert output_path.exists()

        np.testing.assert_allclose(results["full"], expected_full, atol=1e-6)
        for mode in ["shadows", "midtones", "highlights"]:
            assert not np.allclose(results[mode], expected_full, atol=1e-4)

    def test_intensity_blending_workflow(self, sample_images, temp_dir):
        """Test intensity blending workflow."""
        content_path, style_path = sample_images

        content = load_image(str(content_path))
        style = load_image(str(style_path))
        result = color_transfer_meanstd(content, style)

        for intensity in [0.0, 0.25, 0.5, 0.75, 1.0]:
            blended = blend_images(content, result, intensity=intensity)

            assert blended.shape == content.shape
            assert blended.dtype == content.dtype
            assert np.all(blended >= 0) and np.all(blended <= 1)

            if intensity == 0.0:
                np.testing.assert_allclose(blended, content, atol=1e-10)
            elif intensity == 1.0:
                np.testing.assert_allclose(blended, result, atol=1e-10)
            else:
                expected = content * (1 - intensity) + result * intensity
                np.testing.assert_allclose(blended, expected, atol=1e-6)

            output_path = temp_dir / f"blended_{intensity:.2f}.jpg"
            save_image(blended, str(output_path))
            assert output_path.exists()


class TestErrorRecovery:
    """Test error handling and recovery scenarios."""

    def test_invalid_file_handling(self, tmp_path):
        """Test handling of invalid files."""
        with pytest.raises(FileNotFoundError):
            load_image(str(tmp_path / "nonexistent_file.jpg"))

    def test_different_size_images(self):
        """Test known-answer matching for images with different sizes."""
        rng = np.random.default_rng(2031)
        content = rng.random((256, 256, 3), dtype=np.float32)
        reference = np.empty((512, 512, 3), dtype=np.float32)
        reference[:, :, 0] = 0.25
        reference[:, :, 1] = 0.5
        reference[:, :, 2] = 0.75

        result = match_histograms_multichannel(content, reference)
        assert result.shape == content.shape
        assert result.dtype == np.float32
        for channel, expected_value in enumerate([0.25, 0.5, 0.75]):
            np.testing.assert_allclose(result[:, :, channel], expected_value, atol=1e-6)

    def test_grayscale_to_rgb(self, temp_dir):
        """Test handling of grayscale images."""
        gray_img = Image.new("L", (256, 256), color=128)
        gray_path = temp_dir / "gray.png"
        gray_img.save(gray_path)

        loaded = load_image(str(gray_path))
        assert loaded.shape == (256, 256, 3)
        np.testing.assert_array_equal(loaded[:, :, 0], loaded[:, :, 1])
        np.testing.assert_array_equal(loaded[:, :, 1], loaded[:, :, 2])
        np.testing.assert_allclose(loaded, 128 / 255, atol=1e-12)

    def test_batch_with_errors(self, temp_dir):
        """Test batch processing with some failing files."""
        content_dir = temp_dir / "content"
        content_dir.mkdir()
        rng = np.random.default_rng(2032)

        for i in range(3):
            pixels = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(content_dir / f"valid_{i}.png")

        invalid_path = content_dir / "invalid.jpg"
        invalid_path.write_bytes(b"not a valid jpeg file")

        style_pixels = rng.integers(140, 231, size=(128, 128, 3), dtype=np.uint8)
        style_path = temp_dir / "style.png"
        Image.fromarray(style_pixels).save(style_path)

        output_dir = temp_dir / "output"
        processor = BatchProcessor(
            transfer_method=color_transfer_meanstd,
            max_workers=2,
        )

        results = processor.process_directory(
            content_dir=content_dir,
            style_image=style_path,
            output_dir=output_dir,
        )

        assert len(results) == 3
        assert {result_path.name for result_path in results} == {
            f"styled_valid_{i}.png" for i in range(3)
        }
        for result_path in results:
            loaded = load_image(str(result_path))
            assert loaded.shape == (128, 128, 3)

        assert len(processor.failed_files) == 1
        failed_path, error_message = processor.failed_files[0]
        assert failed_path == invalid_path
        assert error_message.startswith(("Image load error:", "Unexpected error:"))
        assert invalid_path.name in error_message


class TestPerformanceIntegration:
    """Test performance-related integration scenarios."""

    def test_large_image_processing(self):
        """Test processing of a large deterministic image."""
        rng = np.random.default_rng(2033)
        large_img = rng.random((1024, 1024, 3), dtype=np.float32)
        style_img = rng.random((1024, 1024, 3), dtype=np.float32) * 0.4 + 0.5

        result = color_transfer_meanstd(large_img, style_img)
        assert result.shape == large_img.shape
        assert result.dtype == np.float32
        assert np.all(result >= 0) and np.all(result <= 1)
        np.testing.assert_allclose(
            result.mean(axis=(0, 1)),
            style_img.mean(axis=(0, 1)),
            atol=0.01,
        )
        assert not np.allclose(result, large_img, atol=0.05)

    def test_memory_efficiency(self):
        """Repeated mean/std transfers should not retain per-call buffers."""
        rng = np.random.default_rng(2034)
        images = [rng.random((128, 128, 3), dtype=np.float32) for _ in range(10)]
        style = rng.random((128, 128, 3), dtype=np.float32) * 0.4 + 0.5
        style_mean = style.mean(axis=(0, 1))

        # Warm up lazy imports and one-time allocations before tracing.
        color_transfer_meanstd(images[0], style)
        gc.collect()

        tracemalloc.start()
        try:
            gc.collect()
            retained_before, _ = tracemalloc.get_traced_memory()
            for img in images:
                result = color_transfer_meanstd(img, style)
                assert result.shape == img.shape
                assert result.dtype == img.dtype
                assert np.all(result >= 0) and np.all(result <= 1)
                np.testing.assert_allclose(result.mean(axis=(0, 1)), style_mean, atol=0.01)
                del result
            gc.collect()
            retained_after, _ = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        retained_growth = retained_after - retained_before
        assert retained_growth < style.nbytes, (
            f"Repeated transfers retained {retained_growth} bytes; "
            "expected less than one style buffer"
        )

    def test_cache_effectiveness(self):
        """Test cache effectiveness with repeated operations."""
        rng = np.random.default_rng(2035)
        content = rng.random((128, 128, 3), dtype=np.float32)
        style = rng.random((128, 128, 3), dtype=np.float32) * 0.4 + 0.5
        cache = StyleTransferCache(max_size=10)
        calls = 0

        def compute():
            nonlocal calls
            calls += 1
            return color_transfer_meanstd(content, style)

        result1 = cache.get_or_compute(key="test", compute_func=compute)
        result2 = cache.get_or_compute(key="test", compute_func=compute)

        assert calls == 1
        assert result1 is not result2
        assert result1.shape == content.shape
        assert result1.dtype == np.float32
        expected = color_transfer_meanstd(content, style)
        np.testing.assert_allclose(result1, expected, atol=1e-6)
        assert cache.stats() == {"hits": 1, "misses": 1, "size": 1}


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_minimum_size_image(self):
        """A 1x1 transfer maps constant source pixels to the style values."""
        tiny = np.array([[[0.2, 0.4, 0.6]]], dtype=np.float32)
        style = np.array([[[0.75, 0.5, 0.25]]], dtype=np.float32)

        result = color_transfer_meanstd(tiny, style)
        assert result.shape == (1, 1, 3)
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, style, atol=1e-6)

    def test_uniform_image(self):
        """A flat image maps to the reference channel means."""
        uniform = np.full((100, 100, 3), 0.5, dtype=np.float32)
        rng = np.random.default_rng(2036)
        varied = rng.random((100, 100, 3), dtype=np.float32)

        result = color_transfer_meanstd(uniform, varied)
        assert result.shape == uniform.shape
        assert result.dtype == np.float32
        reference_means = varied.mean(axis=(0, 1))
        for channel in range(3):
            np.testing.assert_allclose(result[:, :, channel], reference_means[channel], atol=1e-6)
            assert np.ptp(result[:, :, channel]) < 1e-6

    def test_extreme_contrast(self):
        """Extreme contrast input keeps constant channels at reference means."""
        rng = np.random.default_rng(2037)
        extreme = np.zeros((100, 100, 3), dtype=np.float32)
        extreme[:, :, 0] = rng.integers(0, 2, size=(100, 100)).astype(np.float32)
        normal = rng.random((100, 100, 3), dtype=np.float32)

        result = color_transfer_meanstd(extreme, normal)
        assert result.shape == extreme.shape
        assert result.dtype == np.float32
        assert np.all(result >= 0) and np.all(result <= 1)
        normal_means = normal.mean(axis=(0, 1))
        for channel in [1, 2]:
            np.testing.assert_allclose(result[:, :, channel], normal_means[channel], atol=1e-6)
        red_levels = np.unique(result[:, :, 0])
        assert len(red_levels) == 2
        assert float(red_levels[-1] - red_levels[0]) > 0.5
        assert float(result[:, :, 0].std()) > 0.1

    def test_zero_intensity_blending(self):
        """Test blending with zero intensity returns the source."""
        rng = np.random.default_rng(2038)
        content = rng.random((128, 128, 3), dtype=np.float32)
        style = rng.random((128, 128, 3), dtype=np.float32) * 0.4 + 0.5
        result = color_transfer_meanstd(content, style)

        blended = blend_images(content, result, intensity=0.0)
        assert blended.shape == content.shape
        assert blended.dtype == content.dtype
        np.testing.assert_array_equal(blended, content)

    def test_full_intensity_blending(self):
        """Test blending with full intensity returns the styled image."""
        rng = np.random.default_rng(2039)
        content = rng.random((128, 128, 3), dtype=np.float32)
        style = rng.random((128, 128, 3), dtype=np.float32) * 0.4 + 0.5
        result = color_transfer_meanstd(content, style)

        blended = blend_images(content, result, intensity=1.0)
        assert blended.shape == content.shape
        assert blended.dtype == content.dtype
        np.testing.assert_array_equal(blended, result)


class TestCrossCuttingWorkflows:
    """Test cross-cutting behavior changes in analysis and loading APIs."""

    def test_daltonize_zero_intensity_returns_simulation(self):
        """Zero intensity should return the dichromatic simulation baseline."""
        rng = np.random.default_rng(2040)
        original = rng.random((64, 64, 3), dtype=np.float32)
        simulated = ColorBlindSimulator().simulate_deuteranopia(original)

        zero = daltonize(original, "deuteranopia", intensity=0.0)
        assert zero.dtype == np.float32
        assert zero.shape == original.shape
        np.testing.assert_array_equal(zero, simulated)
        assert not np.allclose(zero, original, atol=1e-4)

        corrected = daltonize(original, "deuteranopia", intensity=1.0)
        assert corrected.shape == original.shape
        assert corrected.dtype == np.float32
        assert not np.allclose(corrected, simulated, atol=1e-4)

        half = daltonize(original, "deuteranopia", intensity=0.5)
        assert half.shape == original.shape
        assert half.dtype == np.float32
        assert not np.allclose(half, simulated, atol=1e-4)
        assert not np.allclose(half, corrected, atol=1e-4)

    def test_comparison_ssim_small_image_and_ranking(self):
        """SSIM handles small images and ranking keeps identity for SSIM."""
        rng = np.random.default_rng(2041)
        source = rng.random((4, 4, 3), dtype=np.float32)
        reference = rng.random((4, 4, 3), dtype=np.float32) * 0.4 + 0.5

        assert MethodComparison.compute_ssim(source, source) == pytest.approx(1.0, abs=1e-6)
        with pytest.raises(ValueError):
            MethodComparison.compute_ssim(
                np.zeros((2, 2, 3), dtype=np.float32),
                np.zeros((2, 2, 3), dtype=np.float32),
            )

        comparison = MethodComparison()
        results = comparison.compare_methods(
            source,
            reference,
            {"identity": lambda s, r: s.copy()},
        )
        assert set(results) == {"baseline", "identity"}
        assert np.isfinite(results["identity"]["ssim"])

        ssim_ranking = comparison.rank_methods(results, "ssim")
        assert ssim_ranking == [("identity", results["identity"]["ssim"])]
        assert comparison.find_best_method(results, "ssim") == ssim_ranking[0]
        assert comparison.rank_methods(results, "color_distance") == []

    def test_loader_max_dimension_default_and_explicit_limit(self, temp_dir):
        """Loading applies no side limit by default and resizes when asked."""
        rng = np.random.default_rng(2042)
        pixels = rng.integers(0, 256, size=(48, 96, 3), dtype=np.uint8)
        image_path = temp_dir / "wide.png"
        Image.fromarray(pixels).save(image_path)

        default_loaded = load_image(str(image_path))
        assert default_loaded.shape == (48, 96, 3)
        np.testing.assert_allclose(default_loaded, pixels / 255.0, atol=1e-12)

        unchanged = load_image(str(image_path), max_dimension=200)
        assert unchanged.shape == (48, 96, 3)
        np.testing.assert_allclose(unchanged, default_loaded, atol=1e-12)

        limited = load_image(str(image_path), max_dimension=24)
        assert limited.shape == (12, 24, 3)
        assert np.all(limited >= 0) and np.all(limited <= 1)
        np.testing.assert_allclose(
            limited.mean(axis=(0, 1)),
            default_loaded.mean(axis=(0, 1)),
            atol=0.05,
        )
        assert np.ptp(limited) > 0.1
