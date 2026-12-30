"""Integration tests for ColorCast."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from colorcast import (
    apply_curve,
    blend_images,
    color_transfer_meanstd,
    load_image,
    lut_transfer_with_curve,
    match_histograms_multichannel,
    registry,
    save_image,
    selective_color_transfer,
)
from colorcast.processing.batch import BatchProcessor
from colorcast.processing.cache import StyleTransferCache


@pytest.fixture
def sample_image_rgb():
    """Create a deterministic sample RGB image spanning the full range."""
    return np.random.default_rng(2026).random((256, 256, 3), dtype=np.float32)


@pytest.fixture
def sample_style_image():
    """Create a deterministic style image in the upper tonal range."""
    rng = np.random.default_rng(2027)
    return rng.random((256, 256, 3), dtype=np.float32) * 0.4 + 0.5


class TestIntegrationWorkflow:
    """Test complete workflows integrating multiple components."""

    def test_complete_histogram_workflow(self, sample_image_rgb, sample_style_image):
        """Test complete histogram matching workflow."""
        result = match_histograms_multichannel(sample_image_rgb, sample_style_image)

        assert result.shape == sample_image_rgb.shape
        assert result.dtype == sample_image_rgb.dtype
        assert np.all(result >= 0) and np.all(result <= 1)
        np.testing.assert_allclose(
            result.mean(axis=(0, 1)),
            sample_style_image.mean(axis=(0, 1)),
            atol=0.01,
        )
        assert not np.allclose(result, sample_image_rgb, atol=0.05)

    def test_complete_meanstd_workflow(self, sample_image_rgb, sample_style_image):
        """Test complete mean/std transfer workflow."""
        result = color_transfer_meanstd(sample_image_rgb, sample_style_image)

        assert result.shape == sample_image_rgb.shape
        assert result.dtype == sample_image_rgb.dtype
        assert np.all(result >= 0) and np.all(result <= 1)
        np.testing.assert_allclose(
            result.mean(axis=(0, 1)),
            sample_style_image.mean(axis=(0, 1)),
            atol=0.01,
        )
        np.testing.assert_allclose(
            result.std(axis=(0, 1)),
            sample_style_image.std(axis=(0, 1)),
            atol=0.01,
        )
        assert not np.allclose(result, sample_image_rgb, atol=0.05)

    def test_complete_lut_workflow(self, sample_image_rgb, sample_style_image):
        """Test complete LUT workflow with curves."""
        expected_linear = match_histograms_multichannel(sample_image_rgb, sample_style_image)
        results = {
            curve_type: lut_transfer_with_curve(sample_image_rgb, sample_style_image, curve_type)
            for curve_type in ["linear", "s-curve", "contrast"]
        }
        for result in results.values():
            assert result.shape == sample_image_rgb.shape
            assert result.dtype == sample_image_rgb.dtype
            assert np.all(result >= 0) and np.all(result <= 1)

        np.testing.assert_allclose(results["linear"], expected_linear, atol=1e-6)
        expected_contrast = apply_curve(expected_linear, "contrast")
        np.testing.assert_allclose(results["contrast"], expected_contrast, atol=1e-6)
        assert not np.allclose(results["s-curve"], expected_linear, atol=1e-4)
        assert not np.allclose(results["contrast"], expected_linear, atol=1e-4)

    def test_complete_selective_workflow(self, sample_image_rgb, sample_style_image):
        """Test complete selective transfer workflow."""
        expected_full = match_histograms_multichannel(sample_image_rgb, sample_style_image)
        results = {}
        for mode in ["shadows", "midtones", "highlights", "full"]:
            result = selective_color_transfer(sample_image_rgb, sample_style_image, mode=mode)
            results[mode] = result
            assert result.shape == sample_image_rgb.shape
            assert result.dtype == sample_image_rgb.dtype
            assert np.all(result >= 0) and np.all(result <= 1)

        np.testing.assert_allclose(results["full"], expected_full, atol=1e-6)
        for mode in ["shadows", "midtones", "highlights"]:
            assert not np.allclose(results[mode], expected_full, atol=1e-4)

    def test_complete_blending_workflow(self, sample_image_rgb, sample_style_image):
        """Test complete workflow with intensity blending."""
        styled = match_histograms_multichannel(sample_image_rgb, sample_style_image)

        intensities = [0.0, 0.25, 0.5, 0.75, 1.0]
        for intensity in intensities:
            result = blend_images(sample_image_rgb, styled, intensity)
            assert result.shape == sample_image_rgb.shape
            assert result.dtype == sample_image_rgb.dtype
            assert np.all(result >= 0) and np.all(result <= 1)

            if intensity == 0.0:
                np.testing.assert_allclose(result, sample_image_rgb, atol=1e-10)
            elif intensity == 1.0:
                np.testing.assert_allclose(result, styled, atol=1e-10)
            else:
                expected = sample_image_rgb * (1 - intensity) + styled * intensity
                np.testing.assert_allclose(result, expected, atol=1e-6)


class TestIntegrationWithCache:
    """Test integration with caching system."""

    def test_cached_workflow(self, sample_image_rgb, sample_style_image):
        """Test workflow with caching enabled."""
        cache = StyleTransferCache(max_size=10)
        calls = 0

        def compute():
            nonlocal calls
            calls += 1
            return match_histograms_multichannel(sample_image_rgb, sample_style_image)

        result1 = cache.get_or_compute(key="test", compute_func=compute)
        result2 = cache.get_or_compute(key="test", compute_func=compute)

        assert calls == 1
        assert result1 is not result2
        assert result1.shape == sample_image_rgb.shape
        assert result1.dtype == sample_image_rgb.dtype
        expected = match_histograms_multichannel(sample_image_rgb, sample_style_image)
        np.testing.assert_allclose(result1, expected, atol=1e-6)
        np.testing.assert_allclose(result1, result2, atol=1e-10)
        assert cache.stats() == {"hits": 1, "misses": 1, "size": 1}


class TestIntegrationWithRegistry:
    """Test integration with plugin registry."""

    def test_registry_workflow(self, sample_image_rgb, sample_style_image):
        """Test workflow using registry methods."""
        methods = registry.list_methods()
        assert {"histogram", "meanstd", "lab_reinhard", "lut_linear"}.issubset(methods)

        results = {}
        for method_id in methods:
            method = registry.get_method(method_id)
            reference = sample_style_image if method.requires_reference else None
            result = method.transfer(sample_image_rgb, reference)

            assert result.shape == sample_image_rgb.shape
            assert result.dtype == sample_image_rgb.dtype
            assert np.all(np.isfinite(result))
            assert np.all(result >= 0) and np.all(result <= 1)
            results[method_id] = result

        assert not np.allclose(results["histogram"], results["meanstd"], atol=1e-5)


class TestBatchIntegration:
    """Test batch processing integration."""

    def test_batch_directory_processing(self, tmp_path, sample_image_rgb, sample_style_image):
        """Test batch processing of a directory with default patterns."""
        content_dir = tmp_path / "content"
        content_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        names = ["test_0.jpg", "test_1.png", "test_2.jpg"]
        for name in names:
            save_image(sample_image_rgb, str(content_dir / name))
        (content_dir / "notes.txt").write_text("not an image\n", encoding="utf-8")
        save_image(sample_style_image, str(tmp_path / "style.jpg"))

        processor = BatchProcessor(
            transfer_method=match_histograms_multichannel,
            max_workers=2,
        )
        results = processor.process_directory(
            content_dir=content_dir,
            style_image=tmp_path / "style.jpg",
            output_dir=output_dir,
        )

        assert processor.failed_files == []
        assert len(results) == 3
        assert {result_path.name for result_path in results} == {f"styled_{name}" for name in names}
        for result_path in results:
            assert result_path.exists()
            assert result_path.suffix in {".jpg", ".png"}
            loaded = load_image(str(result_path))
            assert loaded.shape == sample_image_rgb.shape
            assert np.all(loaded >= 0) and np.all(loaded <= 1)


class TestMultiMethodPipeline:
    """Test complex pipelines with multiple methods."""

    def test_sequential_processing(self, sample_image_rgb, sample_style_image):
        """Test applying multiple methods sequentially."""
        result1 = match_histograms_multichannel(sample_image_rgb, sample_style_image)
        result2 = color_transfer_meanstd(result1, sample_style_image)
        final = blend_images(sample_image_rgb, result2, intensity=0.5)

        assert result2.shape == sample_image_rgb.shape
        assert result2.dtype == sample_image_rgb.dtype
        assert final.shape == sample_image_rgb.shape
        assert final.dtype == sample_image_rgb.dtype
        assert np.all(final >= 0) and np.all(final <= 1)

        expected_final = np.clip(sample_image_rgb * 0.5 + result2 * 0.5, 0.0, 1.0).astype(
            sample_image_rgb.dtype
        )
        np.testing.assert_allclose(final, expected_final, atol=1e-6)
        assert not np.allclose(final, sample_image_rgb, atol=0.01)

    def test_method_comparison(self, sample_image_rgb, sample_style_image):
        """Compare results from different methods."""
        methods = [
            match_histograms_multichannel,
            color_transfer_meanstd,
            lambda s, r: lut_transfer_with_curve(s, r, "s-curve"),
        ]

        results = []
        for method in methods:
            result = method(sample_image_rgb, sample_style_image)
            results.append(result)
            assert result.shape == sample_image_rgb.shape
            assert result.dtype == sample_image_rgb.dtype

        for first in range(len(results)):
            for second in range(first + 1, len(results)):
                message = f"Methods {first} and {second} produced identical results"
                assert not np.allclose(results[first], results[second], atol=1e-5), message


class TestCrossCuttingBehavior:
    """Test behavior shared across optional extras and processing APIs."""

    def test_core_import_skips_optional_gui_packages(self):
        """Importing colorcast should not load matplotlib or PyQt5."""
        code = (
            "import sys; import colorcast; "
            "assert 'matplotlib' not in sys.modules; "
            "assert 'PyQt5' not in sys.modules"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr

    def test_contrast_curve_clips_out_of_range_inputs(self):
        """The contrast curve clips inputs and stretches around mid-gray."""
        values = np.array([-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5], dtype=np.float32)
        expected = np.array([0.0, 0.0, 0.125, 0.5, 0.875, 1.0, 1.0], dtype=np.float32)

        result = apply_curve(values, "contrast")
        np.testing.assert_allclose(result, expected, atol=1e-7)
        np.testing.assert_array_equal(apply_curve(values, "linear"), values)

    def test_blend_images_normalizes_unsigned_integers(self):
        """Unsigned integer images are normalized to float32 before blending."""
        original = np.zeros((4, 4, 3), dtype=np.uint8)
        styled = np.full((4, 4, 3), 255, dtype=np.uint8)

        for intensity, expected_value in [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)]:
            blended = blend_images(original, styled, intensity)
            assert blended.shape == original.shape
            assert blended.dtype == np.float32
            np.testing.assert_allclose(blended, expected_value, atol=1e-6)
