"""Tests for image loading and preprocessing."""

import numpy as np
import pytest
from PIL import Image
from skimage import io

from colorcast.processing.image_loader import (
    ensure_rgb,
    load_image,
    load_image_with_meta,
    save_image,
)
from colorcast.utils.exceptions import InvalidImageFormatError, ValidationError


class TestEnsureRgb:
    """Tests for RGB conversion utility."""

    def test_ensure_rgb_from_grayscale(self):
        """Test conversion of grayscale to RGB."""
        rng = np.random.default_rng(0)
        grayscale = rng.random((100, 100))
        rgb = ensure_rgb(grayscale)

        assert rgb.shape == (100, 100, 3)
        assert np.all(rgb[:, :, 0] == rgb[:, :, 1])
        assert np.all(rgb[:, :, 1] == rgb[:, :, 2])

    def test_ensure_rgb_from_single_channel(self):
        """Test conversion of single channel image."""
        rng = np.random.default_rng(1)
        single = rng.random((100, 100, 1))
        rgb = ensure_rgb(single)

        assert rgb.shape == (100, 100, 3)
        assert np.all(rgb[:, :, 0] == rgb[:, :, 1])

    def test_ensure_rgb_from_rgb(self):
        """Test that RGB image is unchanged."""
        rng = np.random.default_rng(2)
        rgb = rng.random((100, 100, 3))
        result = ensure_rgb(rgb)

        assert result.shape == rgb.shape
        assert np.all(result == rgb)

    def test_ensure_rgb_from_rgba(self):
        """RGBA input is composited onto a white background."""
        rgba = np.zeros((4, 4, 4), dtype=np.float32)
        rgba[:, :, 0] = 1.0  # red
        rgba[:, :, 3] = 1.0  # fully opaque

        rgb = ensure_rgb(rgba)

        assert rgb.shape == (4, 4, 3)
        np.testing.assert_allclose(rgb, rgba[:, :, :3], atol=1e-6)

        rgba[:, :, 3] = 0.0  # fully transparent becomes white
        rgb = ensure_rgb(rgba)
        np.testing.assert_allclose(rgb, 1.0, atol=1e-6)

        rgba[:, :, 3] = 0.5  # half transparent blends toward white
        rgb = ensure_rgb(rgba)
        np.testing.assert_allclose(rgb[:, :, 0], 1.0, atol=1e-6)
        np.testing.assert_allclose(rgb[:, :, 1], 0.5, atol=1e-6)

    def test_ensure_rgb_from_rgba_uint8(self):
        """Compositing preserves the input dtype for integer images."""
        rgba = np.zeros((2, 2, 4), dtype=np.uint8)
        rgba[:, :, 0] = 200
        rgba[:, :, 3] = 255  # fully opaque

        rgb = ensure_rgb(rgba)

        assert rgb.dtype == np.uint8
        np.testing.assert_array_equal(rgb, rgba[:, :, :3])

    @pytest.mark.parametrize("dtype", [np.int16, np.int32])
    def test_ensure_rgb_rgba_signed_integer_raises(self, dtype):
        """Signed integer RGBA input is rejected."""
        img = np.zeros((2, 2, 4), dtype=dtype)

        with pytest.raises(InvalidImageFormatError, match="Signed integer"):
            ensure_rgb(img)

    def test_ensure_rgb_rgba_uint64_raises(self):
        """64-bit integer RGBA input is rejected (float64 cannot hold it)."""
        img = np.zeros((2, 2, 4), dtype=np.uint64)

        with pytest.raises(InvalidImageFormatError, match="not supported"):
            ensure_rgb(img)

    def test_ensure_rgb_invalid_channels_2d(self):
        """Test that 2D image is converted."""
        rng = np.random.default_rng(3)
        img = rng.random((100, 100))
        result = ensure_rgb(img)

        assert result.shape == (100, 100, 3)

    def test_ensure_rgb_invalid_channels_5ch(self):
        """Test that 5-channel image raises error."""
        rng = np.random.default_rng(4)
        img = rng.random((100, 100, 5))

        with pytest.raises(InvalidImageFormatError):
            ensure_rgb(img)

    def test_ensure_rgb_invalid_dimensions_1d(self):
        """Test that 1D array raises error."""
        rng = np.random.default_rng(5)
        img = rng.random((100,))

        with pytest.raises(InvalidImageFormatError):
            ensure_rgb(img)

    def test_ensure_rgb_invalid_dimensions_4d(self):
        """Test that 4D array raises error."""
        rng = np.random.default_rng(6)
        img = rng.random((100, 100, 3, 2))

        with pytest.raises(InvalidImageFormatError):
            ensure_rgb(img)


class TestLoadImage:
    """Tests for image loading functionality."""

    def test_load_image_creates_test_files(self, tmp_path):
        """Test loading actual image files."""
        rng = np.random.default_rng(7)
        test_img = (rng.random((50, 50, 3)) * 255).astype(np.uint8)

        png_path = tmp_path / "test.png"
        io.imsave(png_path, test_img)

        loaded = load_image(str(png_path))

        assert loaded.shape == (50, 50, 3)
        assert loaded.dtype == np.float64
        assert np.all(loaded >= 0) and np.all(loaded <= 1)

    def test_load_image_with_max_dimension(self, tmp_path):
        """Test loading with dimension limit."""
        rng = np.random.default_rng(8)
        large_img = (rng.random((100, 200, 3)) * 255).astype(np.uint8)
        img_path = tmp_path / "large.png"
        io.imsave(img_path, large_img)

        loaded = load_image(str(img_path), max_dimension=150)

        assert max(loaded.shape[0], loaded.shape[1]) <= 150
        assert loaded.shape[2] == 3

    def test_load_image_with_max_pixels(self, tmp_path):
        """Test loading with pixel limit."""
        rng = np.random.default_rng(9)
        img = (rng.random((100, 100, 3)) * 255).astype(np.uint8)
        img_path = tmp_path / "test.png"
        io.imsave(img_path, img)

        loaded = load_image(str(img_path), max_pixels=50000)

        assert loaded.shape == (100, 100, 3)

    def test_load_image_accepts_wide_image_without_dimension_cap(self, tmp_path):
        """A 9000x1000 image under the 50 MP budget passes with no max_dimension."""
        img_path = tmp_path / "wide.png"
        Image.new("RGB", (9000, 1000), color=(120, 60, 200)).save(img_path)

        loaded = load_image(str(img_path))

        assert loaded.shape == (1000, 9000, 3)
        assert loaded.dtype == np.float64

    def test_load_image_honors_max_dimension_above_8192(self, tmp_path):
        """An explicit max_dimension above 8192 is not clamped to 8K."""
        img_path = tmp_path / "wide.png"
        Image.new("RGB", (9000, 100), color=(120, 60, 200)).save(img_path)

        loaded = load_image(str(img_path), max_dimension=8500)

        assert loaded.shape[1] == 8500
        assert max(loaded.shape[0], loaded.shape[1]) == 8500

    def test_load_image_with_meta_reports_original_shape(self, tmp_path):
        """load_image_with_meta reports original metadata alongside the image."""
        rng = np.random.default_rng(10)
        gray = (rng.random((20, 30)) * 255).astype(np.uint8)
        img_path = tmp_path / "gray.png"
        io.imsave(img_path, gray)

        loaded, meta = load_image_with_meta(str(img_path))

        assert loaded.shape == (20, 30, 3)
        assert meta.original_ndim == 2
        assert meta.original_channels == 0

    def test_header_read_decompression_bomb_raises_validation_error(self, tmp_path, monkeypatch):
        """Pillow decompression bombs should stop before a full decode fallback.

        Args:
            tmp_path: Temporary directory fixture used to create a small image file.
            monkeypatch: Fixture used to replace ``io.imread`` with a function that
                would fail if the loader fell back to a full decode.

        Returns:
            None: The test passes when the expected ``ValidationError`` is raised.
        """
        from colorcast.processing import image_loader

        img_path = tmp_path / "bomb.png"
        Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(img_path)

        def fail_imread(*args, **kwargs):
            raise AssertionError("full decode should not be attempted")

        monkeypatch.setattr(image_loader.io, "imread", fail_imread)

        with pytest.raises(ValidationError, match="decompression bomb"):
            image_loader._get_image_dimensions(str(img_path), max_pixels=10)

    def test_pillow_decompression_bomb_error_is_wrapped(self, tmp_path, monkeypatch):
        """Pillow DecompressionBombError is converted to ValidationError."""
        from colorcast.processing import image_loader

        img_path = tmp_path / "small.png"
        Image.new("RGB", (10, 10)).save(img_path)

        def raise_bomb(*args, **kwargs):
            raise Image.DecompressionBombError("decompression bomb")

        monkeypatch.setattr(Image, "open", raise_bomb)

        with pytest.raises(ValidationError, match="decompression bomb"):
            image_loader._get_image_dimensions(str(img_path), max_pixels=1000)

    def test_get_image_dimensions_does_not_mutate_pil_global_limit(self, tmp_path, monkeypatch):
        """Header probing must not change PIL.Image.MAX_IMAGE_PIXELS, even temporarily."""
        from colorcast.processing import image_loader

        img_path = tmp_path / "small.png"
        Image.new("RGB", (100, 100)).save(img_path)
        sentinel = 123_456_789
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", sentinel)
        observed = []
        real_open = Image.open

        def tracking_open(*args, **kwargs):
            observed.append(Image.MAX_IMAGE_PIXELS)
            return real_open(*args, **kwargs)

        monkeypatch.setattr(Image, "open", tracking_open)

        width, height = image_loader._get_image_dimensions(str(img_path), max_pixels=10000)

        assert (width, height) == (100, 100)
        assert observed == [sentinel]
        current_limit = Image.MAX_IMAGE_PIXELS
        assert current_limit == sentinel

    def test_load_image_decompression_bomb_raises_validation_error(self, tmp_path):
        """A decompression bomb surfaces as ValidationError from the public API."""
        img_path = tmp_path / "bomb.png"
        Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(img_path)

        with pytest.raises(ValidationError, match="decompression bomb"):
            load_image(str(img_path), max_pixels=10)

    def test_load_image_extreme_aspect_ratio_keeps_nonzero_dimensions(self, tmp_path):
        """Extreme aspect ratios must not resize a dimension to zero pixels."""
        rng = np.random.default_rng(11)
        wide_img = (rng.random((1, 20000, 3)) * 255).astype(np.uint8)
        img_path = tmp_path / "wide.png"
        io.imsave(img_path, wide_img)

        loaded = load_image(str(img_path), max_dimension=100)

        assert loaded.shape[0] >= 1
        assert loaded.shape[1] >= 1
        assert max(loaded.shape[0], loaded.shape[1]) <= 100

    def test_header_read_rejects_multiframe_stack(self, monkeypatch):
        """Multi-frame TIFF-like arrays should not be treated as a single image.

        Args:
            monkeypatch: Fixture used to replace ``io.imread`` with a stub that
                returns a multi-frame array shape.

        Returns:
            None: The test passes when the loader raises ``InvalidImageFormatError``
            for the unsupported multi-frame input.
        """
        from colorcast.processing import image_loader

        monkeypatch.setattr(
            image_loader.io, "imread", lambda path: np.zeros((2, 4, 6, 3), dtype=np.uint8)
        )

        with pytest.raises(InvalidImageFormatError, match="Multi-frame"):
            image_loader._get_image_dimensions("dummy.tiff")


class TestSaveImage:
    """Tests for save_image dtype validation."""

    def test_save_float32(self, tmp_path):
        """Float32 arrays are rounded to uint8 and written as a PNG."""
        rows = np.linspace(0.0, 1.0, 10, dtype=np.float32)
        green = np.where(np.arange(10) % 2 == 0, 0.25, 0.5).astype(np.float32)
        img = np.empty((10, 10, 3), dtype=np.float32)
        img[:, :, 0] = rows[:, None]
        img[:, :, 1] = green[:, None]
        img[:, :, 2] = 1.0
        out = tmp_path / "out.png"

        save_image(img, str(out))

        assert out.exists()
        with Image.open(out) as saved:
            assert saved.format == "PNG"
            assert saved.size == (10, 10)
            assert saved.mode == "RGB"
            loaded = np.asarray(saved)
        assert loaded.shape == (10, 10, 3)
        assert loaded.dtype == np.uint8
        assert np.all(loaded[0, :, 0] == 0)
        assert np.all(loaded[-1, :, 0] == 255)
        assert np.all(loaded[0::2, :, 1] == 64)
        assert np.all(loaded[1::2, :, 1] == 128)
        assert np.all(loaded[:, :, 2] == 255)

    def test_save_uint8(self, tmp_path):
        """Uint8 arrays round-trip exactly through PNG saving."""
        rng = np.random.default_rng(12)
        img = rng.integers(0, 256, size=(10, 10, 3), dtype=np.uint8)
        out = tmp_path / "out.png"

        save_image(img, str(out))

        assert out.exists()
        with Image.open(out) as saved:
            assert saved.format == "PNG"
            assert saved.size == (10, 10)
            assert saved.mode == "RGB"
            loaded = np.asarray(saved)
        assert loaded.shape == (10, 10, 3)
        assert loaded.dtype == np.uint8
        np.testing.assert_array_equal(loaded, img)

    @pytest.mark.parametrize("dtype", [np.int16, np.float16, np.uint16, bool])
    def test_save_unsupported_dtype_raises(self, tmp_path, dtype):
        """Unsupported dtypes raise instead of writing a corrupt file."""
        img = np.zeros((10, 10, 3), dtype=dtype)

        with pytest.raises(InvalidImageFormatError, match="Unsupported dtype"):
            save_image(img, str(tmp_path / "out.png"))
