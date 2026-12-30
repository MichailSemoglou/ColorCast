"""Tests for the enhanced validators in colorcast.utils.validators_enhanced."""

import numpy as np
import pytest
from PIL import Image
from skimage import io

from colorcast.processing.image_loader import normalize_to_float32
from colorcast.utils import validators_enhanced
from colorcast.utils.exceptions import ValidationError
from colorcast.utils.validators_enhanced import (
    ALLOWED_IMAGE_EXTENSIONS,
    validate_file_path,
    validate_float_parameter,
    validate_image_array,
    validate_image_file,
    validate_image_size,
)


class TestSpoofedFileRejection:
    """Magic-number verification via validate_image_file."""

    def test_png_renamed_to_jpg_is_rejected(self, tmp_path):
        """A valid PNG renamed to .jpg fails magic-number check."""
        rng = np.random.default_rng(13)
        img = (rng.random((16, 16, 3)) * 255).astype(np.uint8)
        real_png = tmp_path / "real.png"
        spoofed_jpg = tmp_path / "spoofed.jpg"
        io.imsave(real_png, img)
        real_png.rename(spoofed_jpg)

        with pytest.raises(ValidationError, match="File type mismatch"):
            validate_image_file(str(spoofed_jpg), ALLOWED_IMAGE_EXTENSIONS)

    def test_valid_jpg_passes(self, tmp_path):
        """A valid JPEG passes the magic-number check."""
        rng = np.random.default_rng(14)
        img = (rng.random((16, 16, 3)) * 255).astype(np.uint8)
        jpg_path = tmp_path / "real.jpg"
        io.imsave(jpg_path, img)

        validate_image_file(str(jpg_path), ALLOWED_IMAGE_EXTENSIONS)

    def test_valid_png_passes(self, tmp_path):
        """A valid PNG passes the magic-number check."""
        rng = np.random.default_rng(15)
        img = (rng.random((16, 16, 3)) * 255).astype(np.uint8)
        png_path = tmp_path / "real.png"
        io.imsave(png_path, img)

        validate_image_file(str(png_path), ALLOWED_IMAGE_EXTENSIONS)

    def test_unknown_pil_format_renamed_to_png_is_rejected(self, tmp_path, monkeypatch):
        """An unmapped Pillow format renamed to an allowed extension is rejected."""
        ppm_path = tmp_path / "real.ppm"
        Image.new("RGB", (8, 8), color=(10, 20, 30)).save(ppm_path, format="PPM")
        spoofed_png = tmp_path / "spoofed.png"
        ppm_path.rename(spoofed_png)
        monkeypatch.setattr(validators_enhanced, "_HAS_IMGHDR", False)

        with pytest.raises(ValidationError, match="Unsupported image type"):
            validate_image_file(str(spoofed_png), ALLOWED_IMAGE_EXTENSIONS)

    def test_valid_png_passes_in_pillow_branch(self, tmp_path, monkeypatch):
        """An allowlisted format still passes when the Pillow branch is used."""
        rng = np.random.default_rng(16)
        img = (rng.random((16, 16, 3)) * 255).astype(np.uint8)
        png_path = tmp_path / "real.png"
        io.imsave(png_path, img)
        monkeypatch.setattr(validators_enhanced, "_HAS_IMGHDR", False)

        validate_image_file(str(png_path), ALLOWED_IMAGE_EXTENSIONS)


class TestNanInfRejection:
    """NaN and Inf pixel rejection via validate_image_array."""

    def test_nan_pixels_rejected(self):
        """validate_image_array raises ValidationError for NaN pixels."""
        rng = np.random.default_rng(17)
        clean = rng.random((8, 8, 3)).astype(np.float32)
        corrupted = clean.copy()
        corrupted[2, 2, 1] = np.nan

        with pytest.raises(ValidationError, match="NaN"):
            validate_image_array(corrupted, max_pixels=10000)

    def test_inf_pixels_rejected(self):
        """validate_image_array raises ValidationError for Inf pixels."""
        rng = np.random.default_rng(18)
        clean = rng.random((8, 8, 3)).astype(np.float32)
        corrupted = clean.copy()
        corrupted[3, 3, 0] = np.inf

        with pytest.raises(ValidationError, match="infinite"):
            validate_image_array(corrupted, max_pixels=10000)

    def test_clean_image_passes(self):
        """A valid float32 image passes NaN/Inf checks."""
        rng = np.random.default_rng(19)
        clean = rng.random((8, 8, 3)).astype(np.float32)

        result = validate_image_array(clean, max_pixels=10000)

        np.testing.assert_array_equal(result, clean)

    def test_nan_rejected_after_clip_in_float_pipeline(self):
        """A NaN introduced in a float32 array survives np.clip and is caught."""
        arr = np.zeros((8, 8, 3), dtype=np.float32)
        arr[0, 0, 0] = np.nan
        arr_clipped = np.clip(arr, 0.0, 255.0)

        with pytest.raises(ValidationError, match="NaN"):
            validate_image_array(arr_clipped, max_pixels=10000, dtype_range=(0.0, 255.0))


class TestDtypeAwareRange:
    """Range validation is dtype-aware."""

    def test_uint8_pixels_pass_default_range(self):
        """The default (0.0, 1.0) range does not reject valid uint8 images."""
        rng = np.random.default_rng(20)
        img = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)

        result = validate_image_array(img, max_pixels=10000)

        np.testing.assert_array_equal(result, img)

    def test_float_pixels_above_range_rejected(self):
        """Floating-point arrays still enforce the default (0.0, 1.0) range."""
        img = np.full((8, 8, 3), 1.5, dtype=np.float32)

        with pytest.raises(ValidationError, match="out of range"):
            validate_image_array(img, max_pixels=10000)

    def test_float_pixels_below_range_rejected(self):
        """Negative floating-point values are rejected by the default range."""
        img = np.full((8, 8, 3), -0.1, dtype=np.float32)

        with pytest.raises(ValidationError, match="out of range"):
            validate_image_array(img, max_pixels=10000)

    def test_custom_float_range_is_enforced(self):
        """An explicit dtype_range still governs floating-point arrays."""
        within = np.full((8, 8, 3), 128.0, dtype=np.float32)
        validate_image_array(within, max_pixels=10000, dtype_range=(0.0, 255.0))

        outside = np.full((8, 8, 3), 300.0, dtype=np.float32)
        with pytest.raises(ValidationError, match="out of range"):
            validate_image_array(outside, max_pixels=10000, dtype_range=(0.0, 255.0))

    def test_dtype_range_none_skips_range_check(self):
        """Passing dtype_range=None disables the range check."""
        img = np.full((8, 8, 3), 2.0, dtype=np.float32)

        result = validate_image_array(img, max_pixels=10000, dtype_range=None)

        np.testing.assert_array_equal(result, img)


class TestMalformedShapeRejection:
    """normalize_to_float32 rejects non-(H, W, 3) inputs."""

    def test_2d_grayscale_rejected(self):
        """A 2D array raises ValueError."""
        rng = np.random.default_rng(21)
        img = rng.random((8, 8)).astype(np.float32)

        with pytest.raises(ValueError, match="Expected image with shape"):
            normalize_to_float32(img)

    def test_4channel_rgba_rejected(self):
        """A 4-channel array raises ValueError."""
        rng = np.random.default_rng(22)
        img = rng.random((8, 8, 4)).astype(np.float32)

        with pytest.raises(ValueError, match="Expected image with shape"):
            normalize_to_float32(img)

    def test_1d_array_rejected(self):
        """A 1D array raises ValueError."""
        arr = np.array([0, 128, 255], dtype=np.uint8)

        with pytest.raises(ValueError, match="Expected image with shape"):
            normalize_to_float32(arr)

    def test_hw3_passes(self):
        """An (H, W, 3) uint8 array normalises successfully."""
        img = np.full((4, 4, 3), 128, dtype=np.uint8)

        result = normalize_to_float32(img)

        assert result.shape == (4, 4, 3)
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, 128 / 255, atol=0.01)


class TestPathContainment:
    """validate_file_path base-dir containment regression tests.

    The old startswith-based check admitted sibling-prefix directories
    (e.g. /data would allow /data-leaks). The relative_to-based check
    must reject those.
    """

    def test_path_inside_base_dir_passes(self, tmp_path):
        base = tmp_path / "data"
        base.mkdir()
        inside = base / "img.png"
        inside.touch()

        result = validate_file_path(str(inside), allowed_base_dirs=(base,))
        assert result == inside.resolve()

    def test_sibling_prefix_rejected(self, tmp_path):
        """A sibling directory whose name is a prefix of the base is rejected."""
        base = tmp_path / "data"
        base.mkdir()
        sibling = tmp_path / "data-leaks"
        sibling.mkdir()
        inside_sibling = sibling / "img.png"
        inside_sibling.touch()

        with pytest.raises(ValidationError, match="not within allowed"):
            validate_file_path(str(inside_sibling), allowed_base_dirs=(base,))

    def test_path_outside_base_rejected(self, tmp_path):
        base = tmp_path / "data"
        base.mkdir()
        outside = tmp_path / "somewhere" / "img.png"
        outside.parent.mkdir()
        outside.touch()

        with pytest.raises(ValidationError, match="not within allowed"):
            validate_file_path(str(outside), allowed_base_dirs=(base,))

    def test_multiple_base_dirs_first_fails_second_passes(self, tmp_path):
        base_a = tmp_path / "a"
        base_b = tmp_path / "b"
        base_a.mkdir()
        base_b.mkdir()
        inside_b = base_b / "img.png"
        inside_b.touch()

        result = validate_file_path(
            str(inside_b),
            allowed_base_dirs=(base_a, base_b),
        )
        assert result == inside_b.resolve()

    def test_path_traversal_rejected(self, tmp_path):
        base = tmp_path / "data"
        base.mkdir()
        traversal = base / ".." / "outside.txt"
        traversal.resolve().parent.mkdir(parents=True, exist_ok=True)
        traversal.resolve().touch()

        with pytest.raises(ValidationError, match="Path traversal"):
            validate_file_path(str(traversal), allowed_base_dirs=(base,))


class TestExtensionCaseInsensitivity:
    """Extension matching is case-insensitive on both sides."""

    def test_uppercase_allowed_extension_accepted(self, tmp_path):
        """An allowed extension given in uppercase still matches a lowercase file."""
        img = tmp_path / "photo.png"
        img.touch()

        result = validate_file_path(str(img), allowed_extensions=(".PNG",))

        assert result == img.resolve()


class TestFloatParameterTypeHandling:
    """Numeric-type handling in validate_float_parameter."""

    def test_bool_rejected(self):
        """bool is not accepted even though bool subclasses int."""
        with pytest.raises(ValidationError, match="must be a number"):
            validate_float_parameter(True, "flag", 0.0, 1.0)

    def test_numpy_float32_accepted(self):
        result = validate_float_parameter(np.float32(0.5), "alpha", 0.0, 1.0)

        assert result == pytest.approx(0.5)
        assert isinstance(result, float)

    def test_numpy_integer_accepted(self):
        result = validate_float_parameter(np.int64(1), "alpha", 0.0, 1.0)

        assert result == pytest.approx(1.0)


class TestMaxDimensionContract:
    """max_dimension default and explicit override behavior."""

    def test_wide_image_passes_without_dimension_limit(self):
        """A 9000x1000 image under the 50 MP budget passes with no side cap."""
        img = np.zeros((1000, 9000, 3), dtype=np.uint8)

        result = validate_image_array(img)

        assert result.shape == (1000, 9000, 3)

    def test_explicit_max_dimension_above_8192_is_honored(self):
        """An explicit max_dimension above 8192 accepts the matching side length."""
        img = np.zeros((1000, 9000, 3), dtype=np.uint8)

        result = validate_image_array(img, max_dimension=9000)

        assert result.shape == (1000, 9000, 3)

    def test_explicit_max_dimension_is_enforced(self):
        """An explicit max_dimension below a side length is still enforced."""
        img = np.zeros((1000, 9000, 3), dtype=np.uint8)

        with pytest.raises(ValidationError, match="dimension too large"):
            validate_image_array(img, max_dimension=8192)


class TestPixelBudgetConsistency:
    """validate_image_size and validate_image_array count height * width pixels."""

    def test_channels_do_not_inflate_pixel_budget(self):
        """A 5000x5000x1000 broadcast view has 25 MP, not 25 GP."""
        img = np.broadcast_to(np.zeros(1, dtype=np.float32), (5000, 5000, 1000))

        validate_image_size(img)

    def test_100x100x3_under_custom_limit_passes(self):
        """A 100x100x3 image counts 10000 pixels, not 30000."""
        img = np.zeros((100, 100, 3), dtype=np.float32)

        validate_image_size(img, max_pixels=20000)

    def test_both_validators_agree_on_pixel_threshold(self):
        """validate_image_size and validate_image_array enforce the same threshold."""
        img = np.zeros((100, 100, 3), dtype=np.float32)

        for limit in (9999, 10000, 10100):
            if limit < 10000:
                with pytest.raises(ValidationError, match="too large"):
                    validate_image_size(img, max_pixels=limit)
                with pytest.raises(ValidationError, match="too large"):
                    validate_image_array(img, max_pixels=limit)
            else:
                validate_image_size(img, max_pixels=limit)
                validate_image_array(img, max_pixels=limit)
