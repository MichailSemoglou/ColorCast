"""Tests for path sanitization in colorcast.utils.exceptions."""

import pytest

from colorcast.utils.exceptions import (
    ImageLoadError,
    ImageProcessingError,
    InvalidImageFormatError,
    ValidationError,
)


class TestPathSanitization:
    """File paths in error messages are masked unless show_path is set."""

    def test_two_segment_posix_path_masked(self):
        """A shallow absolute path such as /etc/passwd is fully masked."""
        err = ImageProcessingError("cannot open /etc/passwd for reading")

        assert "passwd" not in str(err)
        assert "etc" not in str(err)
        assert "/***/" in str(err)

    def test_two_segment_posix_path_with_extension_masked(self):
        """A shallow path with a filename extension is fully masked."""
        err = ImageProcessingError("failed to read /tmp/x.png")

        assert "x.png" not in str(err)
        assert "/***/" in str(err)

    def test_long_posix_path_middle_masked(self):
        """Longer POSIX paths keep middle-masking: leading segments hidden."""
        err = ImageProcessingError("failed to read /home/user/secret/photo.png")

        assert "/home/user/" not in str(err)
        assert "/***/" in str(err)
        # Trailing segments survive, matching the historical behavior.
        assert "secret/photo.png" in str(err)

    def test_windows_drive_path_masked(self):
        """A drive-letter path with a terminal segment is masked."""
        err = ImageProcessingError(r"could not read C:\f.png")

        assert "f.png" not in str(err)
        assert "\\***\\" in str(err)

    def test_quoted_windows_drive_path_masked(self):
        """A double-quoted drive path is masked and the quotes survive."""
        err = ImageProcessingError('could not read "C:\\f.png"')

        assert "f.png" not in str(err)
        assert str(err) == 'could not read "\\***\\"'

    @pytest.mark.parametrize(
        "message, expected",
        [
            ('could not read "C:\\f.png": bad header', 'could not read "\\***\\": bad header'),
            ("could not read C:\\f.png: bad header", "could not read \\***\\: bad header"),
        ],
    )
    def test_windows_drive_path_delimiters_preserved(self, message: str, expected: str):
        """Quote and colon delimiters after a masked drive path survive."""
        err = ImageProcessingError(message)

        assert "f.png" not in str(err)
        assert str(err) == expected

    @pytest.mark.parametrize(
        "message",
        [
            "could not read 'C:\\f.png'",
            "could not read C:\\f.png.",
            "could not read (C:\\f.png)",
        ],
    )
    def test_windows_drive_path_with_filename_punctuation_masked(self, message: str):
        """Punctuation legal in file names stays masked, delimiter or not."""
        err = ImageProcessingError(message)

        assert "f.png" not in str(err)
        assert "\\***\\" in str(err)

    def test_long_windows_path_middle_masked(self):
        """Longer Windows paths keep middle-masking with the drive letter."""
        err = ImageProcessingError(r"could not read C:\Users\name\file.png")

        assert "Users" not in str(err)
        assert "name" not in str(err)
        assert "\\***\\" in str(err)
        assert "file.png" in str(err)

    def test_show_path_preserves_message(self):
        """show_path=True leaves the original message untouched."""
        message = "cannot open /etc/passwd for reading"

        err = ImageProcessingError(message, show_path=True)

        assert str(err) == message


class TestSubclassSanitization:
    """Every subclass raises with the sanitized message string."""

    @pytest.mark.parametrize(
        "exc_type",
        [ImageLoadError, InvalidImageFormatError, ValidationError],
    )
    def test_subclasses_raise_with_sanitized_message(self, exc_type: type[ImageProcessingError]):
        with pytest.raises(exc_type) as exc_info:
            raise exc_type("bad file /etc/passwd encountered")

        assert "passwd" not in str(exc_info.value)
        assert "/***/" in str(exc_info.value)

    def test_base_exception_raises_sanitized(self):
        with pytest.raises(ImageProcessingError, match=r"/\*\*\*/"):
            raise ImageProcessingError("bad file /etc/passwd encountered")
