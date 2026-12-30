"""Custom exceptions for ColorCast."""

import re

# Path-masking patterns for error messages. Each matches an absolute path
# token of two or more segments; the terminal segment is included so that
# short paths such as "/etc/passwd" or "C:\f.png" are masked instead of
# leaking. When a trailing separator follows the second segment, longer
# paths keep the previous middle-masking shape ("/a/b/c" becomes "/***/c").
# Trade-off: any slash-delimited fragment with two or more segments is
# masked, whether or not it is a real path.
#
# The drive-letter alternative stops before double quotes and colons (both
# forbidden in real Windows file names) and accepts common error-message
# delimiters in its lookahead, so a quoted path like "C:\f.png" or a
# colon-joined one like "C:\f.png: bad header" is masked without swallowing
# the delimiter.
_POSIX_PATH_PATTERN = re.compile(r"/[^/\s]+/[^/\s]+/?")
_WINDOWS_PATH_PATTERN = re.compile(
    r"\\[^\\\s]+\\[^\\\s]+\\?|[A-Za-z]:\\[^\\\s\":]+(?=[\s\"')\]},:;.!?]|$)"
)


class ImageProcessingError(Exception):
    """Base exception for image processing errors."""

    def __init__(self, message: str, *, show_path: bool = False) -> None:
        """
        Initialize image processing error.

        Args:
            message: Error message
            show_path: If False, sanitizes file paths from message for security
        """
        if not show_path:
            # Sanitize file paths from message
            message = _POSIX_PATH_PATTERN.sub(r"/***/", message)
            message = _WINDOWS_PATH_PATTERN.sub(r"\\***\\", message)
        super().__init__(message)


class ImageLoadError(ImageProcessingError):
    """Raised when image fails to load."""


class InvalidImageFormatError(ImageProcessingError):
    """Raised when image format is not supported."""


class ValidationError(ImageProcessingError):
    """Raised when input validation fails."""
