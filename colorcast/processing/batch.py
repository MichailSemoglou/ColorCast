"""Batch processing utilities for ColorCast."""

import logging
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from colorcast.processing.image_loader import load_image, save_image
from colorcast.utils.exceptions import ImageLoadError
from colorcast.utils.validators_enhanced import ALLOWED_IMAGE_EXTENSIONS

logger = logging.getLogger(__name__)

#: Default glob patterns covering every supported image extension in lower
#: and upper case.
DEFAULT_IMAGE_PATTERNS: tuple[str, ...] = tuple(
    pattern for ext in ALLOWED_IMAGE_EXTENSIONS for pattern in (f"*{ext}", f"*{ext.upper()}")
)


class BatchProcessor:
    """Process multiple images in batch with error handling and logging.

    Instances are safe for sequential reuse - call
    :meth:`process_directory` as many times as needed.  Do not share a single
    instance across overlapping concurrent calls; ``self.failed_files`` is
    reassigned (not appended) on each run.
    """

    def __init__(
        self,
        transfer_method: Callable[[np.ndarray, np.ndarray | None], np.ndarray],
        max_workers: int = 4,
        enable_parallel: bool = True,
        progress_callback: Callable[[int, int], None] | None = None,
    ):
        """
        Initialize batch processor.

        Args:
            transfer_method: Function to apply transfer, called as
                ``transfer_method(content, style)`` where ``style`` is None
                for reference-free methods
            max_workers: Number of parallel workers (default: 4). Ignored
                when ``enable_parallel=False``.
            enable_parallel: When False, process images sequentially
                regardless of ``max_workers``.
            progress_callback: Optional callback(int processed, int total)
        """
        self.transfer_method = transfer_method
        self.max_workers = 1 if not enable_parallel else max_workers
        self.progress_callback = progress_callback
        self.failed_files: list[tuple[Path, str]] = []

    def process_directory(
        self,
        content_dir: Path,
        style_image: Path | None,
        output_dir: Path,
        pattern: str | Iterable[str] | None = None,
    ) -> list[Path]:
        """
        Process all images in directory with same style.

        Args:
            content_dir: Directory with content images
            style_image: Path to style image, or None for methods that do
                not require a reference image
            output_dir: Directory for results
            pattern: Glob pattern or iterable of glob patterns to match.
                When None, uses :data:`DEFAULT_IMAGE_PATTERNS`, which covers
                every supported image extension in lower and upper case.

        Returns:
            List of output file paths
        """
        self.failed_files = []

        content_dir = Path(content_dir)
        if not content_dir.is_dir():
            raise FileNotFoundError(
                f"Content directory does not exist or is not a directory: {content_dir}"
            )
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if pattern is None:
            patterns: tuple[str, ...] = DEFAULT_IMAGE_PATTERNS
        elif isinstance(pattern, str):
            patterns = (pattern,)
        else:
            patterns = tuple(pattern)

        # Load style image once, if provided
        style = load_image(str(style_image)) if style_image is not None else None

        # Find all content images, deduplicated and sorted for reproducible
        # ordering.
        matched: set[Path] = set()
        for glob_pattern in patterns:
            matched.update(content_dir.glob(glob_pattern))
        content_files = sorted(matched)
        total = len(content_files)

        def process_single(
            content_path: Path,
        ) -> tuple[Path | None, tuple[Path, str] | None]:
            """Process single image with error handling.

            Returns:
                ``(output_path, None)`` on success, or
                ``(None, (content_path, error_message))`` on failure. Each
                worker returns its own outcome, so no state shared between
                threads is mutated here.
            """
            try:
                content = load_image(str(content_path))
                result = self.transfer_method(content, style)

                output_path = output_dir / f"styled_{content_path.name}"
                save_image(result, str(output_path))

                logger.info(f"Successfully processed: {content_path.name}")

                return output_path, None
            except (ImageLoadError, FileNotFoundError, OSError) as e:
                error_msg = f"Image load error: {e!s}"
                logger.error(f"Failed to process {content_path.name}: {error_msg}")
                return None, (content_path, error_msg)
            except Exception as e:  # noqa: BLE001
                # Broad on purpose: each worker isolates its own failure so
                # one bad image cannot abort the rest of the batch.
                error_msg = f"Unexpected error: {e!s}"
                logger.error(f"Failed to process {content_path.name}: {error_msg}")
                return None, (content_path, error_msg)

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            all_results = list(executor.map(process_single, content_files))

        # Merge per-worker outcomes, keeping successes and failures apart
        results = [path for path, _ in all_results if path is not None]
        failed_files = [failure for _, failure in all_results if failure is not None]

        # Store failed files for reporting
        self.failed_files = failed_files

        # Log summary
        success_count = len(results)
        failure_count = len(failed_files)
        logger.info(
            f"Batch processing complete: {success_count} successful, "
            f"{failure_count} failed out of {total} total files"
        )

        # Update progress callback with the final processed count (successes
        # plus failures). Empty batches skip the call so consumers computing
        # percentages never divide by zero.
        if self.progress_callback and total:
            self.progress_callback(success_count + failure_count, total)

        return results
