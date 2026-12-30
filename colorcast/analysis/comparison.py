"""Algorithm comparison utilities for ColorCast.

This module provides tools to compare different color transfer methods
using quantitative metrics like PSNR, SSIM, and color distance.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
from skimage.metrics import structural_similarity as ssim

from colorcast.processing.image_loader import normalize_to_float32

logger = logging.getLogger(__name__)

# -- Metric direction: higher-is-better vs lower-is-better -----------------------
_METRIC_DIRECTION: dict[str, bool] = {
    "psnr": True,  # higher = better
    "ssim": True,  # higher = better
    "color_distance": False,  # lower = better
    "histogram_distance": False,  # lower = better
}

_NUMERIC_TYPES = (int, float, np.integer, np.floating)


def _require_metric(
    metrics: dict[str, float | str],
    metric: str,
    method: str,
) -> float:
    """Return *metric* for *method* as a float or raise a specific ValueError."""
    if metric not in metrics:
        raise ValueError(f"Method {method!r} is missing required metric {metric!r}.")
    value = metrics[metric]
    if isinstance(value, bool) or not isinstance(value, _NUMERIC_TYPES):
        raise ValueError(f"Method {method!r} metric {metric!r} must be numeric, got {value!r}.")
    return float(value)


class MethodComparison:
    """Compare transfer methods using various quality metrics."""

    @staticmethod
    def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
        """
        Compute Peak Signal-to-Noise Ratio.

        PSNR measures the quality of reconstruction. Higher values
        indicate better quality. Typically 20-40 dB range for images.

        Args:
            img1: First image (H, W, 3); unsigned integer dtypes are
                rescaled to [0, 1], floats are clipped to [0, 1]
            img2: Second image (H, W, 3), same handling as ``img1``

        Returns:
            PSNR value in dB as a plain float, infinity if images are identical

        Raises:
            ValueError: If the images differ in shape.

        Example:
            >>> psnr = MethodComparison.compute_psnr(img1, img2)
            >>> print(f"PSNR: {psnr:.2f} dB")
        """
        img1 = normalize_to_float32(img1)
        img2 = normalize_to_float32(img2)
        if img1.shape != img2.shape:
            raise ValueError(f"Shape mismatch: {img1.shape} vs {img2.shape}.")
        mse = np.mean((img1 - img2) ** 2)
        if mse == 0:
            return float("inf")
        return float(20 * np.log10(1.0 / np.sqrt(mse)))

    @staticmethod
    def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
        """
        Compute Structural Similarity Index.

        SSIM measures perceived quality based on structural information.
        Values range from -1 to 1, with 1 indicating perfect match.
        Values above 0.9 typically indicate good perceptual quality.

        The SSIM window is selected from ``min(7, height, width)`` and reduced
        to the nearest odd integer, so small images use the largest valid odd
        window that fits their shortest spatial dimension.

        Args:
            img1: First image (H, W, 3); unsigned integer dtypes are
                rescaled to [0, 1], floats are clipped to [0, 1]
            img2: Second image (H, W, 3), same handling as ``img1``

        Returns:
            SSIM value in range [-1, 1] as a plain float

        Raises:
            ValueError: If the images differ in shape, or if either spatial
                dimension is smaller than 3 pixels (SSIM cannot select a
                valid odd window below 3 px).

        Example:
            >>> ssim_val = MethodComparison.compute_ssim(img1, img2)
            >>> print(f"SSIM: {ssim_val:.4f}")
        """
        img1 = normalize_to_float32(img1)
        img2 = normalize_to_float32(img2)
        if img1.shape != img2.shape:
            raise ValueError(f"Shape mismatch: {img1.shape} vs {img2.shape}.")
        min_dimension = min(img1.shape[0], img1.shape[1])
        if min_dimension < 3:
            raise ValueError(
                f"SSIM requires images at least 3x3 pixels; got spatial shape {img1.shape[:2]}."
            )
        win_size = min(7, min_dimension)
        if win_size % 2 == 0:
            win_size -= 1
        value = ssim(
            img1,
            img2,
            channel_axis=-1,
            data_range=1.0,
            win_size=win_size,
        )
        return float(value)

    @staticmethod
    def compute_color_distance(source: np.ndarray, result: np.ndarray) -> float:
        """
        Compute average Euclidean color distance.

        Measures how much colors have shifted from original.
        Lower values indicate more subtle color changes.

        Args:
            source: Original image (H, W, 3); unsigned integer dtypes are
                rescaled to [0, 1], floats are clipped to [0, 1]
            result: Transferred image (H, W, 3), same handling as ``source``

        Returns:
            Average color distance as a plain float (lower = more subtle)

        Raises:
            ValueError: If the images differ in shape.

        Example:
            >>> dist = MethodComparison.compute_color_distance(source, result)
            >>> print(f"Color distance: {dist:.4f}")
        """
        source = normalize_to_float32(source)
        result = normalize_to_float32(result)
        if source.shape != result.shape:
            raise ValueError(f"Shape mismatch: {source.shape} vs {result.shape}.")
        diff = source - result
        return float(np.mean(np.sqrt(np.sum(diff**2, axis=2))))

    @staticmethod
    def compute_histogram_distance(img1: np.ndarray, img2: np.ndarray, bins: int = 256) -> float:
        """
        Compute Earth Mover's Distance between histograms.

        Measures difference in color distributions. Lower values
        indicate more similar histograms.  The 1-D Earth Mover's Distance
        is the sum of absolute differences between the cumulative normalized
        histograms, so the returned value is in histogram bin units and
        scales with ``bins``.  Compare values only when both sides use the
        same bin count.

        Args:
            img1: First image (H, W, 3); unsigned integer dtypes are
                rescaled to [0, 1], floats are clipped to [0, 1]
            img2: Second image (H, W, 3), same handling as ``img1``
            bins: Number of histogram bins

        Returns:
            Average histogram distance in bin units, as a plain float

        Raises:
            ValueError: If the images differ in shape.
        """
        img1 = normalize_to_float32(img1)
        img2 = normalize_to_float32(img2)
        if img1.shape != img2.shape:
            raise ValueError(f"Shape mismatch: {img1.shape} vs {img2.shape}.")
        distances = []
        for i in range(img1.shape[2]):
            hist1, _ = np.histogram(img1[:, :, i], bins=bins, range=(0, 1))
            hist2, _ = np.histogram(img2[:, :, i], bins=bins, range=(0, 1))

            # Normalize histograms
            hist1_sum = hist1.sum()
            hist2_sum = hist2.sum()
            hist1_norm = hist1 / (hist1_sum if hist1_sum > 0 else 1)
            hist2_norm = hist2 / (hist2_sum if hist2_sum > 0 else 1)

            # Compute 1-D Earth Mover's Distance (L1 of cumulative histograms)
            distance = np.sum(np.abs(np.cumsum(hist1_norm) - np.cumsum(hist2_norm)))
            distances.append(distance)

        return float(np.mean(distances))

    def _make_metrics(
        self,
        result: np.ndarray | None,
        source_img: np.ndarray,
        reference_img: np.ndarray,
        error_msg: str | None = None,
        *,
        label: str | None = None,
    ) -> dict[str, float | str]:
        """
        Build the standard four-metric dictionary for a method result.

        Each metric is computed in isolation: if one metric raises, that
        metric is recorded as NaN and the remaining metrics are still
        computed.  Per-metric error messages are joined under the
        ``_metric_errors`` key so callers can inspect what failed.

        Args:
            result: Transferred image array (H, W, 3), or None when the
                transfer method raised an error.
            source_img: Source image array (H, W, 3) in range [0, 1].
            reference_img: Reference image array (H, W, 3) in range [0, 1].
            error_msg: Human-readable error string stored under ``_error``
                when ``result`` is None.
            label: Optional method label used in error log messages.

        Returns:
            Dictionary with four numeric quality metrics:
            ``psnr``, ``ssim``, ``color_distance``, and
            ``histogram_distance``.  When ``result`` is None every metric
            is NaN; if ``error_msg`` was supplied an ``_error`` key is
            also included.  When an individual metric fails for a non-None
            result, that metric is NaN and ``_metric_errors`` records the
            failure.
        """
        if result is None:
            metrics: dict[str, float | str] = {
                "psnr": float("nan"),
                "ssim": float("nan"),
                "color_distance": float("nan"),
                "histogram_distance": float("nan"),
            }
            if error_msg is not None:
                metrics["_error"] = error_msg
            return metrics

        result_img = result
        metric_calls = (
            ("psnr", lambda: self.compute_psnr(result_img, reference_img)),
            ("ssim", lambda: self.compute_ssim(result_img, reference_img)),
            ("color_distance", lambda: self.compute_color_distance(source_img, result_img)),
            (
                "histogram_distance",
                lambda: self.compute_histogram_distance(result_img, reference_img),
            ),
        )
        metrics = {}
        metric_errors: list[str] = []
        for metric_name, compute in metric_calls:
            try:
                metrics[metric_name] = float(compute())
            except Exception as exc:  # noqa: BLE001 - isolate per-metric failures
                logger.error(
                    "Metric %r failed for %r: %s",
                    metric_name,
                    label or "method",
                    exc,
                    exc_info=True,
                )
                metrics[metric_name] = float("nan")
                metric_errors.append(f"{metric_name}: {exc}")
        if metric_errors:
            metrics["_metric_errors"] = "; ".join(metric_errors)
        return metrics

    def compare_methods(
        self,
        source: np.ndarray,
        reference: np.ndarray,
        methods: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]],
        include_baseline: bool = True,
    ) -> dict[str, dict[str, float | str]]:
        """
        Compare multiple transfer methods with various metrics.

        Args:
            source: Source image (H, W, 3) in range [0, 1]
            reference: Reference image (H, W, 3) in range [0, 1]
            methods: Dict of {method_name: transfer_function}
            include_baseline: Whether to include source-to-reference comparison

        Returns:
            Dict of metrics for each method.  If a transfer method raises,
            its metrics are all NaN and the error is stored under ``_error``.
            If a metric fails for one method or the baseline, that metric is
            NaN while the other metrics are still computed.

        Example:
            >>> comparison = MethodComparison()
            >>> methods = {
            ...     'histogram': match_histograms_multichannel,
            ...     'meanstd': color_transfer_meanstd,
            ... }
            >>> results = comparison.compare_methods(source, reference, methods)
            >>> for method, metrics in results.items():
            ...     print(f"{method}: PSNR={metrics['psnr']:.2f}")
        """
        results: dict[str, dict[str, float | str]] = {}

        # Include baseline (source vs reference) if requested
        if include_baseline:
            results["baseline"] = self._make_metrics(source, source, reference, label="baseline")

        # Compare each method
        for name, method in methods.items():
            try:
                result = method(source, reference)
            except Exception as exc:  # noqa: BLE001 - isolate per-method failures
                logger.error("Comparison method %r failed: %s", name, exc, exc_info=True)
                results[name] = self._make_metrics(
                    None, source, reference, error_msg=str(exc), label=name
                )
                continue

            results[name] = self._make_metrics(result, source, reference, label=name)

        return results

    def rank_methods(
        self,
        comparison_results: dict[str, dict[str, float | str]],
        primary_metric: str = "ssim",
        ascending: bool | None = None,
    ) -> list[tuple[str, float]]:
        """
        Rank methods by a specific metric.

        Identity-like methods (those whose ``color_distance`` is zero) are
        excluded only when ``primary_metric == "color_distance"``.  Fidelity
        and distribution metrics such as ``ssim``, ``psnr``, and
        ``histogram_distance`` retain identity methods in the ranking.

        Args:
            comparison_results: Results from compare_methods()
            primary_metric: Metric to rank by ('psnr', 'ssim', 'color_distance',
                'histogram_distance')
            ascending: If True, lower values rank first (for distances).
                If None, inferred from the metric direction. Explicit values
                override the automatic direction.

        Returns:
            List of (method_name, metric_value) tuples, sorted by rank

        Example:
            >>> comparison = MethodComparison()
            >>> results = comparison.compare_methods(source, reference, methods)
            >>> ranking = comparison.rank_methods(results, 'ssim')
            >>> for rank, (name, value) in enumerate(ranking, 1):
            ...     print(f"{rank}. {name}: {value:.4f}")
        """
        if ascending is None:
            ascending = not _METRIC_DIRECTION.get(primary_metric, True)

        ranked: list[tuple[str, float]] = []
        for name, metrics in comparison_results.items():
            value = metrics.get(primary_metric, float("nan"))
            if (
                name == "baseline"
                or isinstance(value, bool)
                or not isinstance(value, _NUMERIC_TYPES)
            ):
                continue
            numeric_value = float(value)
            if np.isnan(numeric_value):
                continue
            if primary_metric == "color_distance" and np.isclose(numeric_value, 0.0, atol=1e-9):
                continue
            ranked.append((name, numeric_value))
        return sorted(ranked, key=lambda x: x[1], reverse=not ascending)

    def generate_comparison_report(
        self,
        comparison_results: dict[str, dict[str, float | str]],
    ) -> str:
        """
        Generate human-readable comparison report.

        Args:
            comparison_results: Results from compare_methods()

        Returns:
            Formatted report string

        Example:
            >>> comparison = MethodComparison()
            >>> results = comparison.compare_methods(source, reference, methods)
            >>> report = comparison.generate_comparison_report(results)
            >>> print(report)
        """
        report = []
        report.append("Color Transfer Method Comparison")
        rule_width = 75
        report.append("=" * rule_width)

        # Header
        report.append(
            f"{'Method':<25} {'PSNR (dB)':<12} {'SSIM':<10} {'Color Dist':<12} {'Hist Dist':<12}"
        )
        report.append("-" * rule_width)

        # Results
        for method, metrics in comparison_results.items():
            error_msg = metrics.get("_error")
            if isinstance(error_msg, str):
                report.append(f"{method:<25} failed: {error_msg}")
                continue
            try:
                psnr = _require_metric(metrics, "psnr", method)
                ssim_value = _require_metric(metrics, "ssim", method)
                color_distance = _require_metric(metrics, "color_distance", method)
                histogram_distance = _require_metric(metrics, "histogram_distance", method)
            except ValueError as exc:
                report.append(f"{method:<25} incomplete: {exc}")
                continue
            report.append(
                f"{method:<25} "
                f"{psnr:>10.2f}  "
                f"{ssim_value:>8.4f}  "
                f"{color_distance:>10.4f}  "
                f"{histogram_distance:>10.4f}"
            )
            metric_errors = metrics.get("_metric_errors")
            if isinstance(metric_errors, str):
                report.append(f"{'':<25} metric errors: {metric_errors}")

        # Rankings
        report.append("\nRankings:")
        report.append("-" * rule_width)

        for metric in ("ssim", "psnr", "color_distance", "histogram_distance"):
            ranking = self.rank_methods(comparison_results, metric)
            report.append(f"\nBy {metric}:")
            for i, (name, value) in enumerate(ranking[:3], 1):
                report.append(f"  {i}. {name}: {value:.4f}")

        return "\n".join(report)

    def find_best_method(
        self,
        comparison_results: dict[str, dict[str, float | str]],
        metric: str = "ssim",
    ) -> tuple[str, float]:
        """
        Find the best method according to a specific metric.

        ``psnr``, ``ssim``, and ``histogram_distance`` measure fidelity to
        the reference image (higher PSNR/SSIM is better; lower histogram
        distance is better).  ``color_distance`` measures deviation from the
        source image (lower is better) - an identity method that returns
        the source unchanged is therefore excluded from color-distance
        ranking only.  Identity-like methods remain eligible for the other
        metrics.

        The direction (higher-is-better or lower-is-better) is inferred
        automatically from the metric name.

        Args:
            comparison_results: Results from compare_methods()
            metric: Metric to optimize ('psnr', 'ssim', 'color_distance',
                'histogram_distance')

        Returns:
            Tuple of (method_name, metric_value)

        Example:
            >>> comparison = MethodComparison()
            >>> results = comparison.compare_methods(source, reference, methods)
            >>> best_method, best_value = comparison.find_best_method(results, 'ssim')
            >>> print(f"Best method: {best_method} (SSIM={best_value:.4f})")
        """
        ranking = self.rank_methods(comparison_results, metric)
        if not ranking:
            raise ValueError(
                f"No valid results for metric {metric!r} - all methods failed or returned NaN."
            )
        return ranking[0]
