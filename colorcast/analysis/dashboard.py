"""CVD accessibility dashboard - compare all three deficiencies at once.

Public API
----------
- :data:`DEFICIENCIES` - tuple of supported deficiency names.
- :data:`DEFICIENCY_LABELS` - display labels keyed by deficiency name.
- :func:`heatmap_title` - compact display title for a deficiency heatmap.
- :class:`DashboardResult` - container for original, three simulations, three
  error maps, and per-deficiency summary statistics.
- :func:`compute_dashboard` - run all three CVD simulations and error maps
  in parallel and return a :class:`DashboardResult`.
- :func:`format_summary_table` - format the summary as a text table.
- :func:`generate_dashboard_report` - render the dashboard as a full-
  resolution Matplotlib figure and save to a file.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from colorcast.analysis.appearance import AppearanceSpace
from colorcast.analysis.error_map import ErrorMap, get_error_map
from colorcast.processing.simulation import ColorBlindSimulator

if TYPE_CHECKING:
    from matplotlib.axes import Axes

DEFICIENCIES: tuple[str, ...] = ("protanopia", "deuteranopia", "tritanopia")
DEFICIENCY_LABELS: dict[str, str] = {
    "protanopia": "Protanopia (red-blind)",
    "deuteranopia": "Deuteranopia (green-blind)",
    "tritanopia": "Tritanopia (blue-blind)",
}

# Private aliases kept for backwards compatibility with existing callers.
_DEFICIENCIES = DEFICIENCIES
_DEFICIENCY_LABELS = DEFICIENCY_LABELS

_DEFICIENCY_INITIALS: dict[str, str] = {
    "protanopia": "P",
    "deuteranopia": "D",
    "tritanopia": "T",
}


def heatmap_title(deficiency: str, metric_label: str) -> str:
    """Return the display title for a dashboard heatmap.

    The metric label is decorated with one parenthesized deficiency initial,
    for example ``"ICtCp (P)"`` for protanopia.  If the label already carries
    that suffix it is returned unchanged so labels are not doubled.
    """
    initial = _DEFICIENCY_INITIALS.get(deficiency)
    if initial is None:
        initial = deficiency[:1].upper() if deficiency else "?"
    suffix = f" ({initial})"
    if metric_label.endswith(suffix):
        return metric_label
    return f"{metric_label}{suffix}"


_heatmap_title = heatmap_title


@dataclass
class DashboardResult:
    """Container returned by :func:`compute_dashboard`.

    Attributes
    ----------
    original : np.ndarray
        The source image, float32 (H, W, 3), values in [0, 1].
    simulated : dict[str, np.ndarray]
        Simulated images keyed by deficiency name.
    error_maps : dict[str, ErrorMap]
        :class:`ErrorMap` instances keyed by deficiency name.
    summary : dict[str, dict[str, float]]
        Per-deficiency summary stats: ``mean_error``, ``median_error``,
        ``p95_error``, ``percent_affected``.
    """

    original: np.ndarray
    simulated: dict[str, np.ndarray]
    error_maps: dict[str, ErrorMap]
    summary: dict[str, dict[str, float]]

    @property
    def metric_label(self) -> str:
        """Human-readable label for the ΔE metric used in this dashboard.

        Reads ``appearance_delta_name`` from the first error map. Returns
        ``"CIEDE2000"`` if no appearance space was set.

        Raises
        ------
        ValueError
            If ``error_maps`` is empty.
        """
        if not self.error_maps:
            raise ValueError("DashboardResult.error_maps is empty; no metric label is available.")
        first = next(iter(self.error_maps.values()))
        return first.appearance_delta_name or "CIEDE2000"


def compute_dashboard(
    image_array: np.ndarray,
    max_workers: int | None = None,
    *,
    appearance: AppearanceSpace | None = None,
) -> DashboardResult:
    """Run all three CVD simulations and error maps in parallel.

    Args:
        image_array: Source image, any numeric dtype, shape (H, W, 3).
        max_workers: Passed to ``ThreadPoolExecutor``.  Defaults to the
            number of deficiencies (3).
        appearance: Optional perceptually uniform color space.  When
            provided, each error map will include an appearance-aware
            per-pixel ΔE, and the summary table will rank deficiencies
            by the appearance metric.

    Returns:
        :class:`DashboardResult`
    """
    from colorcast.processing.image_loader import normalize_to_float32

    image_array = normalize_to_float32(image_array)
    simulator = ColorBlindSimulator()

    def _simulate_and_map(deficiency: str) -> tuple[str, np.ndarray, ErrorMap, dict[str, float]]:
        sim = simulator.transform_color_space(image_array, deficiency)  # type: ignore[arg-type]
        # When appearance space is provided, we skip CIEDE2000 computation
        # because the summary will prefer the appearance metric anyway.
        # This avoids redundant computation.
        em = get_error_map(
            image_array,
            sim,
            compute_dE00=(appearance is None),
            appearance=appearance,
        )
        stats = _summarize(em)
        return deficiency, sim, em, stats

    simulated: dict[str, np.ndarray] = {}
    error_maps: dict[str, ErrorMap] = {}
    summary: dict[str, dict[str, float]] = {}

    workers = max_workers if max_workers is not None else len(DEFICIENCIES)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_simulate_and_map, d) for d in DEFICIENCIES]
        for future in futures:
            deficiency, sim, em, stats = future.result()
            simulated[deficiency] = sim
            error_maps[deficiency] = em
            summary[deficiency] = stats

    return DashboardResult(
        original=image_array,
        simulated=simulated,
        error_maps=error_maps,
        summary=summary,
    )


def _summarize(em: ErrorMap) -> dict[str, float]:
    """Derive scalar summary statistics from an ErrorMap.

    Uses ``ErrorMap.preferred_metric()`` to select the best available
    per-pixel color-difference array.
    """
    ce = em.preferred_metric()

    if ce.size == 0:
        return {
            "mean_error": float("nan"),
            "median_error": float("nan"),
            "p95_error": float("nan"),
            "percent_affected": float("nan"),
        }
    # Threshold of 1.0 ΔE is the classic just-noticeable-difference (JND).
    # For CIEDE2000 and ΔE_ITP (scaled by 720), 1.0 ≈ one JND.
    # For CIE76, the scale is different but 1.0 remains a reasonable threshold.
    return {
        "mean_error": float(np.mean(ce)),
        "median_error": float(np.median(ce)),
        "p95_error": float(np.percentile(ce, 95)),
        "percent_affected": float(np.count_nonzero(ce > 1.0) / ce.size * 100),
    }


def format_summary_table(result: DashboardResult) -> str:
    """
    Format the deficiency summary as a monospace-aligned table string.

    Args:
        result: A pre-computed :class:`DashboardResult` whose ``summary``
            dict holds per-deficiency scalar statistics.

    Returns:
        Monospace-aligned plain-text table with one row per deficiency
        (mean ΔE, median ΔE, p95 ΔE, and affected-area percentage).
        A deficiency missing from ``result.summary`` renders as ``n/a``.
    """
    header = (
        f"{'Deficiency':<16}  {'Mean ΔE':>10}  "
        f"{'Median ΔE':>12}  {'p95 ΔE':>10}  {'Affected %':>12}"
    )
    lines = [header, "-" * 68]
    for deficiency in DEFICIENCIES:
        label = deficiency.capitalize()[:13]
        s = result.summary.get(deficiency)
        if s is None:
            lines.append(f"{label:<16}  {'n/a':>10}  {'n/a':>12}  {'n/a':>10}  {'n/a':>12}")
            continue
        lines.append(
            f"{label:<16}  "
            f"{s.get('mean_error', 0):>10.3f}  "
            f"{s.get('median_error', 0):>12.3f}  "
            f"{s.get('p95_error', 0):>10.3f}  "
            f"{s.get('percent_affected', 0):>11.1f}%"
        )
    return "\n".join(lines)


def generate_dashboard_report(
    result: DashboardResult,
    output_path: str,
    title: str = "CVD Accessibility Dashboard",
) -> str:
    """Render the dashboard as a full-resolution Matplotlib PNG.

    Layout::
        Row 0 - [           Original (centered)           ]
        Row 1 - [Protanopia]   [Deuteranopia]  [Tritanopia]
        Row 2 - [Metric (P)] [Metric (D)] [Metric (T)]
        Row 3 - (empty, reserved for summary table and caption)

    A summary table and a short caption explaining how to read the
    metric heatmaps are placed below the grid.

    Args:
        result: Result from :func:`compute_dashboard`.
        output_path: File path for the output PNG.  Parent directories are
            created when missing.
        title: Overall figure title.

    Returns:
        The ``output_path`` that was written.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    orig = np.clip(result.original, 0, 1)

    fig = Figure(figsize=(18, 16))
    FigureCanvasAgg(fig)
    axes = fig.subplots(4, 3)
    fig.suptitle(title, x=0.02, y=0.98, fontsize=15, fontfamily="monospace")

    # Row 0: Original - centered in the middle column
    axes[0, 0].axis("off")
    axes[0, 2].axis("off")
    axes[0, 1].imshow(orig)
    axes[0, 1].set_title("Original", fontfamily="monospace", fontsize=10)
    axes[0, 1].axis("off")

    # Row 1: three simulations
    for col, deficiency in enumerate(DEFICIENCIES):
        sim = np.clip(result.simulated[deficiency], 0, 1)
        axes[1, col].imshow(sim)
        label = DEFICIENCY_LABELS.get(deficiency, deficiency.capitalize())
        axes[1, col].set_title(label, fontfamily="monospace", fontsize=10)
        axes[1, col].axis("off")

    # Row 2: three metric heatmaps
    metric_label = result.metric_label
    for col, deficiency in enumerate(DEFICIENCIES):
        em = result.error_maps.get(deficiency)
        if em is not None:
            _show_heatmap(axes[2, col], em.preferred_metric())
            axes[2, col].set_title(heatmap_title(deficiency, metric_label), fontsize=11)

    # Row 3: empty - reserved for the summary table and caption below
    for col in range(3):
        axes[3, col].axis("off")

    # Summary table - built with explicit column widths so data aligns
    summary_text = format_summary_table(result)
    fig.text(0.05, 0.1, summary_text, fontfamily="monospace", fontsize=10)

    # Caption explaining how to read the metric heatmaps
    caption = (
        f"{metric_label} heatmaps show, per pixel, the selected metric value\n"
        "for each simulated deficiency.  Red or bright regions indicate\n"
        "larger values, while dark regions indicate smaller values.  The\n"
        "hot colormap is normalized so the brightest pixel in each\n"
        "heatmap represents the maximum metric value for that deficiency."
    )
    fig.text(0.05, 0.025, caption, fontfamily="monospace", fontsize=10)

    fig.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    return output_path


def _show_heatmap(ax: Axes, metric: np.ndarray) -> None:
    """Render a metric heatmap on a Matplotlib axis.

    NaN and infinite entries are replaced with zero so a partial NaN map
    still shows its finite values, and an all-NaN map renders as a flat zero
    heatmap instead of collapsing.
    """
    if metric.size == 0:
        ax.imshow(np.zeros((1, 1)), cmap="hot", vmin=0, vmax=1)
        ax.axis("off")
        return
    clean = np.nan_to_num(metric, nan=0.0, posinf=0.0, neginf=0.0)
    vmax = float(np.nanmax(clean))
    if vmax < 1e-6:
        ax.imshow(np.zeros_like(clean), cmap="hot", vmin=0, vmax=1)
    else:
        ax.imshow(clean / vmax, cmap="hot", vmin=0, vmax=1)
    ax.axis("off")
