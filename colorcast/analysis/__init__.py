"""Analysis utilities for ColorCast.

This package provides tools for:
- Comparing different transfer methods using quantitative metrics
- Visualizing transfer results
- Experiment tracking for academic research
- Error map / difference analysis for color-blindness simulation
- Daltonization: re-encoding lost chromatic information
- CVD accessibility dashboard: compare deficiencies at once
- Perceptually uniform appearance spaces (ICtCp, CIELAB)
"""

from __future__ import annotations

import importlib
from typing import Any

from colorcast.analysis.appearance import (
    AppearanceDelta,
    AppearanceSpace,
    CIELABSpace,
    ICtCpSpace,
    make_appearance_space,
)
from colorcast.analysis.comparison import MethodComparison
from colorcast.analysis.daltonization import (
    apply_daltonization,
    daltonize,
)
from colorcast.analysis.dashboard import (
    DashboardResult,
    compute_dashboard,
    format_summary_table,
    generate_dashboard_report,
)
from colorcast.analysis.error_map import (
    ErrorMap,
    get_error_map,
    plot_error_heatmap,
    summarize_error_map,
)

# Visualization helpers require Matplotlib, which is an optional dependency
# (``colorcast[analysis]``).  Resolve them lazily so importing this package or
# any non-visual analysis entry point works without Matplotlib installed.
_LAZY_IMPORTS: dict[str, str] = {
    "create_side_by_side_comparison": "colorcast.analysis.visualization",
    "visualize_color_channels": "colorcast.analysis.visualization",
    "visualize_method_comparison": "colorcast.analysis.visualization",
    "visualize_transfer_result": "colorcast.analysis.visualization",
}


def __getattr__(name: str) -> Any:
    """Resolve lazily imported visualization exports on first access."""
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is not None:
        module = importlib.import_module(module_name)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return the public module attributes, including lazy exports."""
    return sorted(set(__all__) | set(globals()))


__all__ = [
    "AppearanceSpace",
    "AppearanceDelta",
    "CIELABSpace",
    "ICtCpSpace",
    "make_appearance_space",
    "MethodComparison",
    "visualize_transfer_result",
    "visualize_method_comparison",
    "visualize_color_channels",
    "create_side_by_side_comparison",
    "ErrorMap",
    "get_error_map",
    "plot_error_heatmap",
    "summarize_error_map",
    "apply_daltonization",
    "daltonize",
    "DashboardResult",
    "compute_dashboard",
    "format_summary_table",
    "generate_dashboard_report",
]
