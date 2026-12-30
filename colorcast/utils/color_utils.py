"""Shared color-space utilities.

This module provides low-level functions for color-space conversions that
are used across multiple analysis and processing modules.
"""

from __future__ import annotations

import numpy as np

__all__ = ["srgb_to_linear", "linear_to_srgb"]


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB gamma-encoded values to linear light.

    Implements the IEC 61966-2-1 sRGB transfer function (inverse).

    Args:
        rgb: Array of sRGB values in [0, 1] range.

    Returns:
        Array of linear light values in [0, 1] range, same shape as input.

    Note:
        This function is used by both CVD simulation (simulation.py) and
        appearance-space conversion (appearance.py) to ensure consistent
        color handling across the codebase.
    """
    # sRGB uses a piecewise transfer function:
    # - Linear segment for very dark values (<= 0.04045)
    # - Power curve for brighter values. Negative inputs can produce NaN in
    #   this unused branch, so invalid warnings are suppressed.
    with np.errstate(invalid="ignore"):
        linear = np.where(
            rgb <= 0.04045,
            rgb / 12.92,
            ((rgb + 0.055) / 1.055) ** 2.4,
        )
    return linear


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear light values to gamma-encoded sRGB.

    Implements the IEC 61966-2-1 sRGB transfer function. Values below zero
    are clipped before the power operation to avoid NaN warnings from
    out-of-gamut linear values; the caller is responsible for clipping the
    final result to [0, 1].

    Args:
        linear: Array of linear light values.

    Returns:
        Array of sRGB values, same shape as input.
    """
    linear = np.asarray(linear, dtype=np.float64)
    return np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * np.power(np.maximum(linear, 0.0), 1.0 / 2.4) - 0.055,
    )
