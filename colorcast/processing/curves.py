"""Tone curve utilities for color transfer."""

from typing import Literal

import numpy as np


def apply_curve(
    values: np.ndarray,
    curve_type: Literal["linear", "s-curve", "contrast"] = "linear",
) -> np.ndarray:
    """
    Apply a tone curve to input values.

    Args:
        values: Input values (typically in range [0, 1]). The ``contrast``
            curve clips values to [0, 1] before applying the adjustment.
        curve_type: Type of curve to apply ('linear', 's-curve', 'contrast')

    Returns:
        Values with the curve applied.

    Raises:
        ValueError: If ``curve_type`` is not recognized.
    """
    if curve_type == "linear":
        return values
    elif curve_type == "s-curve":
        # S-curve for smooth midtone enhancement
        return 0.5 + 0.5 * np.sin(np.pi * (values - 0.5))
    elif curve_type == "contrast":
        # Linear contrast stretch around mid-gray: shadows darken,
        # highlights brighten, and 0.5 stays fixed. Clipping the input
        # first keeps negative values from producing NaNs and pins the
        # output to [0, 1].
        clipped = np.clip(values, 0.0, 1.0)
        return np.clip((clipped - 0.5) * 1.5 + 0.5, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown curve type: {curve_type}")
