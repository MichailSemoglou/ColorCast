"""Image blending utilities."""

from numbers import Real

import numpy as np

from colorcast.processing.image_loader import normalize_to_float32


def blend_images(original: np.ndarray, styled: np.ndarray, intensity: float) -> np.ndarray:
    """
    Blend original and styled images based on intensity.

    Unsigned integer image inputs are normalized to float32 in [0, 1]
    before blending, matching the documented zero-to-one contract. Float
    image inputs are blended as given and the output keeps the dtype of
    ``original`` after normalization.

    Args:
        original: Original image array (H, W, 3) in range [0, 1]
        styled: Styled image array (H, W, 3) in range [0, 1]
        intensity: Blending intensity (0.0 to 1.0), where 0.0 = original,
                  1.0 = fully styled

    Returns:
        Blended image array (H, W, 3) in range [0, 1]

    Raises:
        ValueError: If ``intensity`` is not a real number or is NaN
        TypeError: If an image has a signed integer dtype
    """
    if not isinstance(intensity, Real):
        raise ValueError(
            f"intensity must be a real number in [0, 1], got {type(intensity).__name__}"
        )
    intensity_value = float(intensity)
    if np.isnan(intensity_value):
        raise ValueError("intensity must not be NaN")

    if np.issubdtype(original.dtype, np.integer):
        original = normalize_to_float32(original)
    if np.issubdtype(styled.dtype, np.integer):
        styled = normalize_to_float32(styled)

    # Wrap in a Python float so NumPy 2.x does not promote the blend of
    # float32 inputs to float64 through a NumPy scalar.
    intensity_value = float(np.clip(intensity_value, 0.0, 1.0))
    blended = original * (1 - intensity_value) + styled * intensity_value
    return np.clip(blended, 0.0, 1.0).astype(original.dtype)
