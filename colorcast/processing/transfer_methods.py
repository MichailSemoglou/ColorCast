"""Color transfer methods and algorithms."""

from typing import Literal

import numpy as np
from skimage import color, exposure, transform

from colorcast.processing.image_loader import normalize_to_float32

# --- Shared numerical constants -------------------------------------------
EPSILON = 1e-8
# Relative tolerance below which a source channel is treated as constant.
ZERO_STD_TOLERANCE = 1e-6
LAB_L_BOUNDS = (0.0, 100.0)
LAB_AB_BOUNDS = (-128.0, 127.0)

# Private aliases kept for backwards compatibility.
_EPSILON = EPSILON
_ZERO_STD_TOLERANCE = ZERO_STD_TOLERANCE
_LAB_L_BOUNDS = LAB_L_BOUNDS
_LAB_AB_BOUNDS = LAB_AB_BOUNDS


def meanstd_transfer(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Per-channel mean and standard deviation transfer.

    Channel statistics are accumulated in float64 so that constant and
    low-variance channels are not corrupted by float32 rounding noise. A
    source channel whose standard deviation is effectively zero maps to the
    reference channel mean directly instead of amplifying numerical noise
    through the scale factor.

    The caller is responsible for validating and resizing inputs before
    calling this function. Both arrays must be three-channel float arrays
    with identical spatial dimensions and dtype: float32 for RGB inputs,
    float64 for the Lab arrays passed by ``color_transfer_lab``.

    Args:
        source: Pre-validated three-channel source array (H, W, 3).
        reference: Pre-validated three-channel reference array (H, W, 3)
            with the same spatial dimensions as ``source``.

    Returns:
        Transferred image array with the same shape and dtype as
        ``source``.
    """
    result = np.empty(source.shape, dtype=np.float64)
    for i in range(3):
        source_channel = np.asarray(source[:, :, i], dtype=np.float64)
        reference_channel = np.asarray(reference[:, :, i], dtype=np.float64)
        source_mean = float(np.mean(source_channel))
        source_std = float(np.std(source_channel))
        ref_mean = float(np.mean(reference_channel))
        ref_std = float(np.std(reference_channel))
        if source_std <= ZERO_STD_TOLERANCE * max(1.0, abs(source_mean)):
            result[:, :, i] = ref_mean
        else:
            scale = ref_std / (source_std + EPSILON)
            result[:, :, i] = (source_channel - source_mean) * scale + ref_mean
    return result.astype(source.dtype, copy=False)


# Private alias kept for backwards compatibility.
_meanstd_transfer = meanstd_transfer


def validate_and_resize_images(
    source: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate shape, normalize dtype and value range, and ensure both images
    are compatible for processing.

    Inputs may be any numeric dtype; they are normalized to float32 in [0, 1]
    via :func:`normalize_to_float32`, which also validates the ``(H, W, 3)``
    shape.

    Args:
        source: Source image array (H, W, 3), any numeric dtype
        reference: Reference image array (H, W, 3), any numeric dtype

    Returns:
        Tuple of (validated_source, validated_reference) as float32 in [0, 1]

    Raises:
        ValueError: If either image does not have shape (H, W, 3), or has a
            zero-size dimension
        TypeError: If either image has a signed integer dtype
    """
    source = normalize_to_float32(source)
    reference = normalize_to_float32(reference)

    if source.size == 0 or reference.size == 0:
        raise ValueError(
            f"Images must have non-zero area, got shapes {source.shape} and {reference.shape}."
        )

    if source.shape != reference.shape:
        reference = transform.resize(
            reference, source.shape, anti_aliasing=True, preserve_range=True
        )

    return source, reference


def match_histograms_multichannel(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Match histograms between images per channel.

    Based on histogram matching algorithm described in:
    Gonzalez, R. C., & Woods, R. E. (2017).
    Digital Image Processing (4th ed.). Pearson.
    pp. 156-163

    The algorithm maps cumulative distribution function (CDF)
    of source image to CDF of reference image,
    preserving statistical properties of reference.

    Args:
        source: Source image array (H, W, 3)
        reference: Reference image array (H, W, 3)

    Returns:
        Matched image array (H, W, 3)
    """
    source, reference = validate_and_resize_images(source, reference)

    matched = np.empty_like(source)
    for i in range(3):
        matched[:, :, i] = exposure.match_histograms(source[:, :, i], reference[:, :, i])

    return matched.astype(source.dtype)


def color_transfer_meanstd(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Transfer color using mean and standard deviation matching per channel.

    This is a simplified per-channel RGB normalization.  For the canonical
    Lab-space statistical transfer, see `color_transfer_lab` (Reinhard et al.,
    2001).

    This method matches first and second moments (mean and
    standard deviation) of each color channel independently,
    providing natural-looking color transfers.

    Mathematical formulation:
    result = ((source - μ_source) × (σ_ref / σ_source)) + μ_ref

    where μ is mean and σ is standard deviation per channel.

    Args:
        source: Source image array (H, W, 3)
        reference: Reference image array (H, W, 3)

    Returns:
        Color-transferred image array (H, W, 3) in range [0, 1]
    """
    source, reference = validate_and_resize_images(source, reference)

    result = meanstd_transfer(source, reference)

    return np.clip(result, 0, 1).astype(source.dtype)


def lut_transfer_with_curve(
    source: np.ndarray,
    reference: np.ndarray,
    curve_type: Literal["linear", "s-curve", "contrast"] = "linear",
) -> np.ndarray:
    """
    LUT-based transfer with tone curve adjustment.

    Combines histogram matching with tone curve adjustments for
    enhanced contrast and visual appeal.

    Args:
        source: Source image array (H, W, 3)
        reference: Reference image array (H, W, 3)
        curve_type: Type of tone curve to apply ('linear', 's-curve', 'contrast')

    Returns:
        Transferred image array (H, W, 3) in range [0, 1]
    """
    from colorcast.processing.curves import apply_curve

    source, reference = validate_and_resize_images(source, reference)

    matched = np.empty_like(source)
    for i in range(3):
        matched[:, :, i] = exposure.match_histograms(source[:, :, i], reference[:, :, i])
        matched[:, :, i] = apply_curve(matched[:, :, i], curve_type)

    return np.clip(matched, 0, 1).astype(source.dtype)


def color_transfer_lab(
    source: np.ndarray,
    reference: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """
    Transfer color using Lab color space with statistical matching (Reinhard method).

    Based on seminal paper:
    Reinhard, E., Ashikhmin, M., Gooch, B., & Shirley, P. (2001).
    Color transfer between images.
    IEEE Computer Graphics and Applications, 21(5), 34-41.
    DOI: 10.1109/38.946629.

    This method operates in L*a*b* color space, which is
    perceptually uniform and separates luminance (L) from chromaticity (a, b).
    The algorithm:

    1. Convert RGB images to Lab color space
    2. Compute mean and standard deviation for each channel
    3. Apply statistical transfer directly in Lab space
    4. Convert back to RGB

    Mathematical formulation (in Lab space):
    result_lab = ((source_lab - μ_source) × (σ_ref / σ_source)) + μ_ref

    where μ is the mean and σ is the standard deviation per channel.

    Advantages:
    - Perceptually uniform results
    - Better color preservation than RGB methods
    - More natural-looking transfers
    - Industry-standard in color grading

    Args:
        source: Source image array (H, W, 3) in range [0, 1]
        reference: Reference image array (H, W, 3) in range [0, 1]
        alpha: Strength of transfer (0.0 to 1.0), where 1.0 is full transfer.
               Values outside this range are clamped.

    Returns:
        Color-transferred image array (H, W, 3) in range [0, 1]

    Raises:
        ValueError: If images have incorrect dimensions or ``alpha`` is NaN
    """
    source, reference = validate_and_resize_images(source, reference)

    if np.isnan(alpha):
        raise ValueError("alpha must not be NaN")

    # Clamp alpha to valid range [0, 1]
    alpha = np.clip(alpha, 0.0, 1.0)

    # Convert RGB to Lab color space
    # Lab uses float64 internally, values: L in [0, 100], a, b in [-128, 127]
    source_lab = color.rgb2lab(source)
    reference_lab = color.rgb2lab(reference)

    result_lab = meanstd_transfer(source_lab, reference_lab)

    # Clip to valid Lab ranges
    result_lab[:, :, 0] = np.clip(result_lab[:, :, 0], *LAB_L_BOUNDS)
    result_lab[:, :, 1] = np.clip(result_lab[:, :, 1], *LAB_AB_BOUNDS)
    result_lab[:, :, 2] = np.clip(result_lab[:, :, 2], *LAB_AB_BOUNDS)

    # Apply alpha blending for partial transfer
    if alpha < 1.0:
        result_lab = source_lab * (1 - alpha) + result_lab * alpha

    # Convert Lab back to RGB
    result_rgb = color.lab2rgb(result_lab)

    # Ensure result is in valid range [0, 1]
    result_rgb = np.clip(result_rgb, 0, 1)

    # Preserve original dtype
    result_rgb = result_rgb.astype(source.dtype)

    return result_rgb


def selective_color_transfer(
    source: np.ndarray,
    reference: np.ndarray,
    mode: Literal["full", "shadows", "midtones", "highlights"] = "full",
    shadow_threshold: float = 0.3,
    highlight_threshold: float = 0.7,
) -> np.ndarray:
    """
    Transfer colors selectively based on luminance regions.

    This function transfers color statistics only in specific tonal ranges,
    allowing for precise control over which parts of image are affected.

    The luminance calculation uses ITU-R BT.601 standard coefficients:
    - Red: 0.299
    - Green: 0.587
    - Blue: 0.114

    These weights approximate human perception of brightness, where green
    contributes most to perceived luminance.

    Args:
        source: Source image array (H, W, 3) in range [0, 1]
        reference: Reference image array (H, W, 3) in range [0, 1]
        mode: Transfer mode ('full', 'shadows', 'midtones', 'highlights')
        shadow_threshold: Luminance threshold for shadows and midtones (0-1);
            ignored for highlights and full
        highlight_threshold: Luminance threshold for highlights and midtones
            (0-1); ignored for shadows and full

    Returns:
        Color-transferred image array (H, W, 3) in range [0, 1]

    Raises:
        ValueError: If mode is invalid, images have incorrect dimensions,
            a threshold used by the selected mode is outside ``[0, 1]``, or
            ``midtones`` receives ``shadow_threshold >= highlight_threshold``.
    """
    if mode not in ("full", "shadows", "midtones", "highlights"):
        raise ValueError(
            f"Invalid mode: {mode}. Valid modes are 'full', 'shadows', "
            "'midtones', and 'highlights'."
        )

    if mode in ("shadows", "midtones") and not 0.0 <= shadow_threshold <= 1.0:
        raise ValueError(
            f"shadow_threshold must be in [0, 1], got shadow_threshold={shadow_threshold}."
        )

    if mode in ("highlights", "midtones") and not 0.0 <= highlight_threshold <= 1.0:
        raise ValueError(
            f"highlight_threshold must be in [0, 1], got highlight_threshold={highlight_threshold}."
        )

    if mode == "midtones" and not shadow_threshold < highlight_threshold:
        raise ValueError(
            "Thresholds must satisfy shadow_threshold < highlight_threshold for midtones, "
            f"got shadow_threshold={shadow_threshold}, "
            f"highlight_threshold={highlight_threshold}."
        )

    source, reference = validate_and_resize_images(source, reference)

    # Calculate luminance using ITU-R BT.601 coefficients
    source_lum = 0.299 * source[:, :, 0] + 0.587 * source[:, :, 1] + 0.114 * source[:, :, 2]

    # Build continuous masks via smoothstep over a narrow band around each
    # threshold to avoid hard edges at the boundary.
    _band = 0.05

    def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
        t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    if mode == "full":
        mask = np.ones_like(source_lum)
    elif mode == "shadows":
        mask = 1.0 - _smoothstep(shadow_threshold - _band, shadow_threshold + _band, source_lum)
    elif mode == "midtones":
        lo_mask = _smoothstep(shadow_threshold - _band, shadow_threshold + _band, source_lum)
        hi_mask = 1.0 - _smoothstep(
            highlight_threshold - _band, highlight_threshold + _band, source_lum
        )
        mask = lo_mask * hi_mask
    elif mode == "highlights":
        mask = _smoothstep(highlight_threshold - _band, highlight_threshold + _band, source_lum)
    else:
        raise ValueError(f"Invalid mode: {mode}")

    # Expand mask to 3 channels for RGB processing
    mask = np.stack([mask, mask, mask], axis=2)

    # Apply histogram matching to all channels
    matched = np.empty_like(source)
    for i in range(3):
        matched[:, :, i] = exposure.match_histograms(source[:, :, i], reference[:, :, i])

    # Blend original and matched images using mask
    # Original image shows where mask=0, matched where mask=1
    result = source * (1 - mask) + matched * mask

    return np.clip(result, 0, 1).astype(source.dtype)
