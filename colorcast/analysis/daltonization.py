"""Daltonization - re-encode lost chromatic information for dichromatic observers.

This module provides Daltonization: it takes the chroma error map produced by
:mod:`~colorcast.analysis.error_map` and adds a spatially weighted chromaticity
shift in CIE Lab* space so that lost chromatic information moves into
perceptual channels that remain functional for the chosen deficiency type.

Public API
----------
- :func:`apply_daltonization` - correct an image using a pre-computed
  :class:`~colorcast.analysis.error_map.ErrorMap`.
- :func:`daltonize` - convenience wrapper that runs simulation, error analysis,
  and correction in one call.

Lab-space correction
--------------------
The correction operates in the CIE Lab* (a*, b*) chromaticity plane rather
than gamma-encoded sRGB.  For each deficiency type, the lost chromatic
information, measured by the signed (a*, b*) difference in the error map, is
converted into an additive shift along the surviving chromatic axis:

- ``deuteranopia`` / ``protanopia`` - red-green (a*) error is added to the
  blue-yellow (b*) channel.
- ``tritanopia`` - blue-yellow (b*) error is added to the red-green (a*)
  channel.

The correction is an additive shift in the (a*, b*) plane rather than a
generic matrix transform.  The coefficients in
:data:`_LAB_SHIFT_COEFFICIENTS` are empirical defaults tuned for this
pipeline; the 0.35 and 0.40 values are not taken from the cited papers.
Correction is spatially weighted by the chromaticity error map so
low-error pixels remain largely unchanged, and ``base_lab[:, :, 0]`` is
preserved to prevent brightness drift.

References
----------
- Brettel, H., Viénot, F., & Mollon, J. D. (1997). Computerized simulation
  of color appearance for dichromats. Journal of the Optical Society of
  America A, 14(10), 2647-2655. DOI: 10.1364/josaa.14.002647.
- Commission Internationale de l'Éclairage. (2004). Colorimetry (3rd ed.)
  (CIE Publication No. 15:2004). CIE.
- Huang, J.-B., Chen, C.-S., Jen, T.-C., & Wang, S.-J. (2009). Image
  recolorization for the colorblind. In Proceedings of the IEEE
  International Conference on Acoustics, Speech and Signal Processing
  (ICASSP), pp. 1161-1164. DOI: 10.1109/ICASSP.2009.4959795.
- Rasche, K., Geist, R., & Westall, J. (2005). Re-coloring images for
  gamuts of lower dimension. Computer Graphics Forum, 24(3), 423-432.
  DOI: 10.1111/j.1467-8659.2005.00867.x.
- Viénot, F., Brettel, H., & Mollon, J. D. (1999). Digital video colourmaps
  for checking the legibility of displays by dichromats. Color Research &
  Application, 24(4), 243-252.
  DOI: 10.1002/(SICI)1520-6378(199908)24:4<243::AID-COL5>3.0.CO;2-3.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
from skimage import color as skcolor

from colorcast.analysis.error_map import ErrorMap, get_error_map
from colorcast.processing.image_loader import normalize_to_float32

if TYPE_CHECKING:
    from colorcast.processing.simulation import DeficiencyType

# ---------------------------------------------------------------------------
# Lab-space additive shift coefficients
# ---------------------------------------------------------------------------
#
# Each deficiency maps a 2D (a*, b*) error vector to a 2D additive correction
# vector that redirects lost chromaticity into the surviving axis.
#
#   correction_a = coeff[0] * error_a + coeff[1] * error_b
#   correction_b = coeff[2] * error_a + coeff[3] * error_b
#
# For red-green deficiencies the a* error is the dominant loss and is added
# to b*.  For blue-yellow deficiency the b* error is added to a*.
#
# These 0.35 and 0.40 coefficients are empirical implementation defaults
# tuned for this pipeline.  They are not taken from the cited papers.

_LAB_SHIFT_COEFFICIENTS: dict[str, tuple[float, float, float, float]] = {
    # Deuteranopia (M-cone missing): add a* error to b*
    "deuteranopia": (0.0, 0.0, 0.35, 0.0),
    # Protanopia (L-cone missing): add a* error to b* with a slightly larger
    # coefficient than deuteranopia.
    "protanopia": (0.0, 0.0, 0.40, 0.0),
    # Tritanopia (S-cone missing): add b* error to a*
    "tritanopia": (0.0, 0.35, 0.0, 0.0),
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _normalize_intensity(intensity: float) -> float:
    """Validate *intensity* and clip it to the closed range [0.0, 1.0].

    Raises
    ------
    ValueError
        If *intensity* is NaN.
    """
    value = float(intensity)
    if np.isnan(value):
        raise ValueError("intensity must not be NaN.")
    return float(np.clip(value, 0.0, 1.0))


def _validate_deficiency_type(deficiency_type: str) -> DeficiencyType:
    """Validate *deficiency_type* and narrow it to the supported literal type.

    Raises
    ------
    ValueError
        If *deficiency_type* is not a supported deficiency.
    """
    if deficiency_type not in _LAB_SHIFT_COEFFICIENTS:
        raise ValueError(
            f"Unknown deficiency type {deficiency_type!r}. "
            f"Supported: {sorted(_LAB_SHIFT_COEFFICIENTS)}"
        )
    return cast("DeficiencyType", deficiency_type)


def _compute_chromaticity_weight(
    error_map: ErrorMap,
) -> np.ndarray:
    """Derive a per-pixel spatial weight from the chroma error map.

    Weight is ``clamp(ce / p95, 0, 1)`` where ``p95`` is the 95th percentile
    of the full ``chroma_error`` map, so only pixels with high chromatic
    error receive the full correction.  The percentile is computed on the
    full map rather than on a fixed-stride subsample, which would alias with
    the image width.

    Returns (H, W, 1) float32 array.
    """
    ce = error_map.chroma_error
    if ce.size == 0:
        raise ValueError("error_map.chroma_error is empty; expected a non-empty (H, W) array.")
    p95 = float(np.percentile(ce, 95))
    if p95 < 1e-6:
        return np.zeros((*ce.shape, 1), dtype=np.float32)
    weight = np.clip(ce / p95, 0.0, 1.0).astype(np.float32, copy=False)
    return weight[:, :, np.newaxis]


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------


def apply_daltonization(
    original_img: np.ndarray,
    error_map: ErrorMap,
    deficiency_type: str,
    intensity: float = 1.0,
    *,
    simulated_img: np.ndarray | None = None,
) -> np.ndarray:
    """Apply the Daltonization correction to *original_img*.

    The correction operates in the CIE Lab* (a*, b*) chromaticity plane:
    the lost chromatic information measured by the error map is converted
    into an additive shift along the surviving chromatic axis for the given
    deficiency type, and applied to the *simulated* image so that the
    color-blind observer perceives the re-encoded information.

    When ``simulated_img`` is None the correction is applied to the
    original image instead (backward-compatible behavior).

    At ``intensity=0`` this function returns the unmodified base image:
    the normalized ``simulated_img`` when provided, or the normalized
    ``original_img`` otherwise.  Intermediate intensities move from this
    simulated baseline toward the fully corrected image.

    Correction is spatially weighted by the chromaticity error map:
    pixels where the simulation barely changed anything are left nearly
    untouched; pixels where large chromatic information was lost receive
    the strongest shift.  L* is preserved throughout.

    Parameters
    ----------
    original_img :
        Source image, shape (H, W, 3), any numeric dtype.
    error_map :
        Result of :func:`~colorcast.analysis.error_map.get_error_map`.
    deficiency_type :
        One of ``"deuteranopia"``, ``"protanopia"``, or ``"tritanopia"``.
    intensity :
        Global correction strength in [0.0, 1.0].  Values outside the
        range are clipped.
    simulated_img :
        The dichromatic simulation of ``original_img``.  When provided,
        the correction is applied to this image so the color-blind
        observer sees the re-encoded information.

    Returns
    -------
    np.ndarray
        Daltonized image, float32, shape (H, W, 3), values in [0, 1].

    Raises
    ------
    ValueError
        If ``intensity`` is NaN, if ``deficiency_type`` is not supported,
        or if ``error_map`` does not match the spatial shape of the image.
    """
    validated_type = _validate_deficiency_type(deficiency_type)

    intensity = _normalize_intensity(intensity)
    base = normalize_to_float32(simulated_img if simulated_img is not None else original_img)

    h, w = base.shape[:2]
    if error_map.chroma_error.shape != (h, w):
        raise ValueError(
            f"error_map chroma_error shape {error_map.chroma_error.shape} does not "
            f"match the image spatial shape ({h}, {w})."
        )
    if error_map.signed_chroma_ab.shape != (h, w, 2):
        raise ValueError(
            f"error_map signed_chroma_ab shape {error_map.signed_chroma_ab.shape} does not "
            f"match the image spatial shape ({h}, {w}, 2)."
        )

    if intensity < 1e-6:
        return base.copy()

    base_lab = skcolor.rgb2lab(base)

    weight = _compute_chromaticity_weight(error_map)
    if float(np.max(weight)) < 1e-6:
        return base.copy()

    # Signed (a*, b*) error: the chromatic information lost in simulation
    ab_error = error_map.signed_chroma_ab  # (H, W, 2)

    # Additive Lab-space chromaticity shift coefficients
    caa, cab, cba, cbb = _LAB_SHIFT_COEFFICIENTS[validated_type]
    correction_a = caa * ab_error[:, :, 0] + cab * ab_error[:, :, 1]
    correction_b = cba * ab_error[:, :, 0] + cbb * ab_error[:, :, 1]

    # Apply spatial weight and intensity
    w = weight[:, :, 0] * intensity
    base_lab[:, :, 1] = base_lab[:, :, 1] + correction_a * w
    base_lab[:, :, 2] = base_lab[:, :, 2] + correction_b * w

    corrected_rgb = skcolor.lab2rgb(base_lab)
    return np.clip(corrected_rgb, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Convenience end-to-end pipeline
# ---------------------------------------------------------------------------


def daltonize(
    original_img: np.ndarray,
    deficiency_type: str,
    intensity: float = 1.0,
) -> np.ndarray:
    """Full Daltonization pipeline: simulate -> measure -> correct.

    A convenience wrapper that chains all three phases into a single call:

     1. **Color vision simulation**: Generate what the image looks like through
        the dichromat's visual system using the Viénot/Brettel linear-RGB
        projection implemented by
        :class:`~colorcast.processing.simulation.ColorBlindSimulator`.
     2. **Error map**: Measure the per-pixel chromatic difference between
        original and simulated in CIE Lab* space, plus diagnostic RGB
        differences.
     3. **Daltonization**: Add a spatially weighted, intensity-scaled Lab
        chromaticity shift derived from the signed (a*, b*) error, with
        luminance preservation.

    Parameters
    ----------
    original_img :
        Source image, shape (H, W, 3), any numeric dtype.
    deficiency_type :
        One of ``"deuteranopia"``, ``"protanopia"``, or ``"tritanopia"``.
    intensity :
        Correction strength in [0.0, 1.0].  At 0.0 the function returns the
        dichromatic simulation with no correction; at 1.0 it returns the
        fully corrected image.  Values outside the range are clipped.

    Returns
    -------
    np.ndarray
        Daltonized image, float32, shape (H, W, 3), values in [0, 1].  At
        ``intensity=0`` this is the dichromatic simulation itself.

    Raises
    ------
    ValueError
        If ``intensity`` is NaN or if ``deficiency_type`` is not supported.

    Example
    -------
    >>> from colorcast.analysis.daltonization import daltonize
    >>> corrected = daltonize(original, "deuteranopia", intensity=0.9)
    """
    from colorcast.processing.simulation import ColorBlindSimulator

    intensity = _normalize_intensity(intensity)
    validated_type = _validate_deficiency_type(deficiency_type)

    simulated = ColorBlindSimulator().transform_color_space(original_img, validated_type)
    if intensity < 1e-6:
        return simulated.copy()

    em = get_error_map(original_img, simulated)
    return apply_daltonization(
        original_img, em, validated_type, intensity=intensity, simulated_img=simulated
    )
