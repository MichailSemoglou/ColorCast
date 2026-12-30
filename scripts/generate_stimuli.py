#!/usr/bin/env python3
"""Generate and fetch the standardized stimulus set for efficacy evaluation.

The set has three categories:

- ``plates/``: synthetic pseudoisochromatic (Ishihara-style) plates, one per
  deficiency. Figure and ground dot colors are sampled along the confusion
  direction of the target deficiency, derived from the null direction of the
  projection matrix in
  :class:`~colorcast.processing.simulation.ColorBlindSimulator`, so the digit
  is readable by trichromats but collapses for the matched dichromat.
- ``natural/``: a six-image slice of the CQ100 dataset, committed to the
  repository under per-image Creative Commons licenses (see
  ``scripts/stimuli/README.md``) and verified against pinned SHA-256 hashes.
- ``visualizations/``: synthetic scientific visualizations where color
  carries semantics: a diverging red-green heatmap, a categorical bar chart,
  and a spectral-band elevation map.

Everything is deterministic: the synthetic images are generated from the
pinned :data:`SEED`, and the natural images are pinned by content hash. By
default, generation verifies the manifest built from every PNG on disk,
including the natural images that are not regenerated, against the existing
``SHA256SUMS.txt`` and fails non-zero without rewriting the manifest on any
mismatch or missing, unexpected, or malformed entry. Run ``--update`` to
re-pin the manifest intentionally, or ``--check`` to verify the files on
disk against ``SHA256SUMS.txt`` without regenerating them.

Usage::

    python scripts/generate_stimuli.py          # generate and verify manifest
    python scripts/generate_stimuli.py --update # generate and re-pin manifest
    python scripts/generate_stimuli.py --check  # verify only
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import NoReturn

import imageio.v3 as iio
import numpy as np

from colorcast.processing.simulation import ColorBlindSimulator
from colorcast.utils.color_utils import linear_to_srgb, srgb_to_linear

SEED: int = 2026_08_10

STIMULI_DIR: Path = Path(__file__).resolve().parent / "stimuli"
MANIFEST_NAME: str = "SHA256SUMS.txt"

# Per-category PNG counts of the fixed stimulus set. ``check_manifest``
# reports any category that falls short, so a wholesale missing category
# directory cannot pass as OK.
EXPECTED_INVENTORY: dict[str, int] = {"plates": 3, "natural": 6, "visualizations": 3}

PLATE_SIZE: int = 512
PLATE_SPECS: dict[str, str] = {
    "protanopia": "5",
    "deuteranopia": "8",
    "tritanopia": "3",
}
# Primary linear-RGB axis used to canonicalize each deficiency confusion
# direction; 0 is red, 1 is green, 2 is blue.
_CONFUSION_PRIMARY_AXIS: dict[str, int] = {
    "protanopia": 0,
    "deuteranopia": 1,
    "tritanopia": 2,
}
# Offset along the confusion direction in linear RGB. 0.16 keeps both anchor
# colors in gamut with headroom for the per-dot Lab jitter while holding the
# trichromat figure-ground separation above 40 DeltaE00.
PLATE_CONFUSION_OFFSET: float = 0.16

VIZ_HEIGHT: int = 384
VIZ_WIDTH: int = 512

# A 5x7 bitmap font for the plate digits. Rows are strings, "#" marks ink.
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "0": (" ### ", "#   #", "#  ##", "# # #", "##  #", "#   #", " ### "),
    "1": ("  #  ", " ##  ", "# #  ", "  #  ", "  #  ", "  #  ", "#####"),
    "2": (" ### ", "#   #", "    #", "   # ", "  #  ", " #   ", "#####"),
    "3": ("#### ", "    #", "    #", " ### ", "    #", "    #", "#### "),
    "4": ("   # ", "  ## ", " # # ", "#  # ", "#####", "   # ", "   # "),
    "5": ("#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "),
    "6": (" ### ", "#   #", "#    ", "#### ", "#   #", "#   #", " ### "),
    "7": ("#####", "    #", "   # ", "  #  ", " #   ", " #   ", " #   "),
    "8": (" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "),
    "9": (" ### ", "#   #", "#   #", " ####", "    #", "#   #", " ### "),
}


# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------


def _confusion_direction(deficiency: str) -> np.ndarray:
    """Return the linear-RGB direction a dichromat cannot see.

    The projection matrices used by
    :class:`~colorcast.processing.simulation.ColorBlindSimulator` are rank 2:
    their null direction is the axis along which two linear-RGB colors map to
    the same simulated color. For tritanopia both Brettel half-planes share
    one null direction, so the first plane matrix is sufficient. The right
    singular vector has an arbitrary sign, so it is canonicalized until its
    component on the deficiency primary axis (R for protanopia, G for
    deuteranopia, B for tritanopia) is positive.
    """
    matrix = {
        "protanopia": ColorBlindSimulator.PROTAN_RGB,
        "deuteranopia": ColorBlindSimulator.DEUTAN_RGB,
        "tritanopia": ColorBlindSimulator.TRITAN_PLANE1_RGB,
    }[deficiency]
    _, _, vt = np.linalg.svd(matrix.astype(np.float64))
    direction = vt[-1]
    if direction[_CONFUSION_PRIMARY_AXIS[deficiency]] < 0:
        direction = -direction
    return direction


def plate_anchor_colors(deficiency: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the (figure, ground) anchor colors in sRGB for *deficiency*.

    The anchors sit at ``PLATE_CONFUSION_OFFSET`` to either side of a mid
    gray along the deficiency confusion direction, so they are well separated
    for trichromats and collapse under the matched simulation.
    """
    base_linear = srgb_to_linear(np.full((1, 3), 0.5))[0]
    direction = _confusion_direction(deficiency)
    figure = linear_to_srgb(base_linear + PLATE_CONFUSION_OFFSET * direction)
    ground = linear_to_srgb(base_linear - PLATE_CONFUSION_OFFSET * direction)
    return figure, ground


# ---------------------------------------------------------------------------
# Pseudoisochromatic plates
# ---------------------------------------------------------------------------


def _digit_mask(digit: str, size: int) -> np.ndarray:
    """Rasterize one 5x7-font digit into a centered boolean mask."""
    glyph = _FONT_5X7[digit]
    cell = max(1, round(size * 0.62 / len(glyph)))
    height = cell * len(glyph)
    width = cell * len(glyph[0])
    top = (size - height) // 2
    left = (size - width) // 2
    mask = np.zeros((size, size), dtype=bool)
    for row, line in enumerate(glyph):
        for col, mark in enumerate(line):
            if mark == "#":
                r0 = top + row * cell
                c0 = left + col * cell
                mask[r0 : r0 + cell, c0 : c0 + cell] = True
    return mask


def make_plate(
    deficiency: str,
    digit: str | None = None,
    size: int = PLATE_SIZE,
    seed: int | tuple[int, ...] = SEED,
) -> np.ndarray:
    """Render one pseudoisochromatic plate as a float32 sRGB image.

    Dots are placed on a jittered grid inside a circular aperture on a white
    field. Every dot color is sampled along the deficiency confusion
    direction in linear RGB: dots whose centers fall inside the digit glyph
    sit on the figure side of the mid gray, all others on the ground side.
    Because all variation follows the confusion direction, the dichromat
    simulation collapses the whole dot field toward a single color, while a
    trichromat sees the digit through hue. Raises ``ValueError`` when *size*
    is smaller than one grid step (26 pixels), which cannot hold a dot.
    """
    if digit is None:
        digit = PLATE_SPECS[deficiency]
    step = 26
    if size < step:
        raise ValueError(
            f"size {size} is too small to render dots; the minimum is one grid step ({step} pixels)"
        )
    rng = np.random.default_rng(seed)
    base_linear = srgb_to_linear(np.full((1, 3), 0.5))[0]
    direction = _confusion_direction(deficiency)

    image = np.ones((size, size, 3), dtype=np.float64)
    mask = _digit_mask(digit, size)
    center = (size - 1) / 2.0
    aperture = size * 0.47

    for gy in range(step // 2, size, step):
        for gx in range(step // 2, size, step):
            cy = gy + rng.uniform(-3.0, 3.0)
            cx = gx + rng.uniform(-3.0, 3.0)
            radius = rng.uniform(8.0, 12.0)
            if np.hypot(cy - center, cx - center) > aperture - radius:
                continue
            sign = 1.0 if mask[int(cy), int(cx)] else -1.0
            offset = sign * PLATE_CONFUSION_OFFSET + rng.uniform(-0.06, 0.06)
            color = np.clip(linear_to_srgb(base_linear + offset * direction), 0.0, 1.0)
            r0 = max(0, int(cy - radius - 1))
            r1 = min(size, int(cy + radius + 2))
            c0 = max(0, int(cx - radius - 1))
            c1 = min(size, int(cx + radius + 2))
            rows, cols = np.ogrid[r0:r1, c0:c1]
            disc = (rows - cy) ** 2 + (cols - cx) ** 2 <= radius**2
            image[r0:r1, c0:c1][disc] = color

    return image.astype(np.float32)


# ---------------------------------------------------------------------------
# Scientific visualizations
# ---------------------------------------------------------------------------


def _scalar_field(height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    """Build a smooth 2D scalar field normalized to [-1, 1]."""
    rows = np.linspace(0.0, 1.0, height)[:, np.newaxis]
    cols = np.linspace(0.0, 1.0, width)[np.newaxis, :]
    phase1, phase2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
    field = np.sin(4.0 * np.pi * cols + phase1) * np.cos(3.0 * np.pi * rows + phase2)
    bump_y, bump_x = rng.uniform(0.25, 0.75, size=2)
    field = field + 1.2 * np.exp(-((rows - bump_y) ** 2 + (cols - bump_x) ** 2) / 0.03)
    field -= field.min()
    field /= field.max()
    return 2.0 * field - 1.0


def _lerp_colormap(
    values: np.ndarray, anchors: list[tuple[float, tuple[float, float, float]]]
) -> np.ndarray:
    """Map scalar values through piecewise-linear RGB anchor stops."""
    positions = np.array([p for p, _ in anchors])
    colors = np.array([c for _, c in anchors])
    out = np.empty((*values.shape, 3))
    for channel in range(3):
        out[:, :, channel] = np.interp(values, positions, colors[:, channel])
    return out


def make_diverging_heatmap(
    height: int = VIZ_HEIGHT,
    width: int = VIZ_WIDTH,
    seed: int | tuple[int, ...] = (SEED, 1),
) -> np.ndarray:
    """Render a red-green diverging heatmap with a colorbar strip.

    Red-green diverging maps are the canonical CVD failure case: the two
    extremes collapse onto each other for protan and deutan observers.
    """
    rng = np.random.default_rng(seed)
    field = _scalar_field(height, width, rng)
    image = _lerp_colormap(
        field,
        [
            (-1.0, (0.10, 0.55, 0.30)),
            (0.0, (0.93, 0.93, 0.90)),
            (1.0, (0.80, 0.18, 0.14)),
        ],
    )
    return _with_colorbar(image)


def make_categorical_bars(
    height: int = VIZ_HEIGHT,
    width: int = VIZ_WIDTH,
    seed: int | tuple[int, ...] = (SEED, 2),
) -> np.ndarray:
    """Render a grouped bar chart with four categorical colors and a legend.

    The series colors are calibrated confusion pairs: red versus green sits
    on the deuteranopia confusion line and blue versus olive on the
    tritanopia confusion line, so the chart carries a real discrimination
    failure for those observers while staying readable to trichromats.
    """
    rng = np.random.default_rng(seed)
    image = np.ones((height, width, 3), dtype=np.float64)
    top, bottom, left, right = 40, height - 30, 50, width - 30
    plot_h = bottom - top
    plot_w = right - left

    # Horizontal gridlines.
    for frac in (0.25, 0.5, 0.75, 1.0):
        row = bottom - round(frac * plot_h)
        image[row - 1 : row + 1, left:right] = 0.85

    deutan_green, deutan_red = plate_anchor_colors("deuteranopia")
    tritan_blue, tritan_olive = plate_anchor_colors("tritanopia")
    series_colors = [
        tuple(deutan_red),
        tuple(deutan_green),
        tuple(tritan_blue),
        tuple(tritan_olive),
    ]
    groups, series = 4, len(series_colors)
    heights = rng.uniform(0.2, 0.95, size=(groups, series))
    group_w = plot_w // groups
    bar_w = group_w // (series + 1)
    for group in range(groups):
        for idx in range(series):
            c0 = left + group * group_w + idx * bar_w + bar_w // 4
            bar_top = bottom - round(heights[group, idx] * plot_h)
            image[bar_top:bottom, c0 : c0 + bar_w - 6] = series_colors[idx]

    # Axis spines.
    image[bottom : bottom + 2, left:right] = 0.2
    image[top:bottom, left - 2 : left] = 0.2

    # Legend swatches.
    for idx, color in enumerate(series_colors):
        c0 = left + idx * 60
        image[10:26, c0 : c0 + 16] = color
        image[10:26, c0 + 20 : c0 + 52] = 0.55

    return image.astype(np.float32)


def make_spectral_bands(
    height: int = VIZ_HEIGHT,
    width: int = VIZ_WIDTH,
    bands: int = 10,
    seed: int | tuple[int, ...] = (SEED, 3),
) -> np.ndarray:
    """Render a quantized spectral-band elevation map with contour edges.

    The ramp reads as a classic spectral elevation scale, but two stop pairs
    are calibrated confusion pairs: the mid-scale green and the top-of-scale
    red sit on the deuteranopia confusion line, and two lower stops sit on
    the tritanopia confusion line. This mirrors the documented failure of
    spectral ramps, where distant scale values become indistinguishable.
    """
    if bands != 10:
        raise ValueError("The calibrated ramp carries exactly 10 bands.")
    rng = np.random.default_rng(seed)
    field = _scalar_field(height, width, rng)
    band_index = np.clip(((field + 1.0) * 0.5 * bands).astype(int), 0, bands - 1)
    deutan_green, deutan_red = plate_anchor_colors("deuteranopia")
    tritan_blue, tritan_olive = plate_anchor_colors("tritanopia")
    ramp = [
        (0.20, 0.25, 0.65),
        tuple(tritan_blue),
        (0.30, 0.70, 0.75),
        (0.35, 0.80, 0.55),
        tuple(tritan_olive),
        tuple(deutan_green),
        (0.75, 0.75, 0.25),
        (0.85, 0.45, 0.18),
        (0.80, 0.25, 0.15),
        tuple(deutan_red),
    ]
    image = np.array(ramp, dtype=np.float64)[band_index]

    # Darken pixels at a band boundary to suggest contour lines.
    edge = np.zeros((height, width), dtype=bool)
    edge[:, 1:] |= band_index[:, 1:] != band_index[:, :-1]
    edge[1:, :] |= band_index[1:, :] != band_index[:-1, :]
    image[edge] *= 0.6
    return image.astype(np.float32)


def _with_colorbar(image: np.ndarray) -> np.ndarray:
    """Append a horizontal colorbar strip below a heatmap image."""
    height, width, _ = image.shape
    bar_h = max(12, height // 24)
    pad = 6
    canvas = np.ones((height + bar_h + 2 * pad, width, 3), dtype=np.float64)
    canvas[:height] = image
    strip_values = np.linspace(-1.0, 1.0, width)[np.newaxis, :]
    strip = _lerp_colormap(
        np.repeat(strip_values, bar_h, axis=0),
        [
            (-1.0, (0.10, 0.55, 0.30)),
            (0.0, (0.93, 0.93, 0.90)),
            (1.0, (0.80, 0.18, 0.14)),
        ],
    )
    top = height + pad
    canvas[top : top + bar_h] = strip
    canvas[top - 1, :] = 0.2
    canvas[top + bar_h, :] = 0.2
    return canvas.astype(np.float32)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_stimulus_files(stimuli_dir: Path) -> list[Path]:
    files: list[Path] = []
    for category in ("plates", "natural", "visualizations"):
        files.extend(sorted((stimuli_dir / category).glob("*.png")))
    return files


def _manifest_entries(stimuli_dir: Path) -> dict[str, str]:
    """Return SHA-256 hashes for every stimulus PNG keyed by POSIX path."""
    return {
        path.relative_to(stimuli_dir).as_posix(): _sha256(path)
        for path in _iter_stimulus_files(stimuli_dir)
    }


def _render_manifest(entries: dict[str, str]) -> str:
    """Render manifest entries as LF-terminated ``hash  path`` rows."""
    return "".join(f"{digest}  {rel}\n" for rel, digest in entries.items())


def _parse_manifest(manifest: Path) -> tuple[dict[str, str], list[str]]:
    """Parse a manifest into a path-to-hash map and a list of problems."""
    if not manifest.exists():
        return {}, [f"missing manifest: {manifest}"]
    entries: dict[str, str] = {}
    problems: list[str] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            problems.append(f"malformed line: {line.strip()}")
            continue
        expected, rel = parts
        rel = rel.strip()
        if rel in entries:
            problems.append(f"duplicate entry: {rel}")
            continue
        entries[rel] = expected
    return entries, problems


def write_manifest(stimuli_dir: Path = STIMULI_DIR) -> Path:
    """Write ``SHA256SUMS.txt`` covering every stimulus PNG on disk."""
    manifest = stimuli_dir / MANIFEST_NAME
    manifest.write_text(
        _render_manifest(_manifest_entries(stimuli_dir)),
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def check_manifest(stimuli_dir: Path = STIMULI_DIR) -> list[str]:
    """Verify files against ``SHA256SUMS.txt``; return a list of problems.

    Besides per-file hash checks, a category that falls short of
    :data:`EXPECTED_INVENTORY` is reported, and a manifest line that does not
    parse into a hash and a path is recorded as a malformed-line problem.
    """
    manifest = stimuli_dir / MANIFEST_NAME
    if not manifest.exists():
        return [f"missing manifest: {manifest}"]
    entries, problems = _parse_manifest(manifest)
    for rel, expected in entries.items():
        path = stimuli_dir / rel
        if not path.exists():
            problems.append(f"missing file: {rel}")
        elif _sha256(path) != expected:
            problems.append(f"hash mismatch: {rel}")
    for path in _iter_stimulus_files(stimuli_dir):
        rel = path.relative_to(stimuli_dir).as_posix()
        if rel not in entries:
            problems.append(f"not in manifest: {rel}")
    for category, expected_count in EXPECTED_INVENTORY.items():
        found = len(list((stimuli_dir / category).glob("*.png")))
        if found < expected_count:
            problems.append(f"short category: {category} has {found} of {expected_count} files")
    return problems


def _manifest_mismatches(existing: dict[str, str], proposed: dict[str, str]) -> list[str]:
    """Compare existing manifest entries with the proposed entries."""
    problems: list[str] = []
    for rel, digest in proposed.items():
        if rel not in existing:
            problems.append(f"missing manifest entry: {rel}")
        elif existing[rel] != digest:
            problems.append(f"hash mismatch: {rel}")
    for rel in existing:
        if rel not in proposed:
            problems.append(f"unexpected manifest entry: {rel}")
    return problems


def _fail_manifest(manifest: Path, problems: list[str]) -> NoReturn:
    """Print manifest verification problems and exit without rewriting."""
    print(
        f"ERROR: {manifest} verification failed; the manifest was not rewritten",
        file=sys.stderr,
    )
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    print("Re-run with --update to re-pin the manifest intentionally.", file=sys.stderr)
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.round(image * 255.0).astype(np.uint8))


def generate_all(stimuli_dir: Path = STIMULI_DIR, update: bool = False) -> list[Path]:
    """Generate the synthetic stimuli and verify or rewrite the manifest.

    With *update* false (the default), the existing manifest is parsed
    before generation and the manifest built from every PNG on disk after
    generation, including the natural images that are not regenerated, must
    match it entry for entry. Any mismatch, missing entry, unexpected entry,
    or malformed line prints an error and raises ``SystemExit`` without
    rewriting ``SHA256SUMS.txt``. With *update* true, the manifest is
    rewritten from the files on disk.

    Args:
        stimuli_dir: Directory holding the stimulus categories and manifest.
        update: Rewrite ``SHA256SUMS.txt`` from the files on disk instead of
            verifying it against the regenerated output.

    Returns:
        Paths of the synthetic PNG files that were written.

    Raises:
        SystemExit: If manifest verification fails.
    """
    manifest = stimuli_dir / MANIFEST_NAME
    existing: dict[str, str] = {}
    if not update:
        existing, problems = _parse_manifest(manifest)
        if problems:
            _fail_manifest(manifest, problems)

    written: list[Path] = []
    for index, (deficiency, digit) in enumerate(sorted(PLATE_SPECS.items())):
        plate = make_plate(deficiency, digit=digit, seed=(SEED, index))
        dest = stimuli_dir / "plates" / f"ishihara_{deficiency}.png"
        _save_png(dest, plate)
        written.append(dest)

    visualizations = {
        "diverging_heatmap.png": make_diverging_heatmap(),
        "categorical_bars.png": make_categorical_bars(),
        "spectral_bands.png": make_spectral_bands(),
    }
    for name, image in sorted(visualizations.items()):
        dest = stimuli_dir / "visualizations" / name
        _save_png(dest, image)
        written.append(dest)

    proposed = _manifest_entries(stimuli_dir)
    if update:
        manifest.write_text(_render_manifest(proposed), encoding="utf-8", newline="\n")
    else:
        problems = _manifest_mismatches(existing, proposed)
        if problems:
            _fail_manifest(manifest, problems)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--check",
        action="store_true",
        help="verify existing files against SHA256SUMS.txt without regenerating",
    )
    group.add_argument(
        "--update",
        action="store_true",
        help="regenerate the synthetic stimuli and rewrite SHA256SUMS.txt",
    )
    args = parser.parse_args(argv)

    stimuli_dir = STIMULI_DIR
    if args.check:
        problems = check_manifest(stimuli_dir)
        if problems:
            for problem in problems:
                print(f"FAIL {problem}")
            raise SystemExit(1)
        print(f"OK: {len(_iter_stimulus_files(stimuli_dir))} stimulus files verified")
        return

    written = generate_all(stimuli_dir, update=args.update)
    for path in written:
        print(f"wrote {path.relative_to(stimuli_dir)}")
    print(f"manifest: {stimuli_dir / MANIFEST_NAME}")


if __name__ == "__main__":
    main()
