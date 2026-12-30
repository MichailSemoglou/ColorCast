#!/usr/bin/env python3
"""Measure daltonization efficacy on the standardized stimulus set.

For each deficiency type and each stimulus image the script:

1. Simulates the deficiency on the original image.
2. Measures the baseline chroma error ``E(original, simulated)``.
3. Daltonizes the original and re-simulates the corrected output.
4. Measures the post-correction fidelity error
   ``E(original, simulated(corrected))``: how far the dichromat's corrected
   perception sits from the original, the standard reference in the
   daltonization literature. Corrections that re-encode lost chroma into a
   surviving axis trade a little of this fidelity for discrimination, which
   is what the next two measurements capture.
5. Classifies every pixel as improved, worsened, or unchanged: the per-pixel
   CIEDE2000 chroma error must change by more than one just-noticeable
   difference (:data:`JND_THRESHOLD`) to count as improved or worsened.
6. Counts confusion pairs: sampled pixel pairs that a trichromat separates
   (DeltaE00 >= JND in the original) but a dichromat collapses (DeltaE00 < JND
   in the simulation), before and after correction. The after count can exceed
   the before count when the correction newly collapses previously separated
   pairs.

The ratio ``after_mean / before_mean`` is still reported: values below 1.0
indicate improvement. Confusion-pair recovery is the fraction of originally
collapsed pairs that the correction separates again, computed from the mask
intersection ``before_mask & ~after_mask`` so newly collapsed pairs never
mask recovery or produce a negative rate.

The stimulus set is fixed and licensed (see ``scripts/stimuli/README.md``),
the random seed is pinned in :data:`SEED`, and pair sampling derives one
sub-seed per stimulus from its sorted position, so every number in the output
is reproducible. :func:`evaluate_method` accepts any correction callable with
the signature ``correct_fn(image, deficiency) -> image``, so third-party
daltonization methods can be scored on the same set as a reference benchmark.

Usage::

    python scripts/generate_stimuli.py   # once, to create the set
    python scripts/daltonization_efficacy.py
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import imageio.v3 as iio
import numpy as np
from skimage import color as skcolor

from colorcast.analysis.daltonization import daltonize
from colorcast.analysis.error_map import ErrorMap, get_error_map
from colorcast.processing.image_loader import normalize_to_float32
from colorcast.processing.simulation import ColorBlindSimulator, DeficiencyType

SEED: int = 2026_07_31
JND_THRESHOLD: float = 1.0
PAIRS_PER_IMAGE: int = 50_000
DEFICIENCIES: tuple[DeficiencyType, ...] = ("protanopia", "deuteranopia", "tritanopia")
STIMULI_DIR: Path = Path(__file__).resolve().parent / "stimuli"
_CATEGORIES: tuple[str, ...] = ("plates", "natural", "visualizations")


class Stimulus(NamedTuple):
    """One stimulus image: ``name`` (filename), ``category``, float32 pixels."""

    name: str
    category: str
    image: np.ndarray


class ImageResult(NamedTuple):
    """Efficacy measurements for one (stimulus, deficiency) pair.

    ``before_mean`` is the mean chroma error ``E(original, simulated)`` and
    ``after_mean`` the mean fidelity error ``E(original, simulated
    (corrected))``. ``improved``, ``worsened``, and ``unchanged`` are pixel
    counts classified against the JND threshold; they sum to ``pixels``.
    ``confusion_before`` and ``confusion_after`` count sampled pixel pairs
    that trichromats separate in the original but the dichromat simulation
    collapses, measured on the simulated original and the simulated
    corrected image. ``confusion_after`` can exceed ``confusion_before``
    when the correction newly collapses previously separated pairs, so the
    recovery rate is computed from ``confusion_recovered_count``: the pairs
    collapsed before that the correction separates again.
    """

    stimulus: str
    category: str
    deficiency: str
    pixels: int
    before_mean: float
    after_mean: float
    improved: int
    worsened: int
    unchanged: int
    confusion_before: int
    confusion_after: int
    confusion_recovered_count: int

    @property
    def ratio(self) -> float:
        """After-to-before mean chroma error; below 1.0 indicates improvement."""
        return self.after_mean / self.before_mean if self.before_mean > 1e-9 else float("inf")

    @property
    def confusion_recovered(self) -> float:
        """Fraction of collapsed pairs the correction separates again."""
        if self.confusion_before == 0:
            return float("nan")
        return self.confusion_recovered_count / self.confusion_before


# ---------------------------------------------------------------------------
# Stimulus loading
# ---------------------------------------------------------------------------


def load_stimuli(stimuli_dir: Path = STIMULI_DIR) -> list[Stimulus]:
    """Load every stimulus PNG, sorted by category then name.

    The sort order matters: per-stimulus pair sampling derives its sub-seed
    from the position in this list, so the order must be stable across runs.
    Raises ``FileNotFoundError`` when nothing is found, and also when one or
    more category directories are missing or empty; the message then names
    the affected categories.
    """
    stimuli: list[Stimulus] = []
    missing: list[str] = []
    for category in _CATEGORIES:
        paths = sorted((stimuli_dir / category).glob("*.png"))
        if not paths:
            missing.append(category)
        for path in paths:
            image = normalize_to_float32(iio.imread(path))
            stimuli.append(Stimulus(name=path.name, category=category, image=image))
    if not stimuli:
        raise FileNotFoundError(
            f"No stimuli found under {stimuli_dir}. "
            "Run scripts/generate_stimuli.py to create the set."
        )
    if missing:
        raise FileNotFoundError(
            f"Missing or empty stimulus categories under {stimuli_dir}: "
            f"{', '.join(missing)}. "
            "Run scripts/generate_stimuli.py to create the full set."
        )
    return stimuli


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def classify_pixel_changes(
    before_error: np.ndarray,
    after_error: np.ndarray,
    jnd: float = JND_THRESHOLD,
) -> tuple[int, int, int]:
    """Classify pixels as improved, worsened, or unchanged.

    A pixel counts as improved when its error drops by more than *jnd* and as
    worsened when it grows by more than *jnd*; anything within one JND of its
    original error is unchanged. Returns ``(improved, worsened, unchanged)``.
    """
    delta = np.asarray(before_error, dtype=np.float64) - np.asarray(after_error)
    improved = int(np.count_nonzero(delta > jnd))
    worsened = int(np.count_nonzero(delta < -jnd))
    unchanged = int(delta.size - improved - worsened)
    return improved, worsened, unchanged


def count_confusion_pairs(
    reference: np.ndarray,
    simulated: np.ndarray,
    pair_indices: np.ndarray,
    jnd: float = JND_THRESHOLD,
) -> int:
    """Count sampled pixel pairs trichromats separate but dichromats collapse.

    ``reference`` is the image a trichromat sees; separation is full CIEDE2000
    between the reference colors of each pair. ``simulated`` is the same
    content after dichromatic simulation; a pair is a confusion pair when the
    reference separates it (>= *jnd*) and the simulation collapses it (< *jnd*).
    """
    ref_flat = np.asarray(reference, dtype=np.float64).reshape(-1, 3)
    sim_flat = np.asarray(simulated, dtype=np.float64).reshape(-1, 3)
    first, second = pair_indices
    ref_lab = skcolor.rgb2lab(np.clip(ref_flat, 0.0, 1.0))
    sim_lab = skcolor.rgb2lab(np.clip(sim_flat, 0.0, 1.0))
    separated = skcolor.deltaE_ciede2000(ref_lab[first], ref_lab[second]) >= jnd
    collapsed = skcolor.deltaE_ciede2000(sim_lab[first], sim_lab[second]) < jnd
    return int(np.count_nonzero(separated & collapsed))


def confusion_pair_counts(
    reference: np.ndarray,
    simulated_before: np.ndarray,
    simulated_after: np.ndarray,
    pair_indices: np.ndarray,
    jnd: float = JND_THRESHOLD,
) -> tuple[int, int, int]:
    """Count confusion pairs before and after correction, and recovered pairs.

    All three counts share one sampled pair set and one separation test on
    the trichromat ``reference``. ``before`` and ``after`` count pairs the
    reference separates (>= *jnd*) that the respective simulation collapses
    (< *jnd*). ``after`` can exceed ``before`` when the correction newly
    collapses previously separated pairs. ``recovered`` counts only pairs
    collapsed before that the correction separates again, computed as
    ``before_mask & ~after_mask`` on the same masks, so newly collapsed
    pairs never mask recovery or produce a negative rate.

    Returns ``(before, after, recovered)``.
    """
    ref_flat = np.asarray(reference, dtype=np.float64).reshape(-1, 3)
    first, second = pair_indices
    ref_lab = skcolor.rgb2lab(np.clip(ref_flat, 0.0, 1.0))
    separated = skcolor.deltaE_ciede2000(ref_lab[first], ref_lab[second]) >= jnd

    def _collapse_mask(simulated: np.ndarray) -> np.ndarray:
        sim_flat = np.asarray(simulated, dtype=np.float64).reshape(-1, 3)
        sim_lab = skcolor.rgb2lab(np.clip(sim_flat, 0.0, 1.0))
        return skcolor.deltaE_ciede2000(sim_lab[first], sim_lab[second]) < jnd

    before_mask = separated & _collapse_mask(simulated_before)
    after_mask = separated & _collapse_mask(simulated_after)
    before = int(np.count_nonzero(before_mask))
    after = int(np.count_nonzero(after_mask))
    recovered = int(np.count_nonzero(before_mask & ~after_mask))
    return before, after, recovered


def _sample_pairs(n_pixels: int, n_pairs: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n_pairs`` distinct flat pixel-index pairs without self-pairs.

    Every returned pair joins two different pixels, and no unordered pair
    appears more than once, so self-pairs and repeated pairs cannot dilute
    the confusion-pair counts. The first batch uses the same row-major draw
    order as the former ``(2, n_pairs)`` sampler, so seeded runs keep their
    established pairs; invalid or duplicate draws are redrawn from *rng*.
    Raises ``ValueError`` when the request exceeds the available pairs.
    """
    if n_pixels < 0:
        raise ValueError("n_pixels must be non-negative")
    if n_pairs < 0:
        raise ValueError("n_pairs must be non-negative")
    available = n_pixels * (n_pixels - 1) // 2
    if n_pairs > available:
        raise ValueError(
            f"cannot draw {n_pairs} distinct pairs from {n_pixels} pixels; "
            f"only {available} unordered non-self pairs exist"
        )
    if n_pairs == 0:
        return np.empty((2, 0), dtype=np.int64)

    first = rng.integers(0, n_pixels, size=n_pairs).astype(np.int64)
    second = rng.integers(0, n_pixels, size=n_pairs).astype(np.int64)
    low = np.minimum(first, second)
    high = np.maximum(first, second)
    valid_positions = np.flatnonzero(first != second)
    keys = low[valid_positions] * np.int64(n_pixels) + high[valid_positions]
    unique_keys, first_positions = np.unique(keys, return_index=True)
    keep_positions = valid_positions[first_positions]
    keep_positions.sort()

    seen = set(unique_keys.tolist())
    extra_low: list[int] = []
    extra_high: list[int] = []
    while len(seen) < n_pairs:
        a = int(rng.integers(0, n_pixels))
        b = int(rng.integers(0, n_pixels))
        if a == b:
            continue
        lo, hi = (a, b) if a < b else (b, a)
        key = lo * n_pixels + hi
        if key in seen:
            continue
        seen.add(key)
        extra_low.append(lo)
        extra_high.append(hi)

    out_low = np.concatenate((low[keep_positions], np.asarray(extra_low, dtype=np.int64)))
    out_high = np.concatenate((high[keep_positions], np.asarray(extra_high, dtype=np.int64)))
    return np.stack((out_low, out_high))


# ---------------------------------------------------------------------------
# Evaluation driver
# ---------------------------------------------------------------------------


class StimulusMaps(NamedTuple):
    """Intermediate images and chromatic error maps for one stimulus.

    ``simulated`` is the dichromatic simulation of the original image,
    ``corrected`` the daltonized output, and ``re_simulated`` the simulation
    of ``corrected``. ``before_map`` measures the original against
    ``simulated`` and ``after_map`` the original against ``re_simulated``,
    both with CIEDE2000 chromaticity error.
    """

    simulated: np.ndarray
    corrected: np.ndarray
    re_simulated: np.ndarray
    before_map: ErrorMap
    after_map: ErrorMap


def compute_stimulus_maps(
    stimulus: Stimulus,
    deficiency: DeficiencyType,
    correct_fn: Callable[[np.ndarray, str], np.ndarray],
    simulator: ColorBlindSimulator | None = None,
) -> StimulusMaps:
    """Return simulated, re-simulated, corrected, and error maps for one stimulus.

    Exposes the intermediate arrays that :func:`_evaluate_image` discards so
    callers can render qualitative comparisons without duplicating the
    evaluation pipeline. ``before_map`` and ``after_map`` are computed with
    CIEDE2000 chromaticity error, matching the pixel-change counts.
    """
    if simulator is None:
        simulator = ColorBlindSimulator()
    image = stimulus.image
    simulated = simulator.transform_color_space(image, deficiency)
    before_map = get_error_map(image, simulated, compute_dE00=True)
    corrected = correct_fn(image.copy(), deficiency)
    re_simulated = simulator.transform_color_space(corrected, deficiency)
    after_map = get_error_map(image, re_simulated, compute_dE00=True)
    return StimulusMaps(
        simulated=simulated,
        corrected=corrected,
        re_simulated=re_simulated,
        before_map=before_map,
        after_map=after_map,
    )


def _evaluate_image(
    stimulus: Stimulus,
    deficiency: DeficiencyType,
    correct_fn: Callable[[np.ndarray, str], np.ndarray],
    simulator: ColorBlindSimulator,
    pair_indices: np.ndarray,
    jnd: float,
) -> ImageResult:
    image = stimulus.image
    maps = compute_stimulus_maps(stimulus, deficiency, correct_fn, simulator)
    before_dE00 = maps.before_map.chroma_error_dE00
    after_dE00 = maps.after_map.chroma_error_dE00
    assert before_dE00 is not None
    assert after_dE00 is not None

    improved, worsened, unchanged = classify_pixel_changes(before_dE00, after_dE00, jnd)
    confusion_before, confusion_after, confusion_recovered_count = confusion_pair_counts(
        image, maps.simulated, maps.re_simulated, pair_indices, jnd
    )

    return ImageResult(
        stimulus=stimulus.name,
        category=stimulus.category,
        deficiency=deficiency,
        pixels=int(image.shape[0] * image.shape[1]),
        before_mean=float(maps.before_map.chroma_error.mean()),
        after_mean=float(maps.after_map.chroma_error.mean()),
        improved=improved,
        worsened=worsened,
        unchanged=unchanged,
        confusion_before=confusion_before,
        confusion_after=confusion_after,
        confusion_recovered_count=confusion_recovered_count,
    )


def evaluate_method(
    correct_fn: Callable[[np.ndarray, str], np.ndarray],
    stimuli: list[Stimulus] | None = None,
    deficiencies: tuple[DeficiencyType, ...] = DEFICIENCIES,
    seed: int = SEED,
    pairs_per_image: int = PAIRS_PER_IMAGE,
    jnd: float = JND_THRESHOLD,
) -> list[ImageResult]:
    """Score a correction method on the stimulus set.

    ``correct_fn`` is any callable ``(image, deficiency) -> corrected_image``.
    Pair indices are drawn once per stimulus from ``(seed, position)`` so that
    every method is scored on identical pairs.
    """
    if stimuli is None:
        stimuli = load_stimuli()
    simulator = ColorBlindSimulator()
    results: list[ImageResult] = []
    for position, stimulus in enumerate(stimuli):
        n_pixels = stimulus.image.shape[0] * stimulus.image.shape[1]
        rng = np.random.default_rng((seed, position))
        pair_indices = _sample_pairs(n_pixels, pairs_per_image, rng)
        for deficiency in deficiencies:
            results.append(
                _evaluate_image(stimulus, deficiency, correct_fn, simulator, pair_indices, jnd)
            )
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


class _Aggregate(NamedTuple):
    label: str
    pixels: int
    before_mean: float
    after_mean: float
    ratio: float
    improved: int
    worsened: int
    unchanged: int
    confusion_before: int
    confusion_after: int
    confusion_recovered_count: int
    confusion_recovered: float


def _aggregate(group: list[ImageResult], label: str) -> _Aggregate:
    """Pool a list of per-image results into one weighted row."""
    pixels = sum(r.pixels for r in group)
    before = sum(r.before_mean * r.pixels for r in group) / pixels
    after = sum(r.after_mean * r.pixels for r in group) / pixels
    confusion_before = sum(r.confusion_before for r in group)
    confusion_after = sum(r.confusion_after for r in group)
    recovered_count = sum(r.confusion_recovered_count for r in group)
    recovered = recovered_count / confusion_before if confusion_before > 0 else float("nan")
    return _Aggregate(
        label=label,
        pixels=pixels,
        before_mean=before,
        after_mean=after,
        ratio=after / before if before > 1e-9 else float("inf"),
        improved=sum(r.improved for r in group),
        worsened=sum(r.worsened for r in group),
        unchanged=sum(r.unchanged for r in group),
        confusion_before=confusion_before,
        confusion_after=confusion_after,
        confusion_recovered_count=recovered_count,
        confusion_recovered=recovered,
    )


def _ordered_labels(present: set[str], canonical: tuple[str, ...]) -> list[str]:
    """List canonical labels first in canonical order, then any extras sorted."""
    return [label for label in canonical if label in present] + sorted(present - set(canonical))


def aggregate_by_deficiency(results: list[ImageResult]) -> list[_Aggregate]:
    """Pool per-image results into one row per deficiency.

    Every deficiency present in ``results`` appears: the canonical
    :data:`DEFICIENCIES` first in canonical order, any extras after, sorted.
    """
    return [
        _aggregate([r for r in results if r.deficiency == deficiency], deficiency)
        for deficiency in _ordered_labels({r.deficiency for r in results}, DEFICIENCIES)
    ]


def aggregate_by_category(results: list[ImageResult]) -> list[_Aggregate]:
    """Pool per-image results into one row per (category, deficiency).

    Rows follow the canonical :data:`_CATEGORIES` and :data:`DEFICIENCIES`
    order; values present in ``results`` outside those sets follow, sorted.
    """
    categories = _ordered_labels({r.category for r in results}, _CATEGORIES)
    deficiencies = _ordered_labels({r.deficiency for r in results}, DEFICIENCIES)
    rows: list[_Aggregate] = []
    for category in categories:
        for deficiency in deficiencies:
            group = [r for r in results if r.category == category and r.deficiency == deficiency]
            if group:
                rows.append(_aggregate(group, f"{category}/{deficiency}"))
    return rows


def _pct(part: int, whole: int) -> float:
    return 100.0 * part / whole if whole else 0.0


def _pct_float(value: float) -> str:
    return f"{100.0 * value:.2f}" if value == value else "n/a"


def _print_aggregate_section(title: str, rows: list[_Aggregate]) -> None:
    print(title)
    header = (
        f"{'Group':<28}{'Before':>8}{'After':>8}{'A/B':>7}"
        f"{'Impr%':>8}{'Wors%':>8}{'Unch%':>8}{'Pairs B':>9}{'Pairs A':>9}"
        f"{'Recovd':>9}{'Recov%':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row.label:<28}{row.before_mean:>8.4f}{row.after_mean:>8.4f}{row.ratio:>7.4f}"
            f"{_pct(row.improved, row.pixels):>8.2f}{_pct(row.worsened, row.pixels):>8.2f}"
            f"{_pct(row.unchanged, row.pixels):>8.2f}{row.confusion_before:>9}"
            f"{row.confusion_after:>9}{row.confusion_recovered_count:>9}"
            f"{_pct_float(row.confusion_recovered):>8}"
        )
    print()


def print_report(results: list[ImageResult], seed: int, pairs_per_image: int, jnd: float) -> None:
    """Print per-image detail, per-category pooling, and the headline table."""
    n_stimuli = len({r.stimulus for r in results})
    print(
        f"Stimuli: {n_stimuli} images | seed {seed} | JND threshold {jnd:.1f} dE00 | "
        f"{pairs_per_image} sampled pairs per image"
    )
    print()
    header = (
        f"{'Stimulus':<26}{'Deficiency':<14}{'Before':>8}{'After':>8}{'A/B':>7}"
        f"{'Impr%':>8}{'Wors%':>8}{'Unch%':>8}{'Pairs B':>9}{'Pairs A':>9}"
        f"{'Recovd':>9}{'Recov%':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.stimulus:<26}{r.deficiency:<14}{r.before_mean:>8.4f}{r.after_mean:>8.4f}"
            f"{r.ratio:>7.4f}{_pct(r.improved, r.pixels):>8.2f}{_pct(r.worsened, r.pixels):>8.2f}"
            f"{_pct(r.unchanged, r.pixels):>8.2f}{r.confusion_before:>9}{r.confusion_after:>9}"
            f"{r.confusion_recovered_count:>9}{_pct_float(r.confusion_recovered):>8}"
        )
    print()
    _print_aggregate_section("Pooled per category and deficiency", aggregate_by_category(results))
    _print_aggregate_section("Headline: pooled per deficiency", aggregate_by_deficiency(results))
    print(
        "Definitions: Before = E(original, simulated); "
        "After = E(original, simulated(corrected)); "
        "Before/After are mean a*b* chroma error while the JND columns are "
        "CIEDE2000; "
        "Impr/Wors/Unch = pixels whose CIEDE2000 chroma error moved by more "
        "than one JND; "
        "Pairs B/A = sampled pairs trichromats separate but the simulation "
        "collapses, before/after correction (Pairs A can exceed Pairs B when "
        "the correction newly collapses pairs); "
        "Recovd/Recov% = pairs collapsed before that the correction "
        "separates again, as a count and as a share of Pairs B."
    )


def main() -> None:
    def _colorcast_daltonize(image: np.ndarray, deficiency: str) -> np.ndarray:
        return daltonize(image, deficiency, intensity=1.0)

    results = evaluate_method(_colorcast_daltonize)
    print_report(results, SEED, PAIRS_PER_IMAGE, JND_THRESHOLD)


if __name__ == "__main__":
    main()
