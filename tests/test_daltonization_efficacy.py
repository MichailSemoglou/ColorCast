"""Tests for the standardized stimulus set and efficacy harness.

Covers the deterministic stimulus generator (``scripts/generate_stimuli.py``)
and the evaluation harness (``scripts/daltonization_efficacy.py``): plate
calibration against the simulator, JND-classified pixel counts, the
confusion-pair metric, method-agnostic evaluation, and the on-disk manifest.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
from decimal import Decimal
from pathlib import Path

import imageio.v3 as iio
import matplotlib
import numpy as np
import pytest
from skimage import color as skcolor

matplotlib.use("Agg")

import scripts.generate_stimuli as generate_stimuli
from colorcast.analysis.daltonization import daltonize
from colorcast.processing.simulation import ColorBlindSimulator
from scripts.daltonization_efficacy import (
    DEFICIENCIES,
    ImageResult,
    Stimulus,
    _sample_pairs,
    aggregate_by_category,
    aggregate_by_deficiency,
    classify_pixel_changes,
    compute_stimulus_maps,
    confusion_pair_counts,
    count_confusion_pairs,
    evaluate_method,
    load_stimuli,
)
from scripts.generate_stimuli import (
    MANIFEST_NAME,
    PLATE_SPECS,
    STIMULI_DIR,
    _confusion_direction,
    check_manifest,
    generate_all,
    make_categorical_bars,
    make_diverging_heatmap,
    make_plate,
    make_spectral_bands,
    plate_anchor_colors,
    write_manifest,
)

simulator = ColorBlindSimulator()


def _de00(color_a: np.ndarray, color_b: np.ndarray) -> float:
    """CIEDE2000 between two sRGB colors given as (3,) arrays."""
    lab_a = skcolor.rgb2lab(np.asarray(color_a, dtype=np.float64).reshape(1, 1, 3))
    lab_b = skcolor.rgb2lab(np.asarray(color_b, dtype=np.float64).reshape(1, 1, 3))
    return float(skcolor.deltaE_ciede2000(lab_a, lab_b)[0, 0])


def _simulate_color(color: np.ndarray, deficiency: str) -> np.ndarray:
    img = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    return simulator.transform_color_space(img, deficiency)[0, 0]


def _two_color_image(deficiency: str, size: int = 32) -> np.ndarray:
    """Half figure-anchor, half ground-anchor image for *deficiency*."""
    figure, ground = plate_anchor_colors(deficiency)
    image = np.zeros((size, size, 3), dtype=np.float32)
    image[:, : size // 2] = figure
    image[:, size // 2 :] = ground
    return image


# ---------------------------------------------------------------------------
# Plate generation
# ---------------------------------------------------------------------------


def test_make_plate_deterministic() -> None:
    """Same seed and arguments reproduce the plate array exactly."""
    first = make_plate("protanopia", seed=123)
    second = make_plate("protanopia", seed=123)
    np.testing.assert_array_equal(first, second)
    other = make_plate("protanopia", seed=124)
    assert not np.array_equal(first, other)


def test_make_plate_rejects_undersized_plate() -> None:
    """A plate smaller than one grid step cannot hold a dot and is rejected."""
    with pytest.raises(ValueError, match="too small"):
        make_plate("protanopia", size=5)
    plate = make_plate("protanopia", size=26, seed=0)
    assert plate.shape == (26, 26, 3)


@pytest.mark.parametrize("deficiency", sorted(PLATE_SPECS))
def test_plate_anchors_separate_trichromats(deficiency: str) -> None:
    """Anchor pairs exceed 40 DeltaE00 for a trichromat observer."""
    figure, ground = plate_anchor_colors(deficiency)
    assert _de00(figure, ground) >= 40.0


@pytest.mark.parametrize("deficiency", sorted(PLATE_SPECS))
def test_plate_anchors_collapse_for_matched_dichromat(deficiency: str) -> None:
    """Anchor pairs collapse below 0.01 DeltaE00 under the matched simulation."""
    figure, ground = plate_anchor_colors(deficiency)
    collapsed = _de00(_simulate_color(figure, deficiency), _simulate_color(ground, deficiency))
    assert collapsed < 0.01


@pytest.mark.parametrize("deficiency", sorted(PLATE_SPECS))
def test_rendered_plate_collapses_for_matched_dichromat(deficiency: str) -> None:
    """The simulated dot field collapses below 0.01 DeltaE00 for the dichromat."""
    plate = make_plate(deficiency, seed=(2026, 0))
    simulated = simulator.transform_color_space(plate, deficiency)
    dot_mask = np.any(plate < 0.98, axis=-1)  # everything except the white field
    sim_lab = skcolor.rgb2lab(simulated[dot_mask].astype(np.float64))
    mean_lab = np.repeat(sim_lab.mean(axis=0, keepdims=True), len(sim_lab), axis=0)
    spread = skcolor.deltaE_ciede2000(sim_lab, mean_lab)
    assert float(np.mean(spread)) < 0.01


@pytest.mark.parametrize(
    ("deficiency", "primary_axis"),
    [("protanopia", 0), ("deuteranopia", 1), ("tritanopia", 2)],
)
def test_confusion_direction_has_canonical_sign(deficiency: str, primary_axis: int) -> None:
    """Each confusion direction points along its positive primary axis."""
    direction = _confusion_direction(deficiency)
    assert direction[primary_axis] > 0.0
    figure, ground = plate_anchor_colors(deficiency)
    assert figure[primary_axis] > ground[primary_axis]


@pytest.mark.parametrize(
    ("deficiency", "primary_axis"),
    [("protanopia", 0), ("deuteranopia", 1), ("tritanopia", 2)],
)
def test_confusion_direction_canonicalizes_flipped_svd_sign(
    deficiency: str, primary_axis: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A negated SVD output is canonicalized to the same positive primary sign."""
    real_svd = np.linalg.svd

    def flipped_svd(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u, s, vt = real_svd(matrix)
        return u, s, -vt

    monkeypatch.setattr(np.linalg, "svd", flipped_svd)
    assert _confusion_direction(deficiency)[primary_axis] > 0.0


def test_visualizations_deterministic() -> None:
    """The three visualization generators reproduce byte-identical arrays."""
    for make in (make_categorical_bars, make_diverging_heatmap, make_spectral_bands):
        np.testing.assert_array_equal(make(), make())


# ---------------------------------------------------------------------------
# Pixel classification
# ---------------------------------------------------------------------------


def test_classify_pixel_changes_known_answer() -> None:
    before = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)
    after = np.array([3.4, 6.6, 5.5, 5.0], dtype=np.float32)
    improved, worsened, unchanged = classify_pixel_changes(before, after, jnd=1.0)
    assert improved == 1  # 5.0 -> 3.4 drops by 1.6
    assert worsened == 1  # 5.0 -> 6.6 grows by 1.6
    assert unchanged == 2  # both within one JND
    assert improved + worsened + unchanged == before.size


def test_classify_pixel_changes_counts_sum_to_pixels() -> None:
    rng = np.random.default_rng(7)
    before = rng.uniform(0.0, 30.0, size=(64, 64)).astype(np.float32)
    after = before + rng.normal(0.0, 2.0, size=(64, 64)).astype(np.float32)
    counts = classify_pixel_changes(before, after)
    assert sum(counts) == 64 * 64
    assert all(count >= 0 for count in counts)


# ---------------------------------------------------------------------------
# Confusion-pair metric
# ---------------------------------------------------------------------------


def test_confusion_pairs_known_answer() -> None:
    """Every cross-half pair of a two-color image collapses before correction."""
    image = _two_color_image("deuteranopia")
    size = image.shape[0]
    columns = np.arange(size * size) % size
    left = np.where(columns < size // 2)[0]
    right = np.where(columns >= size // 2)[0]
    cross_pairs = np.array([left, right])
    same_pairs = np.array([left, np.roll(left, 1)])

    simulated = simulator.transform_color_space(image, "deuteranopia")
    assert count_confusion_pairs(image, simulated, cross_pairs) == left.size
    assert count_confusion_pairs(image, simulated, same_pairs) == 0

    corrected = daltonize(image, "deuteranopia", intensity=1.0)
    re_simulated = simulator.transform_color_space(corrected, "deuteranopia")
    after = count_confusion_pairs(image, re_simulated, cross_pairs)
    assert after < left.size // 2


def test_confusion_pairs_respect_reference_separation() -> None:
    """Pairs the trichromat cannot separate never count as confusion pairs."""
    image = np.full((16, 16, 3), 0.5, dtype=np.float32)
    simulated = simulator.transform_color_space(image, "protanopia")
    pairs = np.array([np.arange(256), (np.arange(256) + 1) % 256])
    assert count_confusion_pairs(image, simulated, pairs) == 0


def test_confusion_pair_counts_measure_recovery_from_masks() -> None:
    """Recovery counts only pairs collapsed before and separated after."""
    image = _two_color_image("deuteranopia")
    size = image.shape[0]
    columns = np.arange(size * size) % size
    left = np.where(columns < size // 2)[0]
    right = np.where(columns >= size // 2)[0]
    cross_pairs = np.array([left, right])

    simulated = simulator.transform_color_space(image, "deuteranopia")
    corrected = daltonize(image, "deuteranopia", intensity=1.0)
    re_simulated = simulator.transform_color_space(corrected, "deuteranopia")

    before, after, recovered = confusion_pair_counts(image, simulated, re_simulated, cross_pairs)
    assert before == count_confusion_pairs(image, simulated, cross_pairs)
    assert after == count_confusion_pairs(image, re_simulated, cross_pairs)
    assert 0 <= recovered <= before
    # Daltonization un-collapses most cross-half pairs of the two-color image.
    assert recovered > before // 2
    # Pairs the correction newly collapses inflate the net change, never the
    # recovery count.
    assert recovered >= before - after

    # An identity correction recovers nothing and changes no count.
    before_id, after_id, recovered_id = confusion_pair_counts(
        image, simulated, simulated, cross_pairs
    )
    assert before_id == after_id == before
    assert recovered_id == 0


def test_sample_pairs_excludes_self_pairs_and_duplicates() -> None:
    """The sampler returns each unordered non-self pair at most once."""
    n_pixels = 6
    total_pairs = n_pixels * (n_pixels - 1) // 2
    pairs = _sample_pairs(n_pixels, total_pairs, np.random.default_rng(2026))
    assert pairs.shape == (2, total_pairs)
    first, second = pairs
    assert np.all(first != second)
    assert np.all(first < second)
    keys = first * n_pixels + second
    assert len(np.unique(keys)) == total_pairs
    expected = {(i, j) for i in range(n_pixels) for j in range(i + 1, n_pixels)}
    assert set(zip(first.tolist(), second.tolist(), strict=True)) == expected


def test_sample_pairs_deterministic_and_bounded() -> None:
    """Seeded requests repeat exactly, stay unique, and reject oversampling."""
    first = _sample_pairs(8, 20, np.random.default_rng((7, 3)))
    second = _sample_pairs(8, 20, np.random.default_rng((7, 3)))
    np.testing.assert_array_equal(first, second)
    other = _sample_pairs(8, 20, np.random.default_rng((7, 4)))
    assert not np.array_equal(first, other)
    keys = first[0] * 8 + first[1]
    assert keys.size == np.unique(keys).size
    assert np.all(first[0] != first[1])
    with pytest.raises(ValueError, match="distinct pairs"):
        _sample_pairs(4, 7, np.random.default_rng(0))


# ---------------------------------------------------------------------------
# Method evaluation
# ---------------------------------------------------------------------------


def _toy_stimulus(deficiency: str = "deuteranopia") -> Stimulus:
    return Stimulus(
        name="toy.png",
        category="plates",
        image=_two_color_image(deficiency, size=48),
    )


def test_evaluate_method_deterministic() -> None:
    """Identical calls return identical results, field by field."""
    stimulus = _toy_stimulus()
    kwargs = {
        "stimuli": [stimulus],
        "deficiencies": ("deuteranopia",),
        "pairs_per_image": 500,
    }
    first = evaluate_method(lambda img, d: daltonize(img, d, 1.0), **kwargs)
    second = evaluate_method(lambda img, d: daltonize(img, d, 1.0), **kwargs)
    assert first == second


def test_evaluate_method_counts_and_pairs() -> None:
    """Pixel counts sum to the pixel total and correction recovers pairs."""
    stimulus = _toy_stimulus()
    (result,) = evaluate_method(
        lambda img, d: daltonize(img, d, 1.0),
        stimuli=[stimulus],
        deficiencies=("deuteranopia",),
        pairs_per_image=1000,
    )
    assert isinstance(result, ImageResult)
    assert result.improved + result.worsened + result.unchanged == result.pixels
    assert result.pixels == 48 * 48
    assert result.confusion_before > 100
    assert result.confusion_after < result.confusion_before
    assert 0 < result.confusion_recovered_count <= result.confusion_before


def test_evaluate_method_pair_sampling_is_method_independent() -> None:
    """Two methods are scored on identical sampled pairs for the same seed."""
    stimulus = _toy_stimulus()
    identity = evaluate_method(
        lambda img, d: img,
        stimuli=[stimulus],
        deficiencies=("deuteranopia",),
        pairs_per_image=500,
    )[0]
    corrected = evaluate_method(
        lambda img, d: daltonize(img, d, 1.0),
        stimuli=[stimulus],
        deficiencies=("deuteranopia",),
        pairs_per_image=500,
    )[0]
    assert identity.confusion_before == corrected.confusion_before
    assert identity.confusion_after == identity.confusion_before
    assert identity.confusion_recovered_count == 0
    assert corrected.confusion_recovered_count <= corrected.confusion_before


def test_compute_stimulus_maps_matches_evaluation() -> None:
    """The helper exposes the same before and after maps the evaluation scores."""
    stimulus = _toy_stimulus()

    def correct(image: np.ndarray, deficiency: str) -> np.ndarray:
        return daltonize(image, deficiency, 1.0)

    maps = compute_stimulus_maps(stimulus, "deuteranopia", correct)
    (result,) = evaluate_method(
        correct,
        stimuli=[stimulus],
        deficiencies=("deuteranopia",),
        pairs_per_image=500,
    )
    assert maps.simulated.shape == stimulus.image.shape
    assert maps.corrected.shape == stimulus.image.shape
    assert maps.before_map.chroma_error_dE00 is not None
    assert maps.after_map.chroma_error_dE00 is not None
    assert float(maps.before_map.chroma_error.mean()) == pytest.approx(result.before_mean)
    assert float(maps.after_map.chroma_error.mean()) == pytest.approx(result.after_mean)


def test_aggregate_by_deficiency_pools_pixels() -> None:
    stimulus = _toy_stimulus()
    results = evaluate_method(
        lambda img, d: daltonize(img, d, 1.0),
        stimuli=[stimulus],
        deficiencies=("deuteranopia",),
        pairs_per_image=500,
    )
    (row,) = aggregate_by_deficiency(results)
    assert row.pixels == results[0].pixels
    assert row.improved + row.worsened + row.unchanged == row.pixels
    assert row.confusion_before == results[0].confusion_before
    assert row.confusion_recovered_count == results[0].confusion_recovered_count
    assert 0.0 <= row.confusion_recovered <= 1.0


def _image_result(deficiency: str, category: str = "plates") -> ImageResult:
    """Build a minimal per-image result for aggregation tests."""
    return ImageResult(
        stimulus="toy.png",
        category=category,
        deficiency=deficiency,
        pixels=100,
        before_mean=10.0,
        after_mean=5.0,
        improved=50,
        worsened=10,
        unchanged=40,
        confusion_before=20,
        confusion_after=8,
        confusion_recovered_count=12,
    )


def test_aggregate_by_deficiency_keeps_custom_deficiency() -> None:
    """Custom deficiencies pool into their own rows, after the canonical ones."""
    results = [_image_result("customopia"), _image_result("deuteranopia")]
    rows = aggregate_by_deficiency(results)
    assert [row.label for row in rows] == ["deuteranopia", "customopia"]
    assert rows[1].pixels == 100


def test_aggregate_by_category_keeps_custom_values() -> None:
    """Custom categories and deficiencies pool into rows after the canonical ones."""
    results = [
        _image_result("customopia", category="diagrams"),
        _image_result("deuteranopia", category="diagrams"),
        _image_result("deuteranopia", category="natural"),
    ]
    labels = [row.label for row in aggregate_by_category(results)]
    assert labels == [
        "natural/deuteranopia",
        "diagrams/deuteranopia",
        "diagrams/customopia",
    ]


# ---------------------------------------------------------------------------
# Committed stimulus set
# ---------------------------------------------------------------------------


def test_stimulus_manifest_matches_disk() -> None:
    """Every committed stimulus file verifies against SHA256SUMS.txt."""
    if not STIMULI_DIR.exists():
        pytest.skip("stimulus set not present")
    assert check_manifest() == []


def test_check_manifest_flags_missing_category(tmp_path: Path) -> None:
    """A wholesale missing category is reported instead of passing as OK."""
    (tmp_path / "visualizations").mkdir()
    for index in range(3):
        iio.imwrite(
            tmp_path / "visualizations" / f"toy{index}.png",
            np.full((8, 8, 3), 128, dtype=np.uint8),
        )
    write_manifest(tmp_path)
    problems = check_manifest(tmp_path)
    assert any("plates" in problem for problem in problems)
    assert any("natural" in problem for problem in problems)
    assert not any("visualizations" in problem for problem in problems)


def test_check_manifest_reports_malformed_line(tmp_path: Path) -> None:
    """A malformed manifest line is recorded as a problem, not raised."""
    (tmp_path / MANIFEST_NAME).write_text("deadbeef\n", encoding="utf-8")
    problems = check_manifest(tmp_path)
    assert any(problem.startswith("malformed line") for problem in problems)


def _make_temp_stimuli_set(stimuli_dir: Path) -> None:
    """Build a temp set with synthetic files and six natural PNGs."""
    (stimuli_dir / "natural").mkdir(parents=True)
    for index in range(6):
        iio.imwrite(
            stimuli_dir / "natural" / f"photo_{index}.png",
            np.full((8, 8, 3), 100 + index, dtype=np.uint8),
        )
    generate_all(stimuli_dir, update=True)


def test_write_manifest_uses_posix_paths_and_lf(tmp_path: Path) -> None:
    """Manifest rows use POSIX separators and LF line endings."""
    entries = [
        ("plates", "plate.png"),
        ("natural", "photo.png"),
        ("visualizations", "viz.png"),
    ]
    for category, name in entries:
        (tmp_path / category).mkdir()
        iio.imwrite(tmp_path / category / name, np.full((8, 8, 3), 128, dtype=np.uint8))
    manifest = write_manifest(tmp_path)
    data = manifest.read_bytes()
    assert b"\r" not in data
    assert b"\\" not in data
    assert data.endswith(b"\n")
    lines = data.decode("utf-8").splitlines()
    assert len(lines) == 3
    for line in lines:
        _, rel = line.split(None, 1)
        assert rel.startswith(("plates/", "natural/", "visualizations/"))
        assert rel == rel.replace("\\", "/")
        assert "\\" not in rel
        assert not rel.startswith("/")


def test_generate_all_rejects_changed_image_without_rewriting_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Default generation fails on a changed image and keeps the manifest intact."""
    stimuli_dir = tmp_path / "stimuli"
    _make_temp_stimuli_set(stimuli_dir)
    manifest = stimuli_dir / MANIFEST_NAME
    before = manifest.read_bytes()
    iio.imwrite(
        stimuli_dir / "natural" / "photo_0.png",
        np.full((8, 8, 3), 255, dtype=np.uint8),
    )
    with pytest.raises(SystemExit) as excinfo:
        generate_all(stimuli_dir)
    assert excinfo.value.code == 1
    assert manifest.read_bytes() == before
    assert "hash mismatch: natural/photo_0.png" in capsys.readouterr().err
    assert "hash mismatch: natural/photo_0.png" in check_manifest(stimuli_dir)


def test_generate_stimuli_cli_update_rewrites_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--update re-pins a changed image and leaves check_manifest clean."""
    stimuli_dir = tmp_path / "stimuli"
    _make_temp_stimuli_set(stimuli_dir)
    manifest = stimuli_dir / MANIFEST_NAME
    before = manifest.read_bytes()
    iio.imwrite(
        stimuli_dir / "natural" / "photo_0.png",
        np.full((8, 8, 3), 255, dtype=np.uint8),
    )
    monkeypatch.setattr(generate_stimuli, "STIMULI_DIR", stimuli_dir)
    generate_stimuli.main(["--update"])
    assert manifest.read_bytes() != before
    assert check_manifest(stimuli_dir) == []
    assert "manifest:" in capsys.readouterr().out


def test_generate_all_rejects_missing_and_unexpected_manifest_entries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing and unexpected manifest entries both fail verification."""
    stimuli_dir = tmp_path / "stimuli"
    _make_temp_stimuli_set(stimuli_dir)
    manifest = stimuli_dir / MANIFEST_NAME
    original = manifest.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)
    manifest.write_text("".join(lines[1:]), encoding="utf-8", newline="\n")
    with pytest.raises(SystemExit) as excinfo:
        generate_all(stimuli_dir)
    assert excinfo.value.code == 1
    error = capsys.readouterr().err
    assert "missing manifest entry: plates/ishihara_deuteranopia.png" in error
    manifest.write_text(
        original + "0" * 64 + "  extra/missing.png\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(SystemExit) as excinfo:
        generate_all(stimuli_dir)
    assert excinfo.value.code == 1
    error = capsys.readouterr().err
    assert "unexpected manifest entry: extra/missing.png" in error


def test_load_stimuli_reads_committed_set() -> None:
    """The committed set loads as 3 plates, 6 natural images, 3 visualizations."""
    if not STIMULI_DIR.exists():
        pytest.skip("stimulus set not present")
    stimuli = load_stimuli()
    counts = {"plates": 0, "natural": 0, "visualizations": 0}
    for stimulus in stimuli:
        counts[stimulus.category] += 1
        assert stimulus.image.dtype == np.float32
        assert float(stimulus.image.min()) >= 0.0
        assert float(stimulus.image.max()) <= 1.0
    assert counts == {"plates": 3, "natural": 6, "visualizations": 3}
    assert len({s.name for s in stimuli}) == 12


def test_load_stimuli_names_missing_category(tmp_path: Path) -> None:
    """A partially present set raises and names the missing or empty categories."""
    (tmp_path / "plates").mkdir()
    (tmp_path / "natural").mkdir()  # present but empty
    iio.imwrite(tmp_path / "plates" / "toy.png", np.full((8, 8, 3), 128, dtype=np.uint8))
    with pytest.raises(FileNotFoundError) as excinfo:
        load_stimuli(tmp_path)
    message = str(excinfo.value)
    assert "natural" in message
    assert "visualizations" in message
    assert "plates" not in message


def test_deficiencies_cover_supported_set() -> None:
    """The harness deficiencies match the simulator's supported set."""
    from colorcast.processing.simulation import SUPPORTED_DEFICIENCIES

    assert set(DEFICIENCIES) == set(SUPPORTED_DEFICIENCIES)


NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "daltonization_efficacy.ipynb"

_FOUR_DECIMAL_TOKEN = re.compile(r"(?<![\d.])[-+]?\d+\.\d{4}(?!\d)")
_MASKED_DECIMAL = "<4dp>"
_DECIMAL_TOLERANCE = Decimal("0.0001")


def _output_mismatches(fresh: list[str], committed: list[str]) -> list[str]:
    """Return diagnostics for stdout cells that differ beyond tolerance.

    Cell counts, per-cell line counts, and text with every 4-decimal token
    masked must match byte-for-byte, so labels, names, integer counts,
    2-decimal percentages, JND values, headers, and whitespace stay exact.
    4-decimal tokens are compared at matching positions with a tolerance of
    at most one unit in the fourth decimal (``0.0001``).
    """
    if len(fresh) != len(committed):
        return [f"cell count mismatch: fresh {len(fresh)} vs committed {len(committed)}"]
    mismatches: list[str] = []
    for cell_index, (fresh_cell, committed_cell) in enumerate(zip(fresh, committed, strict=True)):
        fresh_lines = fresh_cell.splitlines(keepends=True)
        committed_lines = committed_cell.splitlines(keepends=True)
        if len(fresh_lines) != len(committed_lines):
            mismatches.append(
                f"cell {cell_index}: line count mismatch: "
                f"fresh {len(fresh_lines)} vs committed {len(committed_lines)}"
            )
            continue
        for line_index, (fresh_line, committed_line) in enumerate(
            zip(fresh_lines, committed_lines, strict=True), start=1
        ):
            fresh_masked = _FOUR_DECIMAL_TOKEN.sub(_MASKED_DECIMAL, fresh_line)
            committed_masked = _FOUR_DECIMAL_TOKEN.sub(_MASKED_DECIMAL, committed_line)
            if fresh_masked != committed_masked:
                fresh_preview = fresh_line.rstrip("\n")
                committed_preview = committed_line.rstrip("\n")
                mismatches.append(
                    f"cell {cell_index} line {line_index}: "
                    f"fresh {fresh_preview!r} vs committed {committed_preview!r}"
                )
        fresh_tokens = _FOUR_DECIMAL_TOKEN.findall(fresh_cell)
        committed_tokens = _FOUR_DECIMAL_TOKEN.findall(committed_cell)
        if len(fresh_tokens) != len(committed_tokens):
            mismatches.append(
                f"cell {cell_index}: 4-decimal token count mismatch: "
                f"fresh {len(fresh_tokens)} vs committed {len(committed_tokens)}"
            )
            continue
        for token_index, (fresh_token, committed_token) in enumerate(
            zip(fresh_tokens, committed_tokens, strict=True)
        ):
            delta = abs(Decimal(fresh_token) - Decimal(committed_token))
            if delta > _DECIMAL_TOLERANCE:
                mismatches.append(
                    f"cell {cell_index} decimal token {token_index}: "
                    f"fresh {fresh_token} vs committed {committed_token} "
                    f"(delta {delta})"
                )
    return mismatches


def test_output_mismatches_accepts_actual_one_ulp_drifts() -> None:
    """The three observed fourth-decimal drifts and a ratio drift pass."""
    committed_lines = [
        "ishihara_deuteranopia.png tritanopia      3.1725  3.2294 1.0180"
        "    0.00    0.00  100.00       12       40        0    0.00\n",
        "ishihara_tritanopia.png   protanopia      1.8547  1.9765 1.0657"
        "    0.00    0.00  100.00       12       18        6   50.00\n",
        "deuteranopia                 13.1737 14.3714 1.0909"
        "    0.00   18.17   81.82     6827     2457     4788   70.13\n",
    ]
    fresh_lines = [
        line.replace("3.1725", "3.1724")
        .replace("1.8547", "1.8546")
        .replace("14.3714", "14.3713")
        .replace("1.0909", "1.0908")
        for line in committed_lines
    ]
    fresh_cells = ["".join(fresh_lines), "OK\n"]
    committed_cells = ["".join(committed_lines), "OK\n"]
    assert _output_mismatches(fresh_cells, committed_cells) == []


@pytest.mark.parametrize(
    ("committed_token", "fresh_token"),
    [
        ("1.8547", "1.8545"),
        ("3.1725", "3.1728"),
        ("14.3714", "14.3711"),
    ],
)
def test_output_mismatches_rejects_drift_beyond_tolerance(
    committed_token: str, fresh_token: str
) -> None:
    """A change of two or more units in the fourth decimal is rejected."""
    committed = f"plate.png protanopia {committed_token} 1.0000 50.00\n"
    fresh = f"plate.png protanopia {fresh_token} 1.0000 50.00\n"
    mismatches = _output_mismatches([fresh], [committed])
    assert len(mismatches) == 1
    assert fresh_token in mismatches[0]
    assert committed_token in mismatches[0]


@pytest.mark.parametrize(
    ("committed_line", "fresh_line"),
    [
        ("ishihara_tritanopia.png 1.8547\n", "ishihara_tritanopia.jpg 1.8547\n"),
        ("plate.png 1.8547 12 50.00%\n", "plate.png 1.8547 13 50.00%\n"),
        ("plate.png 1.8547 50.00%\n", "plate.png 1.8547 50.01%\n"),
        ("plate.png 1.8547 JND 1.0\n", "plate.png 1.8547 JND 1.1\n"),
        ("segment before_mean 1.0000\n", "segment after_mean 1.0000\n"),
    ],
)
def test_output_mismatches_rejects_non_decimal_text_changes(
    committed_line: str, fresh_line: str
) -> None:
    """Labels, counts, percentages, JND values, and headers stay exact."""
    assert _output_mismatches([fresh_line], [committed_line])


def test_output_mismatches_rejects_structure_changes() -> None:
    """Cell counts, line counts, and whitespace must match exactly."""
    assert _output_mismatches(["one\n"], ["one\n", "two\n"])
    assert _output_mismatches(["one\n"], ["one\n\n"])
    assert _output_mismatches(["one\ntwo\n"], ["one\n"])
    assert _output_mismatches(["one 1.0000\n"], ["one 1.0000"])
    assert _output_mismatches(["one 1.0000\n"], ["one  1.0000\n"])


def test_notebook_output_matches_current_harness() -> None:
    """The committed notebook output matches the current harness report.

    Executes the notebook's code cells in one shared namespace and compares
    each cell's captured stdout against the outputs committed in the .ipynb
    file, so a harness change cannot leave stale committed output behind.
    The comparison requires identical structure and non-numeric text, while
    4-decimal tokens may differ by at most one unit in the fourth decimal to
    absorb last-digit floating-point drift across library versions. The
    report cell must also route through the harness's ``print_report``.
    """
    if not NOTEBOOK_PATH.exists():
        pytest.skip("notebook not present")
    if not STIMULI_DIR.exists():
        pytest.skip("stimulus set not present")
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]

    namespace: dict = {}
    fresh_outputs: list[str] = []
    for cell in code_cells:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile("".join(cell["source"]), "<notebook>", "exec"), namespace)
        fresh_outputs.append(buffer.getvalue())

    committed_outputs = [
        "".join(part for output in cell.get("outputs", []) for part in output.get("text", []))
        for cell in code_cells
    ]
    assert "print_report" in "".join(code_cells[-1]["source"])
    message = "Stale notebook outputs; re-execute notebooks/daltonization_efficacy.ipynb"
    mismatches = _output_mismatches(fresh_outputs, committed_outputs)
    details = "\n".join(mismatches[:10])
    if len(mismatches) > 10:
        details += f"\n... and {len(mismatches) - 10} more mismatches"
    assert not mismatches, f"{message}\n{details}"
    image_outputs = [
        output
        for cell in code_cells
        for output in cell.get("outputs", [])
        if "image/png" in output.get("data", {})
    ]
    assert len(image_outputs) >= 3, "Committed notebook is missing inline figure outputs"


def test_drift_guard_rejects_tampered_committed_output() -> None:
    """A stale committed output changed beyond tolerance fails the guard."""
    if not NOTEBOOK_PATH.exists():
        pytest.skip("notebook not present")
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    committed_outputs = [
        "".join(part for output in cell.get("outputs", []) for part in output.get("text", []))
        for cell in code_cells
    ]
    tampered_outputs: list[str] = []
    tampered = False
    for text in committed_outputs:
        if not tampered and (match := _FOUR_DECIMAL_TOKEN.search(text)):
            shifted = Decimal(match.group()) + Decimal("0.001")
            text = text[: match.start()] + f"{shifted:.4f}" + text[match.end() :]
            tampered = True
        tampered_outputs.append(text)
    assert tampered, "committed notebook outputs contain no 4-decimal token"
    assert _output_mismatches(tampered_outputs, committed_outputs)
