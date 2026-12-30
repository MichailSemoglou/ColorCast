"""Tests for the CVD accessibility dashboard and lazy analysis exports."""

import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import colorcast.analysis as analysis_package
from colorcast.analysis.appearance import ICtCpSpace
from colorcast.analysis.dashboard import (
    DEFICIENCIES,
    DEFICIENCY_LABELS,
    DashboardResult,
    _show_heatmap,
    compute_dashboard,
    format_summary_table,
    generate_dashboard_report,
    heatmap_title,
)
from colorcast.analysis.error_map import ErrorMap
from colorcast.processing.simulation import ColorBlindSimulator

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_error_map_with_metric(metric):
    metric_array = np.asarray(metric, dtype=np.float32)
    height, width = metric_array.shape
    return ErrorMap(
        signed=np.zeros((height, width, 3), dtype=np.float32),
        absolute=np.zeros((height, width, 3), dtype=np.float32),
        chroma_error=metric_array,
        signed_chroma_ab=np.zeros((height, width, 2), dtype=np.float32),
        orig_l_star=np.zeros((height, width), dtype=np.float32),
    )


def _render_heatmap(metric):
    fig = Figure(figsize=(2, 2))
    FigureCanvasAgg(fig)
    axis = fig.add_subplot(1, 1, 1)
    _show_heatmap(axis, metric)
    image = axis.images[0]
    return axis, image, np.asarray(image.get_array())


class TestPublicApi:
    """Tests for the public dashboard names and package lazy imports."""

    def test_public_constants_and_aliases(self):
        from colorcast.analysis import dashboard

        assert DEFICIENCIES == ("protanopia", "deuteranopia", "tritanopia")
        assert DEFICIENCY_LABELS == {
            "protanopia": "Protanopia (red-blind)",
            "deuteranopia": "Deuteranopia (green-blind)",
            "tritanopia": "Tritanopia (blue-blind)",
        }
        assert dashboard._DEFICIENCIES is DEFICIENCIES
        assert dashboard._DEFICIENCY_LABELS is DEFICIENCY_LABELS
        assert dashboard._heatmap_title is heatmap_title

    def test_heatmap_title_known_values_and_idempotence(self):
        assert heatmap_title("protanopia", "ICtCp") == "ICtCp (P)"
        assert heatmap_title("deuteranopia", "CIEDE2000") == "CIEDE2000 (D)"
        assert heatmap_title("tritanopia", "CIEDE2000") == "CIEDE2000 (T)"
        assert heatmap_title("protanopia", "ICtCp (P)") == "ICtCp (P)"
        assert heatmap_title("deuteranopia", "CIEDE2000 (D)") == "CIEDE2000 (D)"

    def test_heatmap_title_unknown_deficiency_fallback(self):
        assert heatmap_title("achromatopsia", "ICtCp") == "ICtCp (A)"
        assert heatmap_title("", "ICtCp") == "ICtCp (?)"

    def test_package_exposes_lazy_visualization_exports(self):
        from colorcast.analysis.visualization import (
            visualize_transfer_result as direct_visualize_transfer_result,
        )

        assert "visualize_transfer_result" in dir(analysis_package)
        assert "create_side_by_side_comparison" in analysis_package.__all__
        assert analysis_package.visualize_transfer_result is direct_visualize_transfer_result
        with pytest.raises(AttributeError, match="has no attribute 'definitely_missing'"):
            _ = analysis_package.definitely_missing

    def test_non_visual_imports_work_without_matplotlib(self):
        script = textwrap.dedent("""
            import sys
            from importlib.abc import MetaPathFinder


            class BlockMatplotlib(MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname == "matplotlib" or fullname.startswith("matplotlib."):
                        raise ModuleNotFoundError(f"blocked import: {fullname}")
                    return None


            sys.meta_path.insert(0, BlockMatplotlib())

            import numpy as np
            import colorcast
            from colorcast import daltonize
            from colorcast.analysis import make_appearance_space, get_error_map
            from colorcast.analysis.daltonization import apply_daltonization
            from colorcast.analysis.error_map import summarize_error_map
            from colorcast.analysis.dashboard import (
                DEFICIENCIES,
                DEFICIENCY_LABELS,
                compute_dashboard,
                generate_dashboard_report,
                heatmap_title,
            )

            image = np.full((2, 2, 3), 0.5, dtype=np.float32)
            simulated = daltonize(image, "deuteranopia", intensity=0.5)
            error_map = get_error_map(image, simulated)
            corrected = apply_daltonization(image, error_map, "deuteranopia")
            summary = summarize_error_map(error_map)
            dashboard = compute_dashboard(image, max_workers=1)

            assert corrected.shape == image.shape
            assert summary["mean_chroma_error"] >= 0.0
            assert make_appearance_space("ictcp").name == "ICtCp"
            assert dashboard.metric_label == "CIEDE2000"
            assert callable(generate_dashboard_report)
            assert DEFICIENCIES == tuple(DEFICIENCY_LABELS)
            assert heatmap_title("protanopia", "ICtCp") == "ICtCp (P)"
            assert "colorcast.analysis.visualization" not in sys.modules
            loaded = [
                name
                for name in sys.modules
                if name == "matplotlib" or name.startswith("matplotlib.")
            ]
            assert not loaded, loaded
            try:
                from colorcast.analysis import visualize_transfer_result  # noqa: F401
            except ModuleNotFoundError:
                pass
            else:
                raise AssertionError("visualization import should require matplotlib")
            print("OK")
            """)
        project_root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == "OK"


class TestComputeDashboard:
    """Tests for compute_dashboard."""

    def test_gray_image_has_zero_error_for_all_deficiencies(self):
        image = np.full((8, 10, 3), 0.5, dtype=np.float32)

        result = compute_dashboard(image, max_workers=1)

        assert result.original.shape == (8, 10, 3)
        assert result.original.dtype == np.float32
        np.testing.assert_allclose(result.original, image)
        assert set(result.simulated) == set(DEFICIENCIES)
        assert set(result.error_maps) == set(DEFICIENCIES)
        assert set(result.summary) == set(DEFICIENCIES)
        assert result.metric_label == "CIEDE2000"

        for deficiency in DEFICIENCIES:
            np.testing.assert_allclose(result.simulated[deficiency], image, atol=1e-5)
            error_map = result.error_maps[deficiency]
            assert error_map.chroma_error_dE00 is not None
            metric = error_map.preferred_metric()
            assert metric is error_map.chroma_error_dE00
            assert np.max(metric) < 1e-3
            stats = result.summary[deficiency]
            assert set(stats) == {
                "mean_error",
                "median_error",
                "p95_error",
                "percent_affected",
            }
            assert stats["mean_error"] == pytest.approx(0.0, abs=1e-3)
            assert stats["median_error"] == pytest.approx(0.0, abs=1e-3)
            assert stats["p95_error"] == pytest.approx(0.0, abs=1e-3)
            assert stats["percent_affected"] == pytest.approx(0.0, abs=1e-6)

    def test_seeded_image_with_appearance_space(self):
        rng = np.random.default_rng(3)
        image = rng.random((12, 16, 3)).astype(np.float32)
        space = ICtCpSpace()
        simulator = ColorBlindSimulator()

        result = compute_dashboard(image, max_workers=2, appearance=space)

        assert result.metric_label == "ICtCp"
        assert set(result.simulated) == set(DEFICIENCIES)
        assert set(result.error_maps) == set(DEFICIENCIES)
        assert set(result.summary) == set(DEFICIENCIES)
        for deficiency in DEFICIENCIES:
            expected_simulated = simulator.transform_color_space(image, deficiency)
            np.testing.assert_allclose(result.simulated[deficiency], expected_simulated, atol=1e-6)
            error_map = result.error_maps[deficiency]
            assert error_map.chroma_error_dE00 is None
            assert error_map.appearance_delta_name == "ICtCp"
            assert error_map.appearance_delta is not None
            expected_delta = space.delta_E(image, expected_simulated).values
            np.testing.assert_allclose(
                error_map.appearance_delta,
                expected_delta,
                rtol=1e-5,
                atol=1e-5,
            )
            metric = error_map.preferred_metric()
            assert metric is error_map.appearance_delta
            expected_summary = {
                "mean_error": float(np.mean(metric)),
                "median_error": float(np.median(metric)),
                "p95_error": float(np.percentile(metric, 95)),
                "percent_affected": float(np.count_nonzero(metric > 1.0) / metric.size * 100.0),
            }
            assert result.summary[deficiency] == pytest.approx(expected_summary)
            assert 0.0 <= result.summary[deficiency]["percent_affected"] <= 100.0
            assert result.summary[deficiency]["p95_error"] > 0.0

    def test_uint8_input_is_normalized_before_processing(self):
        image_uint8 = np.full((6, 8, 3), 128, dtype=np.uint8)
        expected = np.full((6, 8, 3), 128.0 / 255.0, dtype=np.float32)

        from_uint8 = compute_dashboard(image_uint8, max_workers=1)
        from_float = compute_dashboard(expected, max_workers=1)

        assert from_uint8.original.dtype == np.float32
        np.testing.assert_allclose(from_uint8.original, expected, atol=1e-6)
        for deficiency in DEFICIENCIES:
            np.testing.assert_allclose(
                from_uint8.simulated[deficiency],
                from_float.simulated[deficiency],
                atol=1e-6,
            )

    def test_metric_label_raises_for_empty_error_maps(self):
        result = DashboardResult(
            original=np.zeros((1, 1, 3), dtype=np.float32),
            simulated={},
            error_maps={},
            summary={},
        )
        with pytest.raises(ValueError, match="error_maps is empty"):
            _ = result.metric_label


class TestFormatSummaryTable:
    """Tests for format_summary_table."""

    def test_known_rows_and_missing_deficiency_rendering(self):
        summary = {
            "protanopia": {
                "mean_error": 1.25,
                "median_error": 0.5,
                "p95_error": 3.5,
                "percent_affected": 12.5,
            },
            "deuteranopia": {
                "mean_error": 2.0,
                "median_error": 1.0,
                "p95_error": 4.0,
                "percent_affected": 0.0,
            },
        }
        result = DashboardResult(
            original=np.zeros((1, 1, 3), dtype=np.float32),
            simulated={},
            error_maps={},
            summary=summary,
        )

        table = format_summary_table(result)
        lines = table.splitlines()

        assert len(lines) == 5
        assert lines[1] == "-" * 68
        assert "Deficiency" in lines[0]
        assert "Mean ΔE" in lines[0]
        assert "Median ΔE" in lines[0]
        assert "p95 ΔE" in lines[0]
        assert "Affected %" in lines[0]
        assert lines[2].split() == [
            "Protanopia",
            "1.250",
            "0.500",
            "3.500",
            "12.5%",
        ]
        assert lines[3].split() == [
            "Deuteranopia",
            "2.000",
            "1.000",
            "4.000",
            "0.0%",
        ]
        assert lines[4].split() == ["Tritanopia", "n/a", "n/a", "n/a", "n/a"]


class TestShowHeatmap:
    """Tests for the NaN-safe heatmap renderer."""

    def test_partial_nan_uses_finite_maximum(self):
        metric = np.array([[1.0, np.nan], [2.0, np.nan]], dtype=np.float32)

        axis, image, displayed = _render_heatmap(metric)

        np.testing.assert_allclose(displayed, [[0.5, 0.0], [1.0, 0.0]])
        assert image.get_cmap().name == "hot"
        assert image.get_clim() == (0.0, 1.0)
        assert not axis.axison

    def test_all_nan_renders_flat_zero_map(self):
        metric = np.full((2, 3), np.nan, dtype=np.float32)

        axis, image, displayed = _render_heatmap(metric)

        assert displayed.shape == (2, 3)
        assert np.all(np.isfinite(displayed))
        np.testing.assert_array_equal(displayed, 0.0)
        assert image.get_clim() == (0.0, 1.0)
        assert not axis.axison

    def test_infinite_values_are_replaced_with_zero(self):
        metric = np.array([[np.inf, -np.inf], [2.0, 1.0]], dtype=np.float32)

        _, _, displayed = _render_heatmap(metric)

        np.testing.assert_allclose(displayed, [[0.0, 0.0], [1.0, 0.5]])

    def test_empty_metric_renders_placeholder(self):
        _, _, displayed = _render_heatmap(np.empty((0, 0), dtype=np.float32))

        assert displayed.shape == (1, 1)
        np.testing.assert_array_equal(displayed, 0.0)


class TestGenerateDashboardReport:
    """End-to-end tests for generate_dashboard_report."""

    def test_creates_nested_parent_directories_and_writes_png(self, tmp_path):
        rng = np.random.default_rng(7)
        image = rng.random((8, 10, 3)).astype(np.float32)
        result = compute_dashboard(image, max_workers=1)
        output_path = tmp_path / "reports" / "nested" / "dashboard.png"

        returned = generate_dashboard_report(result, str(output_path))

        assert returned == str(output_path)
        assert output_path.is_file()
        data = output_path.read_bytes()
        assert data.startswith(PNG_MAGIC)
        assert len(data) > 1000

    def test_handles_all_nan_heatmaps_and_custom_title(self, tmp_path):
        rng = np.random.default_rng(8)
        image = rng.random((4, 4, 3)).astype(np.float32)
        error_maps = {
            deficiency: _make_error_map_with_metric(np.full((4, 4), np.nan, dtype=np.float32))
            for deficiency in DEFICIENCIES
        }
        result = DashboardResult(
            original=image,
            simulated={deficiency: image.copy() for deficiency in DEFICIENCIES},
            error_maps=error_maps,
            summary={},
        )
        output_path = tmp_path / "nan" / "dashboard_nan.png"

        returned = generate_dashboard_report(result, str(output_path), title="NaN Heatmaps")

        assert returned == str(output_path)
        assert output_path.is_file()
        data = output_path.read_bytes()
        assert data.startswith(PNG_MAGIC)
        assert len(data) > 1000
