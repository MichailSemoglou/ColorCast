"""Headless GUI smoke tests for ColorCast.

Run with: QT_QPA_PLATFORM=offscreen pytest tests/test_gui.py
"""

import gc
import json
import logging
import os
from pathlib import Path

# Default to offscreen rendering before any Qt import; an explicit
# QT_QPA_PLATFORM from the environment takes precedence.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5 import QtCore


@pytest.fixture(scope="module")
def qt_app():
    """Create a QApplication for headless tests."""
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _select_combo_method(combo, method_id):
    """Select a method in the combo box by its registered ID."""
    for row in range(combo.count()):
        item = combo.model().item(row)
        if item.data(QtCore.Qt.UserRole) == method_id:
            combo.setCurrentIndex(row)
            return
    raise ValueError(f"Method {method_id!r} not found in combo")


def _sample_rgb(h: int = 16, w: int = 16, seed: int = 0) -> np.ndarray:
    """Build a deterministic float32 RGB test image."""
    rng = np.random.default_rng(seed)
    return rng.random((h, w, 3)).astype(np.float32)


def _write_test_image(path: Path, seed: int = 0, height: int = 16, width: int = 16) -> None:
    """Write a deterministic RGB image to disk for loader tests."""
    from colorcast.processing.image_loader import save_image

    save_image(_sample_rgb(height, width, seed=seed), str(path))


def _run_main_with_captured_window(monkeypatch, config_path: Path) -> dict:
    """Run main() with fake Qt objects and return the captured window arguments."""
    import colorcast.gui as gui_module

    captured: dict = {}

    class FakeApplication:
        def __init__(self, argv):
            self.argv = argv

        def setStyle(self, style):
            pass

        def setPalette(self, palette):
            pass

        def setStyleSheet(self, sheet):
            pass

        def exec(self):
            return 0

    class FakeWindow:
        def __init__(self, config, *, config_path=None):
            captured["config"] = config
            captured["config_path"] = config_path

        def show(self):
            pass

    monkeypatch.setattr(
        gui_module.ColorCastConfig,
        "get_config_path",
        staticmethod(lambda: config_path),
    )
    monkeypatch.setattr(gui_module, "QApplication", FakeApplication)
    monkeypatch.setattr(gui_module, "StyleTransferApp", FakeWindow)
    monkeypatch.setattr(gui_module, "_apply_dark_window_chrome", lambda: None)
    gui_module.main()
    return captured


class TestMethodSwitchTogglesStyleButton:
    """Method-change toggles the style button and label correctly."""

    def test_reference_method_enables_style_button(self, qt_app):
        from colorcast.gui import StyleTransferApp

        window = StyleTransferApp()
        assert window.load_style_button.isEnabled()

    def test_simulator_disables_style_button(self, qt_app):
        from colorcast.gui import StyleTransferApp

        window = StyleTransferApp()
        _select_combo_method(window.method_combo, "simulate_protanopia")

        assert not window.load_style_button.isEnabled()

    def test_simulator_sets_placeholder_text(self, qt_app):
        from colorcast.gui import StyleTransferApp

        window = StyleTransferApp()
        _select_combo_method(window.method_combo, "simulate_deuteranopia")

        assert "Not needed for this mode" in window.style_label.text()

    def test_switch_back_to_reference_enables_button(self, qt_app):
        from colorcast.gui import StyleTransferApp

        window = StyleTransferApp()

        _select_combo_method(window.method_combo, "simulate_protanopia")
        assert not window.load_style_button.isEnabled()

        _select_combo_method(window.method_combo, "histogram")
        assert window.load_style_button.isEnabled()


class TestApplyWithNoImages:
    """apply_style_transfer with missing images shows warning."""

    def test_apply_without_content_shows_warning(self, qt_app, monkeypatch):
        from PyQt5.QtWidgets import QMessageBox

        from colorcast.gui import StyleTransferApp

        window = StyleTransferApp()
        warning_calls = []

        def fake_warning(parent, title, msg):
            warning_calls.append((title, msg))

        monkeypatch.setattr(QMessageBox, "warning", fake_warning)

        window.apply_style_transfer()

        assert len(warning_calls) == 1
        assert warning_calls[0][0] == "Missing Images"

    def test_apply_without_style_on_reference_method_shows_warning(self, qt_app, monkeypatch):
        from PyQt5.QtWidgets import QMessageBox

        from colorcast.gui import StyleTransferApp

        window = StyleTransferApp()
        window.content_image = _sample_rgb(16, 16, seed=0)
        window.style_image = None

        warning_calls = []

        def fake_warning(parent, title, msg):
            warning_calls.append((title, msg))

        monkeypatch.setattr(QMessageBox, "warning", fake_warning)

        window.apply_style_transfer()

        assert len(warning_calls) == 1
        assert "style image" in warning_calls[0][1].lower()


class TestShowDashboard:
    """show_dashboard guards against missing content image."""

    def test_no_content_image_shows_warning(self, qt_app, monkeypatch):
        from PyQt5.QtWidgets import QMessageBox

        from colorcast.gui import StyleTransferApp

        window = StyleTransferApp()
        warning_calls = []

        def fake_warning(parent, title, msg):
            warning_calls.append((title, msg))

        monkeypatch.setattr(QMessageBox, "warning", fake_warning)

        window.show_dashboard()

        assert len(warning_calls) == 1
        assert "content image" in warning_calls[0][1].lower()


def _make_dashboard_result(h: int = 8, w: int = 8):
    """Build a minimal DashboardResult for unit tests."""
    from colorcast.analysis.dashboard import DEFICIENCIES, DashboardResult
    from colorcast.analysis.error_map import ErrorMap

    rng = np.random.default_rng(0)
    original = rng.random((h, w, 3)).astype(np.float32)
    sim = rng.random((h, w, 3)).astype(np.float32)
    chroma_err = (rng.random((h, w)) * 10).astype(np.float32)
    em = ErrorMap(
        signed=np.zeros((h, w, 3), np.float32),
        absolute=np.zeros((h, w, 3), np.float32),
        chroma_error=chroma_err,
        chroma_error_dE00=chroma_err.copy(),
        signed_chroma_ab=np.zeros((h, w, 2), np.float32),
        orig_l_star=np.zeros((h, w), np.float32),
    )
    return original, DashboardResult(
        original=original,
        simulated=dict.fromkeys(DEFICIENCIES, sim),
        error_maps=dict.fromkeys(DEFICIENCIES, em),
        summary={
            d: {
                "mean_error": 1.0,
                "median_error": 0.5,
                "p95_error": 2.0,
                "percent_affected": 30.0,
            }
            for d in DEFICIENCIES
        },
    )


def test_heatmap_title_uses_selected_metric_label():
    from colorcast.analysis.dashboard import heatmap_title

    assert heatmap_title("protanopia", "ICtCp") == "ICtCp (P)"
    assert heatmap_title("deuteranopia", "CIEDE2000") == "CIEDE2000 (D)"
    assert heatmap_title("unknown", "ICtCp") == "ICtCp (U)"


class TestDashboardDialogComputationRequests:
    """DashboardDialog request lifecycle keeps the report button state in sync."""

    def test_start_computation_disables_report_button(self, qt_app, monkeypatch):
        """Verify that dashboard work disables the report button.

        The test uses the qt_app fixture to provide a Qt application context and
        the monkeypatch fixture to replace the worker launcher and dashboard
        computation with no-op functions. The test returns None because it only
        asserts on the widget state.
        """
        from colorcast.gui import DashboardDialog

        monkeypatch.setattr("colorcast.gui._run_in_thread", lambda target, *, on_done=None: None)

        dialog = DashboardDialog(_sample_rgb(8, 8, seed=1))
        dialog._report_button.setEnabled(True)

        dialog._start_computation()

        assert dialog._report_button is not None
        assert not dialog._report_button.isEnabled()


class TestDashboardDialogPopulateResults:
    """DashboardDialog._populate_results with a precomputed DashboardResult."""

    def test_summary_label_populated_and_report_button_enabled(self, qt_app, monkeypatch):
        from colorcast.gui import DashboardDialog

        monkeypatch.setattr(DashboardDialog, "_start_computation", lambda self: None)

        original, result = _make_dashboard_result()
        dialog = DashboardDialog(original)
        dialog._result = result
        dialog._populate_results()

        assert dialog._summary_label is not None
        text = dialog._summary_label.text()
        assert "Protanopia" in text
        assert dialog._report_button is not None
        assert dialog._report_button.isEnabled()

    def test_stale_completion_does_not_mutate_current_result(self, qt_app, monkeypatch):
        import colorcast.gui as gui_module
        from colorcast.gui import DashboardDialog

        pending = []

        def fake_run(target, *, on_done=None):
            pending.append((target, on_done))

        monkeypatch.setattr(gui_module, "_run_in_thread", fake_run)
        monkeypatch.setattr(
            gui_module, "compute_dashboard", lambda image, appearance=None: object()
        )

        # Suppress the initial _start_computation call from __init__ so the
        # test controls exactly how many requests are queued.
        monkeypatch.setattr(DashboardDialog, "_start_computation", lambda self: None)

        dialog = DashboardDialog(_sample_rgb(8, 8, seed=2))
        monkeypatch.undo()

        # Re-apply the _run_in_thread patch (undo restores it to the real
        # implementation, which would run the target in a real thread).
        monkeypatch.setattr(gui_module, "_run_in_thread", fake_run)
        monkeypatch.setattr(dialog, "_populate_results", lambda: None)

        dialog._start_computation()
        dialog._start_computation()
        assert len(pending) == 2

        # Set a sentinel result to verify no stale completion mutates it.
        sentinel = object()
        dialog._result = sentinel

        pending[0][0]()
        pending[0][1]()

        assert dialog._result is sentinel
        assert dialog._error is None

        pending[1][0]()
        pending[1][1]()

        assert dialog._result is not None
        assert dialog._error is None


class TestShowImagePixelFidelity:
    """show_image produces rounded pixels that stay valid after allocations."""

    def test_show_image_rounds_instead_of_truncating(self, qt_app):
        from colorcast.gui import StyleTransferApp
        from colorcast.utils.config import ColorCastConfig

        window = StyleTransferApp(ColorCastConfig(preview_size=4))
        image = np.empty((4, 4, 3), dtype=np.float32)
        image[:, :, 0] = 0.501
        image[:, :, 1] = 0.301
        image[:, :, 2] = 0.701

        window.show_image(image, window.result_label)

        pixel = window.result_label.pixmap().toImage().pixelColor(0, 0)
        assert (pixel.red(), pixel.green(), pixel.blue()) == (128, 77, 179)

    def test_show_image_clips_out_of_range_values(self, qt_app):
        from colorcast.gui import StyleTransferApp
        from colorcast.utils.config import ColorCastConfig

        window = StyleTransferApp(ColorCastConfig(preview_size=4))
        image = np.empty((4, 4, 3), dtype=np.float32)
        image[:, :, 0] = -0.5
        image[:, :, 1] = 0.5
        image[:, :, 2] = 1.5

        window.show_image(image, window.result_label)

        pixel = window.result_label.pixmap().toImage().pixelColor(0, 0)
        assert (pixel.red(), pixel.green(), pixel.blue()) == (0, 128, 255)

    def test_show_image_pixels_stay_valid_after_allocations(self, qt_app):
        from colorcast.gui import StyleTransferApp
        from colorcast.utils.config import ColorCastConfig

        window = StyleTransferApp(ColorCastConfig(preview_size=4))
        image = np.full((4, 4, 3), [0.501, 0.301, 0.701], dtype=np.float32)
        window.show_image(image, window.result_label)
        del image
        gc.collect()
        for value in range(32):
            _ = np.full((64, 64, 3), value / 255.0, dtype=np.float32)

        pixmap = window.result_label.pixmap()
        assert not pixmap.isNull()
        pixel = pixmap.toImage().pixelColor(0, 0)
        assert (pixel.red(), pixel.green(), pixel.blue()) == (128, 77, 179)


class TestDaltonizationIntensityContract:
    """The GUI slider label and behavior match the simulated baseline."""

    def test_slider_label_describes_uncorrected_simulation_baseline(self, qt_app):
        from colorcast.gui import DALTONIZATION_SLIDER_LABEL, StyleTransferApp
        from colorcast.processing.registry import registry
        from colorcast.utils.config import ColorCastConfig

        label = DALTONIZATION_SLIDER_LABEL.lower()
        assert "0%" in label
        assert "uncorrected simulated baseline" in label
        assert "original" not in label

        window = StyleTransferApp(ColorCastConfig(default_method="daltonize_protanopia"))
        assert window.intensity_heading_label.text() == DALTONIZATION_SLIDER_LABEL

        _select_combo_method(window.method_combo, "meanstd")
        assert window.intensity_heading_label.text() == registry.get_method("meanstd").slider_label

        _select_combo_method(window.method_combo, "daltonize_deuteranopia")
        assert window.intensity_heading_label.text() == DALTONIZATION_SLIDER_LABEL

    def test_zero_intensity_yields_uncorrected_simulation(self, qt_app):
        from colorcast.analysis.daltonization import daltonize
        from colorcast.gui import StyleTransferApp

        window = StyleTransferApp()
        content = _sample_rgb(8, 8, seed=4)
        _select_combo_method(window.method_combo, "daltonize_protanopia")
        window.content_image = content

        window.intensity_slider.setValue(0)
        window.apply_style_transfer()
        simulation = daltonize(content, "protanopia", intensity=0.0)
        np.testing.assert_allclose(window.result_image, simulation, atol=1e-6)
        assert not np.allclose(window.result_image, content)

        window.intensity_slider.setValue(100)
        window.update_timer.stop()
        window.apply_style_transfer()
        corrected = daltonize(content, "protanopia", intensity=1.0)
        np.testing.assert_allclose(window.result_image, corrected, atol=1e-6)
        assert not np.allclose(window.result_image, simulation)


class TestGuiConfigIntegration:
    """Configuration values are applied at startup and persisted on close."""

    def test_applies_config_defaults(self, qt_app):
        from colorcast.gui import StyleTransferApp
        from colorcast.utils.config import ColorCastConfig

        cfg = ColorCastConfig(
            window_width=1234,
            window_height=777,
            preview_size=120,
            default_method="meanstd",
            default_intensity=0.4,
            slider_debounce_ms=75,
        )
        window = StyleTransferApp(cfg)

        assert window.transfer_method == "meanstd"
        assert window.method_combo.currentData() == "meanstd"
        assert window.intensity == pytest.approx(0.4)
        assert window.intensity_slider.value() == 40
        assert window.intensity_label.text() == "40%"
        assert window.width() == 1234
        assert window.height() == 777
        assert window.content_label.minimumWidth() == 120

        window.content_image = _sample_rgb(4, 4, seed=1)
        window.styled_image = _sample_rgb(4, 4, seed=2)
        window.update_intensity(40)
        assert window.update_timer.interval() == 75
        window.update_timer.stop()

    def test_unknown_default_method_falls_back_to_histogram(self, qt_app):
        from colorcast.gui import StyleTransferApp
        from colorcast.utils.config import ColorCastConfig

        window = StyleTransferApp(ColorCastConfig(default_method="not_a_method"))

        assert window.transfer_method == "histogram"
        assert window.method_combo.currentData() == "histogram"

    def test_close_saves_runtime_preferences(self, qt_app, tmp_path):
        from colorcast.gui import StyleTransferApp
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        cfg = ColorCastConfig(
            window_width=1100,
            window_height=720,
            default_method="meanstd",
            default_intensity=0.4,
            max_image_dimension=2048,
            last_content_dir="/content/dir",
            last_style_dir="/style/dir",
            output_format="jpg",
        )
        window = StyleTransferApp(cfg, config_path=config_path)
        _select_combo_method(window.method_combo, "lab_reinhard")
        window.intensity_slider.setValue(60)
        window.update_timer.stop()

        window.close()

        assert config_path.exists()
        saved = ColorCastConfig.load(config_path)
        assert saved.default_method == "lab_reinhard"
        assert saved.default_intensity == pytest.approx(0.6)
        assert saved.max_image_dimension == 2048
        assert saved.last_content_dir == "/content/dir"
        assert saved.last_style_dir == "/style/dir"
        assert saved.output_format == "jpg"
        assert saved.window_width == window.width()
        assert saved.window_height == window.height()


class TestImageLoadingConfig:
    """Image dialogs use saved directories and forward max_dimension."""

    def test_open_dialogs_start_in_last_used_directories(self, qt_app, tmp_path, monkeypatch):
        from PyQt5.QtWidgets import QFileDialog

        from colorcast.gui import StyleTransferApp
        from colorcast.utils.config import ColorCastConfig

        content_dir = tmp_path / "content"
        style_dir = tmp_path / "style"
        window = StyleTransferApp(
            ColorCastConfig(
                last_content_dir=str(content_dir),
                last_style_dir=str(style_dir),
            )
        )
        directories = []

        def fake_open(parent, caption, directory, file_filter):
            directories.append((caption, directory))
            return ("", "")

        monkeypatch.setattr(QFileDialog, "getOpenFileName", fake_open)

        window.load_content_image()
        window.load_style_image()

        assert directories == [
            ("Open Content Image", str(content_dir)),
            ("Open Style Image", str(style_dir)),
        ]

    def test_loading_images_forwards_max_dimension_and_updates_directories(
        self, qt_app, tmp_path, monkeypatch
    ):
        from PyQt5.QtWidgets import QFileDialog

        from colorcast.gui import StyleTransferApp
        from colorcast.utils.config import ColorCastConfig

        content_dir = tmp_path / "content"
        style_dir = tmp_path / "style"
        content_dir.mkdir()
        style_dir.mkdir()
        content_path = content_dir / "content.png"
        style_path = style_dir / "style.png"
        _write_test_image(content_path, seed=1, height=16, width=16)
        _write_test_image(style_path, seed=2, height=16, width=16)

        cfg = ColorCastConfig(max_image_dimension=4)
        window = StyleTransferApp(cfg)
        responses = iter([(str(content_path), ""), (str(style_path), "")])
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: next(responses))

        window.load_content_image()
        window.load_style_image()

        assert window.content_image.shape[:2] == (4, 4)
        assert window.style_image.shape[:2] == (4, 4)
        assert cfg.last_content_dir == str(content_dir.resolve())
        assert cfg.last_style_dir == str(style_dir.resolve())

    def test_default_max_dimension_does_not_cap_image_size(self, qt_app, tmp_path, monkeypatch):
        from PyQt5.QtWidgets import QFileDialog

        from colorcast.gui import StyleTransferApp

        image_path = tmp_path / "content.png"
        _write_test_image(image_path, seed=3, height=16, width=16)
        window = StyleTransferApp()
        monkeypatch.setattr(
            QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(image_path), "")
        )

        window.load_content_image()

        assert window.content_image.shape[:2] == (16, 16)


class TestSaveResultConfig:
    """save_result uses the configured output format for defaults and extensions."""

    @pytest.mark.parametrize(
        ("output_format", "expected_name", "expected_filter_prefix", "expected_suffix"),
        [
            ("jpg", "Untitled.jpg", "JPEG Files", ".jpg"),
            ("webp", "Untitled.png", "PNG Files", ".png"),
        ],
    )
    def test_save_result_uses_config_output_format(
        self,
        qt_app,
        tmp_path,
        monkeypatch,
        output_format,
        expected_name,
        expected_filter_prefix,
        expected_suffix,
    ):
        from PyQt5.QtWidgets import QFileDialog, QMessageBox

        import colorcast.gui as gui_module
        from colorcast.gui import StyleTransferApp
        from colorcast.utils.config import ColorCastConfig

        window = StyleTransferApp(ColorCastConfig(output_format=output_format))
        window.result_image = _sample_rgb(4, 4, seed=5)
        captured = {}

        def fake_save_dialog(parent, caption, default_name, file_types, options=None):
            captured["default_name"] = default_name
            captured["file_types"] = file_types
            return (str(tmp_path / "result"), file_types.split(";;")[0])

        monkeypatch.setattr(QFileDialog, "getSaveFileName", fake_save_dialog)
        saved = []
        monkeypatch.setattr(gui_module, "save_image", lambda img, path: saved.append((img, path)))
        monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)

        window.save_result()

        assert captured["default_name"] == expected_name
        assert captured["file_types"].split(";;")[0].startswith(expected_filter_prefix)
        assert len(saved) == 1
        assert saved[0][1] == str(tmp_path / f"result{expected_suffix}")


class TestMainConfigLoading:
    """main loads configuration and falls back to defaults gracefully."""

    def test_main_passes_loaded_config_and_path_to_window(self, monkeypatch, tmp_path):
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        ColorCastConfig(
            default_method="meanstd",
            default_intensity=0.5,
            output_format="jpg",
            last_content_dir="/content",
        ).save(config_path)

        captured = _run_main_with_captured_window(monkeypatch, config_path)

        config = captured["config"]
        assert config.default_method == "meanstd"
        assert config.default_intensity == pytest.approx(0.5)
        assert config.output_format == "jpg"
        assert config.last_content_dir == "/content"
        assert captured["config_path"] == config_path
        assert config_path.exists()
        assert not (tmp_path / "config.json.invalid").exists()

    def test_main_uses_defaults_when_config_missing(self, monkeypatch, tmp_path):
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "missing.json"

        captured = _run_main_with_captured_window(monkeypatch, config_path)

        assert captured["config"] == ColorCastConfig()
        assert captured["config_path"] == config_path
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        "content",
        [
            "{not valid json",
            json.dumps({"window_width": "wide"}),
            json.dumps({"max_image_dimension": 0}),
        ],
    )
    def test_main_uses_defaults_when_config_invalid(self, monkeypatch, tmp_path, content):
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        config_path.write_text(content, encoding="utf-8")
        backup_path = tmp_path / "config.json.invalid"

        captured = _run_main_with_captured_window(monkeypatch, config_path)

        assert captured["config"] == ColorCastConfig()
        assert captured["config_path"] == config_path
        assert not config_path.exists()
        assert backup_path.read_text(encoding="utf-8") == content
        assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json.invalid"]

    def test_main_keeps_invalid_config_when_backup_fails(self, monkeypatch, tmp_path, caplog):
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        config_path.write_text("{not valid json", encoding="utf-8")

        def failing_replace(self, _target):
            raise OSError("backup blocked")

        monkeypatch.setattr(Path, "replace", failing_replace)

        with caplog.at_level(logging.WARNING, logger="colorcast.gui"):
            captured = _run_main_with_captured_window(monkeypatch, config_path)

        assert captured["config"] == ColorCastConfig()
        assert config_path.exists()
        assert not (tmp_path / "config.json.invalid").exists()
        messages = [record.getMessage() for record in caplog.records]
        assert any("config.json.invalid" in message for message in messages)


class TestCompareMethodsFailureReporting:
    """CompareMethodsDialog reports failed methods and logs their tracebacks."""

    def test_failed_methods_are_reported_and_logged(self, qt_app, monkeypatch, caplog):
        from PyQt5.QtWidgets import QLabel

        import colorcast.gui as gui_module
        from colorcast.gui import CompareMethodsDialog
        from colorcast.processing.registry import registry

        failing = {
            "histogram": "histogram exploded",
            "meanstd": "meanstd exploded",
        }

        def make_failure(message: str):
            def fail_transfer(self, source, reference, **kwargs):
                raise RuntimeError(message)

            return fail_transfer

        for method_id, message in failing.items():
            method_type = type(registry.get_method(method_id))
            monkeypatch.setattr(method_type, "transfer", make_failure(message))

        def run_now(target, *, on_done=None):
            target()
            if on_done is not None:
                on_done()

        monkeypatch.setattr(gui_module, "_run_in_thread", run_now)

        content = _sample_rgb(16, 16, seed=6)
        style = _sample_rgb(16, 16, seed=7)
        with caplog.at_level(logging.WARNING, logger="colorcast.gui"):
            dialog = CompareMethodsDialog(content, style)

        labels = dialog.findChildren(QLabel)
        texts = [label.text() for label in labels]
        total = sum(
            1
            for method_id in registry.list_methods()
            if registry.get_method(method_id).requires_reference
        )
        for method_id, message in failing.items():
            assert any(
                label.text() == f"Failed: {message}" and label.toolTip() == message
                for label in labels
            )
            failure_message = f"missing failure details for {method_id}"
            assert any(f"{method_id}: {message}" in text for text in texts), failure_message
        assert any(
            f"Done: {total - len(failing)} of {total} methods completed." in text for text in texts
        )
        assert any(f"Failed {len(failing)}:" in text for text in texts)

        logged = [
            record
            for record in caplog.records
            if any(method_id in record.getMessage() for method_id in failing)
        ]
        assert len(logged) == len(failing)
        for record in logged:
            assert record.levelno >= logging.WARNING
            assert record.exc_info is not None
