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


def _capture_run_in_thread(monkeypatch):
    """Replace _run_in_thread with a manual runner and return captured calls."""
    import colorcast.gui as gui_module

    pending = []

    def fake_run(target, *, on_done=None):
        pending.append((target, on_done))

    monkeypatch.setattr(gui_module, "_run_in_thread", fake_run)
    return pending


def _complete_captured_call(pending, index):
    """Execute a captured target and its completion callback synchronously."""
    target, on_done = pending[index]
    target()
    if on_done is not None:
        on_done()


def _spy_show_image(monkeypatch, window):
    """Record show_image calls while still rendering each image."""
    shown = []
    original = window.show_image

    def spy(img_array, label):
        shown.append((img_array, label))
        original(img_array, label)

    monkeypatch.setattr(window, "show_image", spy)
    return shown


def _make_daltonize_window(qt_app):
    """Build a window with a completed Daltonize result for slider tests."""
    from colorcast.gui import StyleTransferApp
    from colorcast.utils.config import ColorCastConfig

    window = StyleTransferApp(
        ColorCastConfig(default_method="daltonize_protanopia", preview_size=4)
    )
    window.content_image = _sample_rgb(8, 8, seed=11)
    window.apply_style_transfer()
    return window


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


class TestAsyncIntensityTransfers:
    """Daltonize slider updates run off the GUI thread with staleness guards."""

    def test_daltonize_slider_schedules_async_instead_of_blocking(self, qt_app, monkeypatch):
        from colorcast.processing.registry import registry

        window = _make_daltonize_window(qt_app)
        pending = _capture_run_in_thread(monkeypatch)
        show_calls = _spy_show_image(monkeypatch, window)
        styled_before = window.styled_image
        result_before = window.result_image
        transfer_calls = []
        original_transfer = type(registry).transfer_cached

        def recording_transfer(self, method_id, source, reference, **kwargs):
            transfer_calls.append((method_id, kwargs))
            return original_transfer(self, method_id, source, reference, **kwargs)

        monkeypatch.setattr(type(registry), "transfer_cached", recording_transfer)

        window.update_intensity(50)
        window.update_timer.stop()
        window.apply_intensity_blend()

        assert len(pending) == 1
        assert window._intensity_worker_running is True
        assert window.styled_image is styled_before
        assert window.result_image is result_before
        assert transfer_calls == []
        assert show_calls == []

    def test_async_completion_updates_images_and_result_display(self, qt_app, monkeypatch):
        from colorcast.analysis.daltonization import daltonize

        window = _make_daltonize_window(qt_app)
        pending = _capture_run_in_thread(monkeypatch)
        show_calls = _spy_show_image(monkeypatch, window)

        window.update_intensity(50)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1

        _complete_captured_call(pending, 0)

        expected = daltonize(window.content_image, "protanopia", intensity=0.5)
        np.testing.assert_allclose(window.styled_image, expected, atol=1e-6)
        np.testing.assert_allclose(window.result_image, expected, atol=1e-6)
        assert window.styled_image is window.result_image
        assert len(show_calls) == 1
        assert show_calls[0][0] is window.result_image
        assert show_calls[0][1] is window.result_label
        assert not window.result_label.pixmap().isNull()
        assert window._intensity_worker_running is False

    def test_stale_completion_discarded_while_newer_request_applies(self, qt_app, monkeypatch):
        from colorcast.analysis.daltonization import daltonize

        window = _make_daltonize_window(qt_app)
        initial_styled = window.styled_image
        pending = _capture_run_in_thread(monkeypatch)
        show_calls = _spy_show_image(monkeypatch, window)

        window.update_intensity(20)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1

        window.update_intensity(80)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert window._intensity_pending is True
        assert len(pending) == 1

        _complete_captured_call(pending, 0)

        assert window.styled_image is initial_styled
        assert show_calls == []
        assert len(pending) == 2
        assert window._intensity_worker_running is True
        stale_result = daltonize(window.content_image, "protanopia", intensity=0.2)

        _complete_captured_call(pending, 1)

        expected = daltonize(window.content_image, "protanopia", intensity=0.8)
        np.testing.assert_allclose(window.result_image, expected, atol=1e-6)
        assert not np.allclose(window.result_image, stale_result)
        assert len(show_calls) == 1
        assert show_calls[0][0] is window.result_image
        assert window._intensity_pending is False
        assert window._intensity_worker_running is False

    def test_rapid_slider_changes_coalesce_to_one_follow_up(self, qt_app, monkeypatch):
        from colorcast.analysis.daltonization import daltonize

        window = _make_daltonize_window(qt_app)
        pending = _capture_run_in_thread(monkeypatch)

        window.update_intensity(10)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1

        for value in (30, 60, 90):
            window.update_intensity(value)
            window.update_timer.stop()
            window.apply_intensity_blend()
            assert len(pending) == 1
            assert window._intensity_pending is True

        _complete_captured_call(pending, 0)

        assert len(pending) == 2
        assert window._intensity_worker_running is True

        _complete_captured_call(pending, 1)

        expected = daltonize(window.content_image, "protanopia", intensity=0.9)
        np.testing.assert_allclose(window.result_image, expected, atol=1e-6)
        assert window._intensity_worker_running is False

    def test_pending_follow_up_stops_armed_timer_and_launches_once(self, qt_app, monkeypatch):
        window = _make_daltonize_window(qt_app)
        pending = _capture_run_in_thread(monkeypatch)

        window.update_intensity(20)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1
        assert window._intensity_worker_running is True

        window.update_intensity(80)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert window._intensity_pending is True
        assert len(pending) == 1

        window.update_timer.start(10_000)
        assert window.update_timer.isActive() is True

        _complete_captured_call(pending, 0)

        assert len(pending) == 2
        assert window.update_timer.isActive() is False
        assert window._intensity_pending is False
        assert window._intensity_worker_running is True

    def test_apply_style_transfer_stops_timer_and_discards_in_flight_worker(
        self, qt_app, monkeypatch
    ):
        from colorcast.analysis.daltonization import daltonize

        window = _make_daltonize_window(qt_app)
        pending = _capture_run_in_thread(monkeypatch)
        show_calls = _spy_show_image(monkeypatch, window)

        window.update_intensity(20)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1
        assert window._intensity_worker_running is True

        window.update_intensity(80)
        window.update_timer.start(10_000)
        assert window.update_timer.isActive() is True

        window.apply_style_transfer()

        assert window.update_timer.isActive() is False
        assert window._intensity_pending is False
        sync_styled = window.styled_image
        sync_result = window.result_image
        expected = daltonize(window.content_image, "protanopia", intensity=0.8)
        np.testing.assert_allclose(window.result_image, expected, atol=1e-6)
        assert len(show_calls) == 1
        assert len(pending) == 1

        _complete_captured_call(pending, 0)

        assert len(pending) == 1
        assert window.styled_image is sync_styled
        assert window.result_image is sync_result
        assert len(show_calls) == 1
        assert window._intensity_worker_running is False

    def test_worker_exception_shows_error_keeps_prior_images_and_recovers(
        self, qt_app, monkeypatch, caplog
    ):
        from PyQt5.QtWidgets import QMessageBox

        from colorcast.analysis.daltonization import daltonize
        from colorcast.processing.registry import registry

        window = _make_daltonize_window(qt_app)
        prior_styled = window.styled_image
        prior_result = window.result_image
        pending = _capture_run_in_thread(monkeypatch)
        critical_calls = []
        monkeypatch.setattr(
            QMessageBox,
            "critical",
            lambda parent, title, msg: critical_calls.append((title, msg)),
        )
        call_count = 0
        original_transfer = type(registry).transfer_cached

        def flaky_transfer(self, method_id, source, reference, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("boom")
            return original_transfer(self, method_id, source, reference, **kwargs)

        monkeypatch.setattr(type(registry), "transfer_cached", flaky_transfer)

        window.update_intensity(50)
        window.update_timer.stop()
        window.apply_intensity_blend()

        with caplog.at_level(logging.ERROR, logger="colorcast.gui"):
            _complete_captured_call(pending, 0)

        assert len(critical_calls) == 1
        assert critical_calls[0][0] == "Error"
        assert "Failed to apply style transfer: boom" in critical_calls[0][1]
        assert window.styled_image is prior_styled
        assert window.result_image is prior_result
        assert window._intensity_worker_running is False
        assert any(
            "Style transfer failed: boom" in record.getMessage() for record in caplog.records
        )

        window.update_intensity(60)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 2

        _complete_captured_call(pending, 1)

        expected = daltonize(window.content_image, "protanopia", intensity=0.6)
        np.testing.assert_allclose(window.result_image, expected, atol=1e-6)
        assert len(critical_calls) == 1

    def test_stale_worker_failure_logs_error_without_modal(self, qt_app, monkeypatch, caplog):
        from PyQt5.QtWidgets import QMessageBox

        from colorcast.processing.registry import registry

        window = _make_daltonize_window(qt_app)
        pending = _capture_run_in_thread(monkeypatch)
        critical_calls = []
        monkeypatch.setattr(
            QMessageBox,
            "critical",
            lambda parent, title, msg: critical_calls.append((title, msg)),
        )

        def failing_transfer(self, method_id, source, reference, **kwargs):
            raise RuntimeError("stale boom")

        monkeypatch.setattr(type(registry), "transfer_cached", failing_transfer)

        window.update_intensity(50)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1

        window.update_timer.start(10_000)
        assert window.update_timer.isActive() is True
        window.clear_images()
        assert window.update_timer.isActive() is False

        with caplog.at_level(logging.ERROR, logger="colorcast.gui"):
            _complete_captured_call(pending, 0)

        assert critical_calls == []
        assert any(
            record.levelno == logging.ERROR
            and "Style transfer failed: stale boom" in record.getMessage()
            for record in caplog.records
        )
        assert window._intensity_worker_running is False

    def test_thread_start_failure_resets_state_and_reports_error(self, qt_app, monkeypatch, caplog):
        from PyQt5.QtWidgets import QMessageBox

        import colorcast.gui as gui_module
        from colorcast.analysis.daltonization import daltonize

        window = _make_daltonize_window(qt_app)
        critical_calls = []
        monkeypatch.setattr(
            QMessageBox,
            "critical",
            lambda parent, title, msg: critical_calls.append((title, msg)),
        )
        live_before = set(gui_module._LIVE_WORKER_SIGNALS)
        start_attempts = []

        class FakeThread:
            def __init__(self, target=None, daemon=None):
                self._target = target
                self.daemon = daemon

            def start(self):
                start_attempts.append(self)
                if len(start_attempts) == 1:
                    raise RuntimeError("cannot start thread")
                self._target()

        monkeypatch.setattr(gui_module, "Thread", FakeThread)

        with caplog.at_level(logging.ERROR, logger="colorcast.gui"):
            window.update_intensity(50)
            window.update_timer.stop()
            window.apply_intensity_blend()

        assert len(start_attempts) == 1
        assert window._intensity_worker_running is False
        assert window._intensity_pending is False
        assert window.update_timer.isActive() is False
        assert set(gui_module._LIVE_WORKER_SIGNALS) == live_before
        assert len(critical_calls) == 1
        assert critical_calls[0][0] == "Error"
        assert "Failed to apply style transfer: cannot start thread" in critical_calls[0][1]
        assert any(
            "Style transfer failed: cannot start thread" in record.getMessage()
            for record in caplog.records
        )

        window.update_intensity(60)
        window.update_timer.stop()
        window.apply_intensity_blend()

        assert len(start_attempts) == 2
        qt_app.processEvents()
        assert window._intensity_worker_running is False
        assert set(gui_module._LIVE_WORKER_SIGNALS) == live_before
        expected = daltonize(window.content_image, "protanopia", intensity=0.6)
        np.testing.assert_allclose(window.result_image, expected, atol=1e-6)
        assert len(critical_calls) == 1

    @pytest.mark.parametrize("slider_value", [0, 100])
    def test_async_intensity_matches_synchronous_daltonize(self, qt_app, monkeypatch, slider_value):
        from colorcast.analysis.daltonization import daltonize

        window = _make_daltonize_window(qt_app)
        pending = _capture_run_in_thread(monkeypatch)

        window.update_intensity(slider_value)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1

        _complete_captured_call(pending, 0)

        async_styled = window.styled_image.copy()
        async_result = window.result_image.copy()
        window.apply_style_transfer()
        np.testing.assert_allclose(async_styled, window.styled_image, atol=1e-6)
        np.testing.assert_allclose(async_result, window.result_image, atol=1e-6)
        expected = daltonize(window.content_image, "protanopia", intensity=slider_value / 100.0)
        np.testing.assert_allclose(async_result, expected, atol=1e-6)

    def test_clear_images_invalidates_in_flight_completion(self, qt_app, monkeypatch):
        window = _make_daltonize_window(qt_app)
        show_calls = _spy_show_image(monkeypatch, window)
        pending = _capture_run_in_thread(monkeypatch)

        window.update_intensity(50)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1
        assert window._intensity_worker_running is True

        window.update_timer.start(10_000)
        assert window.update_timer.isActive() is True

        window.clear_images()

        assert window.content_image is None
        assert window.styled_image is None
        assert window.result_image is None
        assert window._intensity_worker_running is True
        assert window._intensity_pending is False
        assert window.update_timer.isActive() is False

        _complete_captured_call(pending, 0)

        assert show_calls == []
        assert window.styled_image is None
        assert window.result_image is None
        assert window.result_label.text() == "No image loaded"
        assert window._intensity_worker_running is False

    def test_method_switch_invalidates_in_flight_completion(self, qt_app, monkeypatch):
        from colorcast.processing.registry import registry

        window = _make_daltonize_window(qt_app)
        show_calls = _spy_show_image(monkeypatch, window)
        pending = _capture_run_in_thread(monkeypatch)

        window.update_intensity(50)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1
        assert window._intensity_worker_running is True

        window.update_timer.start(10_000)
        assert window.update_timer.isActive() is True

        _select_combo_method(window.method_combo, "simulate_protanopia")

        expected_switched = registry.transfer_cached(
            "simulate_protanopia", window.content_image, None
        )
        np.testing.assert_allclose(window.styled_image, expected_switched, atol=1e-6)
        assert window._intensity_pending is False
        assert window.update_timer.isActive() is False
        assert window._intensity_worker_running is True
        assert len(show_calls) == 1

        _complete_captured_call(pending, 0)

        np.testing.assert_allclose(window.styled_image, expected_switched, atol=1e-6)
        assert len(show_calls) == 1
        assert window._intensity_worker_running is False

    def test_load_image_file_invalidates_in_flight_completion(self, qt_app, monkeypatch, tmp_path):
        window = _make_daltonize_window(qt_app)
        show_calls = _spy_show_image(monkeypatch, window)
        pending = _capture_run_in_thread(monkeypatch)

        window.update_intensity(50)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1
        assert window._intensity_worker_running is True

        window.update_timer.start(10_000)
        assert window.update_timer.isActive() is True

        image_path = tmp_path / "replacement.png"
        _write_test_image(image_path, seed=21, height=12, width=12)
        window._load_image_file(str(image_path), "content", window.content_label)

        loaded_image = window.content_image
        assert loaded_image is not None
        assert loaded_image.shape[:2] == (12, 12)
        assert window.styled_image is None
        assert window.result_image is None
        assert window.result_label.text() == "No image loaded"
        assert window.update_timer.isActive() is False
        assert window._intensity_pending is False
        assert len(show_calls) == 1
        assert show_calls[0][1] is window.content_label

        _complete_captured_call(pending, 0)

        assert len(show_calls) == 1
        assert window.content_image is loaded_image
        assert window.styled_image is None
        assert window.result_image is None
        assert window.result_label.text() == "No image loaded"
        assert window._intensity_worker_running is False

    def test_close_event_invalidates_in_flight_completion_and_saves_config(
        self, qt_app, monkeypatch, tmp_path
    ):
        from PyQt5.QtWidgets import QMessageBox

        from colorcast.gui import StyleTransferApp
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        window = StyleTransferApp(
            ColorCastConfig(default_method="daltonize_protanopia", preview_size=4),
            config_path=config_path,
        )
        window.content_image = _sample_rgb(8, 8, seed=11)
        window.apply_style_transfer()
        show_calls = _spy_show_image(monkeypatch, window)
        pending = _capture_run_in_thread(monkeypatch)
        critical_calls = []
        monkeypatch.setattr(
            QMessageBox,
            "critical",
            lambda parent, title, msg: critical_calls.append((title, msg)),
        )

        window.update_intensity(50)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1
        assert window._intensity_worker_running is True
        prior_styled = window.styled_image
        prior_result = window.result_image

        window.update_timer.start(10_000)
        assert window.update_timer.isActive() is True
        window.close()

        assert window._closing is True
        assert window.update_timer.isActive() is False
        assert window._intensity_pending is False
        assert window._intensity_worker_running is True
        saved = ColorCastConfig.load(config_path)
        assert saved.default_intensity == pytest.approx(0.5)
        assert saved.default_method == "daltonize_protanopia"

        _complete_captured_call(pending, 0)

        assert show_calls == []
        assert critical_calls == []
        assert window.styled_image is prior_styled
        assert window.result_image is prior_result
        assert window._intensity_worker_running is False

    def test_close_discards_pending_follow_up_without_touching_widgets(
        self, qt_app, monkeypatch, tmp_path
    ):
        from PyQt5.QtWidgets import QMessageBox

        from colorcast.gui import StyleTransferApp
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        window = StyleTransferApp(
            ColorCastConfig(default_method="daltonize_protanopia", preview_size=4),
            config_path=config_path,
        )
        window.content_image = _sample_rgb(8, 8, seed=11)
        window.apply_style_transfer()
        show_calls = _spy_show_image(monkeypatch, window)
        pending = _capture_run_in_thread(monkeypatch)
        critical_calls = []
        monkeypatch.setattr(
            QMessageBox,
            "critical",
            lambda parent, title, msg: critical_calls.append((title, msg)),
        )

        window.update_intensity(30)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1
        window.update_intensity(70)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert window._intensity_pending is True
        prior_styled = window.styled_image
        prior_result = window.result_image

        window.update_timer.start(10_000)
        assert window.update_timer.isActive() is True
        window.close()

        assert window._closing is True
        assert window.update_timer.isActive() is False
        assert window._intensity_pending is False
        assert window._intensity_worker_running is True

        _complete_captured_call(pending, 0)

        assert len(pending) == 1
        assert show_calls == []
        assert critical_calls == []
        assert window.styled_image is prior_styled
        assert window.result_image is prior_result
        assert window._intensity_worker_running is False

    def test_show_after_close_resets_closing_and_allows_new_async_request(
        self, qt_app, monkeypatch, tmp_path
    ):
        from colorcast.gui import StyleTransferApp
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        window = StyleTransferApp(
            ColorCastConfig(default_method="daltonize_protanopia", preview_size=4),
            config_path=config_path,
        )
        window.content_image = _sample_rgb(8, 8, seed=11)
        window.apply_style_transfer()
        window.show()
        pending = _capture_run_in_thread(monkeypatch)

        window.update_intensity(30)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 1
        prior_styled = window.styled_image

        window.close()
        assert window._closing is True

        window.show()
        assert window._closing is False

        _complete_captured_call(pending, 0)
        assert window.styled_image is prior_styled
        assert window._intensity_worker_running is False

        window.update_intensity(60)
        window.update_timer.stop()
        window.apply_intensity_blend()
        assert len(pending) == 2
        assert window._intensity_worker_running is True
        assert window._intensity_pending is False

    def test_non_intensity_slider_uses_synchronous_blend(self, qt_app, monkeypatch):
        import colorcast.gui as gui_module
        from colorcast import blend_images
        from colorcast.gui import StyleTransferApp

        window = StyleTransferApp()
        window.content_image = _sample_rgb(8, 8, seed=12)
        window.style_image = _sample_rgb(8, 8, seed=13)
        window.apply_style_transfer()
        styled = window.styled_image
        assert styled is not None
        show_calls = _spy_show_image(monkeypatch, window)

        def fail_run_in_thread(target, *, on_done=None):
            raise AssertionError("blend methods must stay synchronous")

        monkeypatch.setattr(gui_module, "_run_in_thread", fail_run_in_thread)

        window.update_intensity(40)
        window.update_timer.stop()
        window.apply_intensity_blend()

        expected = blend_images(window.content_image, styled, 0.4)
        np.testing.assert_allclose(window.result_image, expected, atol=1e-6)
        assert window.styled_image is styled
        assert len(show_calls) == 1
        assert show_calls[0][0] is window.result_image
        assert show_calls[0][1] is window.result_label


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
        assert list(tmp_path.glob("config.json.invalid*")) == []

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
            json.dumps({"default_intensity": float("nan")}),
            json.dumps({"default_intensity": float("inf")}),
            json.dumps({"default_intensity": float("-inf")}),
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

    def test_main_preserves_existing_invalid_backup(self, monkeypatch, tmp_path):
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        existing_backup = tmp_path / "config.json.invalid"
        existing_backup.write_text("{older invalid config", encoding="utf-8")
        config_path.write_text("{new invalid config", encoding="utf-8")

        captured = _run_main_with_captured_window(monkeypatch, config_path)

        assert captured["config"] == ColorCastConfig()
        assert not config_path.exists()
        assert existing_backup.read_text(encoding="utf-8") == "{older invalid config"
        new_backup = tmp_path / "config.json.invalid.1"
        assert new_backup.read_text(encoding="utf-8") == "{new invalid config"
        assert sorted(path.name for path in tmp_path.glob("config.json.invalid*")) == [
            "config.json.invalid",
            "config.json.invalid.1",
        ]

    def test_main_repeated_invalid_configs_keep_distinct_backups(self, monkeypatch, tmp_path):
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        contents = ["{first invalid", "{second invalid", "{third invalid"]
        for content in contents:
            config_path.write_text(content, encoding="utf-8")
            captured = _run_main_with_captured_window(monkeypatch, config_path)
            assert captured["config"] == ColorCastConfig()
            assert not config_path.exists()

        backups = sorted(tmp_path.glob("config.json.invalid*"))
        assert [path.name for path in backups] == [
            "config.json.invalid",
            "config.json.invalid.1",
            "config.json.invalid.2",
        ]
        assert [path.read_text(encoding="utf-8") for path in backups] == contents

    def test_main_chooses_first_free_invalid_backup_suffix(self, monkeypatch, tmp_path):
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        (tmp_path / "config.json.invalid").write_text("{first backup", encoding="utf-8")
        (tmp_path / "config.json.invalid.2").write_text("{third backup", encoding="utf-8")
        config_path.write_text("{new invalid config", encoding="utf-8")

        captured = _run_main_with_captured_window(monkeypatch, config_path)

        assert captured["config"] == ColorCastConfig()
        assert not config_path.exists()
        assert (tmp_path / "config.json.invalid").read_text(encoding="utf-8") == "{first backup"
        assert (tmp_path / "config.json.invalid.1").read_text(encoding="utf-8") == (
            "{new invalid config"
        )
        assert (tmp_path / "config.json.invalid.2").read_text(encoding="utf-8") == ("{third backup")
        assert not (tmp_path / "config.json.invalid.3").exists()

    @pytest.mark.skipif(os.name != "posix", reason="symlinks require POSIX semantics")
    def test_main_treats_dangling_symlink_backup_as_occupied(self, monkeypatch, tmp_path):
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        symlink_backup = tmp_path / "config.json.invalid"
        symlink_backup.symlink_to(tmp_path / "missing-backup-target")
        config_path.write_text("{new invalid config", encoding="utf-8")

        captured = _run_main_with_captured_window(monkeypatch, config_path)

        assert captured["config"] == ColorCastConfig()
        assert symlink_backup.is_symlink()
        assert not symlink_backup.exists()
        assert (tmp_path / "config.json.invalid.1").read_text(encoding="utf-8") == (
            "{new invalid config"
        )

    def test_main_keeps_invalid_config_when_backup_fails(self, monkeypatch, tmp_path, caplog):
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        existing_backup = tmp_path / "config.json.invalid"
        existing_backup.write_text("{earlier invalid config", encoding="utf-8")
        config_path.write_text("{not valid json", encoding="utf-8")

        def failing_replace(self, _target):
            raise OSError("backup blocked")

        monkeypatch.setattr(Path, "replace", failing_replace)

        with caplog.at_level(logging.WARNING, logger="colorcast.gui"):
            captured = _run_main_with_captured_window(monkeypatch, config_path)

        assert captured["config"] == ColorCastConfig()
        assert config_path.read_text(encoding="utf-8") == "{not valid json"
        assert existing_backup.read_text(encoding="utf-8") == "{earlier invalid config"
        assert sorted(path.name for path in tmp_path.iterdir()) == [
            "config.json",
            "config.json.invalid",
        ]
        messages = [record.getMessage() for record in caplog.records]
        assert any("config.json.invalid.1" in message for message in messages)

    def test_load_config_handles_backup_selection_failure(self, monkeypatch, tmp_path, caplog):
        import colorcast.gui as gui_module
        from colorcast.utils.config import ColorCastConfig

        config_path = tmp_path / "config.json"
        invalid_content = json.dumps({"window_width": "wide"})
        config_path.write_text(invalid_content, encoding="utf-8")

        def failing_select(_path):
            raise PermissionError("backup selection denied")

        monkeypatch.setattr(gui_module, "_next_invalid_config_backup", failing_select)

        with caplog.at_level(logging.WARNING, logger="colorcast.gui"):
            config = gui_module._load_config(config_path)

        assert config == ColorCastConfig()
        assert config_path.read_text(encoding="utf-8") == invalid_content
        assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json"]
        warnings = [
            record.getMessage() for record in caplog.records if record.levelno == logging.WARNING
        ]
        assert any(
            "window_width: expected int" in message and "backup selection denied" in message
            for message in warnings
        )


class TestRunInThread:
    """The real worker launcher runs off-thread and completes on the GUI thread."""

    def test_worker_runs_off_thread_and_completion_runs_on_gui_thread(self, qt_app):
        import threading
        import time

        import colorcast.gui as gui_module

        gui_thread_id = threading.get_ident()
        live_before = set(gui_module._LIVE_WORKER_SIGNALS)
        target_thread_ids = []
        on_done_thread_ids = []

        def target():
            target_thread_ids.append(threading.get_ident())

        def on_done():
            on_done_thread_ids.append(threading.get_ident())

        gui_module._run_in_thread(target, on_done=on_done)

        deadline = time.monotonic() + 5.0
        while not on_done_thread_ids and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.005)

        assert target_thread_ids, "worker target did not run"
        assert target_thread_ids[0] != gui_thread_id
        assert on_done_thread_ids, "on_done did not run"
        assert on_done_thread_ids == [gui_thread_id]
        assert set(gui_module._LIVE_WORKER_SIGNALS) == live_before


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
