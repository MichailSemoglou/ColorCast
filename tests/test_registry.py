"""Tests for the transfer-method plugin registry."""

import numpy as np
import pytest

from colorcast.processing.registry import (
    DALTONIZATION_SLIDER_LABEL,
    TransferMethod,
    TransferMethodRegistry,
    registry,
)


class DummyMethod(TransferMethod):
    """Minimal concrete method used to exercise ABC defaults."""

    @property
    def name(self) -> str:
        return "Dummy"

    @property
    def id(self) -> str:
        return "dummy"

    def transfer(self, source, reference, **kwargs):
        return source


@pytest.fixture
def rng():
    """Return a seeded random generator for reproducible image data."""
    return np.random.default_rng(2027)


class TestRequiresReference:
    """Reference-image metadata on registered methods."""

    def test_default_is_true(self):
        """The ABC default requires a reference image."""
        assert DummyMethod().requires_reference is True

    def test_only_reference_free_methods_skip_reference(self):
        """Exactly the simulate_* and daltonize_* methods declare
        requires_reference=False."""
        reference_free = ("simulate_", "daltonize_")
        for method_id in registry.list_methods():
            method = registry.get_method(method_id)
            expected = not method_id.startswith(reference_free)
            message = f"unexpected requires_reference for {method_id}"
            assert method.requires_reference is expected, message

    def test_simulator_accepts_none_reference(self, rng):
        """Simulator methods run with reference=None."""
        img = rng.random((8, 8, 3), dtype=np.float32)

        result = registry.get_method("simulate_protanopia").transfer(img, None)

        assert result.shape == img.shape
        assert result.dtype == np.float32

    def test_transfer_method_rejects_none_reference(self, rng):
        """Reference-requiring methods fail loudly on reference=None."""
        img = rng.random((8, 8, 3), dtype=np.float32)

        with pytest.raises(ValueError, match="requires a reference image"):
            registry.get_method("histogram").transfer(img, None)


class TestParameterMetadata:
    """Parameter metadata used to decide which CLI options are forwarded."""

    def test_default_parameters_empty(self):
        """The ABC default declares no configurable parameters."""
        assert DummyMethod().parameters == {}

    def test_daltonizers_declare_intensity_parameter(self):
        """Daltonizers expose an intensity parameter over the unit interval."""
        for deficiency in ("protanopia", "deuteranopia", "tritanopia"):
            meta = registry.get_method(f"daltonize_{deficiency}").parameters["intensity"]
            assert meta["default"] == 1.0
            assert meta["min"] == 0.0
            assert meta["max"] == 1.0
            assert meta["type"] is float

    def test_simulators_do_not_declare_intensity(self):
        """Simulators use the CLI blend fallback instead of an intensity kwarg."""
        for method_id in registry.list_methods():
            if method_id.startswith("simulate_"):
                assert "intensity" not in registry.get_method(method_id).parameters

    def test_lab_method_declares_alpha_parameter(self):
        """The Lab method exposes its alpha blending strength."""
        meta = registry.get_method("lab_reinhard").parameters["alpha"]
        assert meta["default"] == 1.0
        assert meta["min"] == 0.0
        assert meta["max"] == 1.0
        assert meta["type"] is float


class TestDaltonizerMethods:
    """Daltonization correction methods registered alongside the simulators."""

    def test_all_daltonizers_registered(self):
        """All three daltonize_* methods are registered."""
        for deficiency in ("protanopia", "deuteranopia", "tritanopia"):
            assert f"daltonize_{deficiency}" in registry.list_methods()

    def test_daltonizer_accepts_none_reference(self, rng):
        """Daltonizer methods run with reference=None."""
        img = rng.random((8, 8, 3), dtype=np.float32)

        result = registry.get_method("daltonize_deuteranopia").transfer(img, None)

        assert result.shape == img.shape
        assert result.dtype == np.float32
        assert np.all(result >= 0) and np.all(result <= 1)

    def test_daltonizer_intensity_changes_correction(self, rng):
        """The declared intensity parameter controls correction strength."""
        img = rng.random((8, 8, 3), dtype=np.float32)
        method = registry.get_method("daltonize_deuteranopia")

        full = method.transfer(img, None, intensity=1.0)
        half = method.transfer(img, None, intensity=0.5)
        zero = method.transfer(img, None, intensity=0.0)

        assert not np.allclose(full, half)
        assert not np.allclose(full, zero)
        assert np.all(full >= 0) and np.all(full <= 1)


class TestSliderLabel:
    """Slider-label metadata driving the GUI intensity control."""

    def test_default_is_style_intensity(self):
        """The ABC default labels the slider as style intensity."""
        assert DummyMethod().slider_label == "Style Intensity:"

    def test_simulators_declare_severity_label(self):
        """Simulator methods label the slider as severity."""
        for method_id in registry.list_methods():
            if method_id.startswith("simulate_"):
                assert registry.get_method(method_id).slider_label == (
                    "Severity (0%=normal, 100%=full):"
                )

    def test_daltonizers_declare_correction_label(self):
        """Daltonizer methods label the slider as correction intensity."""
        assert DALTONIZATION_SLIDER_LABEL == (
            "Correction Intensity (0%=uncorrected simulated baseline, 100%=fully corrected):"
        )
        for method_id in registry.list_methods():
            if method_id.startswith("daltonize_"):
                assert registry.get_method(method_id).slider_label == DALTONIZATION_SLIDER_LABEL


class TestRegister:
    """Registration behavior on TransferMethodRegistry."""

    def test_duplicate_id_raises(self):
        """Registering the same method id twice raises ValueError."""
        local_registry = TransferMethodRegistry()
        local_registry.register(DummyMethod)

        with pytest.raises(ValueError, match="already registered"):
            local_registry.register(DummyMethod)

    def test_register_returns_class_for_decorator_use(self):
        """register returns the class so it can be used as a decorator."""
        local_registry = TransferMethodRegistry()

        assert local_registry.register(DummyMethod) is DummyMethod
        assert local_registry.get_method("dummy").name == "Dummy"
