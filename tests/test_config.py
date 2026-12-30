"""Tests for ColorCastConfig configuration management."""

import concurrent.futures
import json
import os
import stat
from pathlib import Path
from unittest import mock

import pytest

from colorcast.utils.config import ColorCastConfig


class TestColorCastConfigDefaults:
    """Tests for default configuration values."""

    def test_default_window_width(self):
        cfg = ColorCastConfig()
        assert cfg.window_width == 1000

    def test_default_window_height(self):
        cfg = ColorCastConfig()
        assert cfg.window_height == 700

    def test_default_preview_size(self):
        cfg = ColorCastConfig()
        assert cfg.preview_size == 300

    def test_default_method(self):
        cfg = ColorCastConfig()
        assert cfg.default_method == "histogram"

    def test_default_intensity(self):
        cfg = ColorCastConfig()
        assert cfg.default_intensity == pytest.approx(0.85)

    def test_default_slider_debounce(self):
        cfg = ColorCastConfig()
        assert cfg.slider_debounce_ms == 50

    def test_default_max_image_dimension_matches_loader_contract(self):
        cfg = ColorCastConfig()
        assert cfg.max_image_dimension is None

    def test_default_output_format(self):
        cfg = ColorCastConfig()
        assert cfg.output_format == "png"

    def test_default_file_directories_are_empty(self):
        cfg = ColorCastConfig()
        assert cfg.last_content_dir == ""
        assert cfg.last_style_dir == ""

    def test_only_gui_wired_fields_are_public(self):
        from dataclasses import fields

        assert {field.name for field in fields(ColorCastConfig)} == {
            "window_width",
            "window_height",
            "preview_size",
            "default_method",
            "default_intensity",
            "slider_debounce_ms",
            "max_image_dimension",
            "last_content_dir",
            "last_style_dir",
            "output_format",
        }


class TestColorCastConfigPersistence:
    """Tests for save/load round-trip and validation."""

    def test_save_and_load_roundtrip(self, tmp_path: Path):
        cfg = ColorCastConfig(window_width=1920, default_method="meanstd")
        path = cfg.save(tmp_path / "config.json")
        loaded = ColorCastConfig.load(path)
        assert loaded.window_width == 1920
        assert loaded.default_method == "meanstd"
        assert loaded.window_height == 700  # unmodified default

    def test_save_creates_parent_directories(self, tmp_path: Path):
        cfg = ColorCastConfig()
        path = tmp_path / "deep" / "nested" / "config.json"
        cfg.save(path)
        assert path.exists()

    def test_load_ignores_unknown_keys(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_text(
            json.dumps({"window_width": 800, "nonexistent_field": "should_be_ignored"}),
            encoding="utf-8",
        )
        cfg = ColorCastConfig.load(path)
        assert cfg.window_width == 800

    def test_load_raises_on_bad_type(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_text(
            json.dumps({"window_width": "abc"}),
            encoding="utf-8",
        )
        with pytest.raises(TypeError, match="window_width"):
            ColorCastConfig.load(path)

    def test_load_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            ColorCastConfig.load(tmp_path / "nonexistent.json")

    def test_load_partial_overlay(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_text(
            json.dumps({"window_width": 1024, "output_format": "jpg"}),
            encoding="utf-8",
        )
        cfg = ColorCastConfig.load(path)
        assert cfg.window_width == 1024
        assert cfg.output_format == "jpg"
        assert cfg.window_height == 700  # default

    def test_get_config_path_returns_path(self):
        path = ColorCastConfig.get_config_path()
        assert isinstance(path, Path)
        assert path.name == "config.json"

    def test_save_returns_written_path(self, tmp_path: Path):
        cfg = ColorCastConfig()
        returned = cfg.save(tmp_path / "cfg.json")
        assert returned == tmp_path / "cfg.json"

    def test_load_malformed_json_raises(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            ColorCastConfig.load(path)

    def test_load_non_object_json_raises(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
        with pytest.raises(TypeError, match="JSON object"):
            ColorCastConfig.load(path)

    def test_roundtrip_preserves_field_types(self, tmp_path: Path):
        cfg = ColorCastConfig(
            default_intensity=0.5,
            max_image_dimension=2048,
            last_content_dir="/tmp/content",
            last_style_dir="/tmp/style",
            output_format="jpg",
        )
        path = cfg.save(tmp_path / "config.json")
        loaded = ColorCastConfig.load(path)
        assert loaded.default_intensity == pytest.approx(0.5)
        assert loaded.max_image_dimension == 2048
        assert loaded.last_content_dir == "/tmp/content"
        assert loaded.last_style_dir == "/tmp/style"
        assert loaded.output_format == "jpg"

    def test_load_accepts_null_for_optional_max_image_dimension(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"max_image_dimension": None}), encoding="utf-8")
        assert ColorCastConfig.load(path).max_image_dimension is None

    def test_load_accepts_max_image_dimension_above_named_constant(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"max_image_dimension": 12000}), encoding="utf-8")
        assert ColorCastConfig.load(path).max_image_dimension == 12000

    @pytest.mark.parametrize("value", [0, -1, -4096])
    def test_load_rejects_non_positive_max_image_dimension(self, tmp_path: Path, value):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"max_image_dimension": value}), encoding="utf-8")
        with pytest.raises(ValueError, match="max_image_dimension.*positive integer or None"):
            ColorCastConfig.load(path)

    @pytest.mark.parametrize("value", ["1024", 12.5, True, -1.0])
    def test_load_rejects_invalid_max_image_dimension_types(self, tmp_path: Path, value):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"max_image_dimension": value}), encoding="utf-8")
        with pytest.raises(TypeError, match="max_image_dimension"):
            ColorCastConfig.load(path)

    def test_load_accepts_integer_for_float_field(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"default_intensity": 1}), encoding="utf-8")
        loaded = ColorCastConfig.load(path)
        assert isinstance(loaded.default_intensity, float)
        assert loaded.default_intensity == pytest.approx(1.0)

    def test_load_rejects_overflowing_integer_default_intensity(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"default_intensity": 10**400}), encoding="utf-8")
        with pytest.raises(ValueError, match="default_intensity.*finite") as exc_info:
            ColorCastConfig.load(path)
        assert isinstance(exc_info.value.__cause__, OverflowError)

    def test_load_rejects_bool_for_float_field(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"default_intensity": True}), encoding="utf-8")
        with pytest.raises(TypeError, match="default_intensity"):
            ColorCastConfig.load(path)

    def test_load_rejects_bool_for_int_field(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"window_width": True}), encoding="utf-8")
        with pytest.raises(TypeError, match="window_width"):
            ColorCastConfig.load(path)

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_load_rejects_non_finite_default_intensity(self, tmp_path: Path, value):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"default_intensity": value}), encoding="utf-8")
        with pytest.raises(ValueError, match="default_intensity.*finite"):
            ColorCastConfig.load(path)

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_constructor_rejects_non_finite_default_intensity(self, value):
        with pytest.raises(ValueError, match="default_intensity.*finite"):
            ColorCastConfig(default_intensity=value)

    @pytest.mark.parametrize("value", [-1.0, 2.0])
    def test_load_accepts_finite_out_of_range_default_intensity(self, tmp_path: Path, value):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"default_intensity": value}), encoding="utf-8")
        loaded = ColorCastConfig.load(path)
        assert loaded.default_intensity == pytest.approx(value)

    def test_load_invalid_utf8_raises_unicode_decode_error(self, tmp_path: Path):
        path = tmp_path / "config.json"
        path.write_bytes(b"\xff\xfe")
        with pytest.raises(UnicodeDecodeError):
            ColorCastConfig.load(path)

    def test_save_replaces_target_via_sibling_temp_file(self, tmp_path: Path):
        """save() writes a sibling temp file and os.replace()s it over the target."""
        cfg = ColorCastConfig(window_width=800)
        path = tmp_path / "config.json"
        with mock.patch.object(os, "replace", wraps=os.replace) as mocked_replace:
            cfg.save(path)
        mocked_replace.assert_called_once()
        tmp_src, dst = mocked_replace.call_args.args
        assert Path(tmp_src).parent == tmp_path
        assert Path(dst) == path
        assert not Path(tmp_src).exists()  # moved onto the target
        assert not (tmp_path / "config.json.tmp").exists()

    def test_save_overwrites_existing_file(self, tmp_path: Path):
        path = tmp_path / "config.json"
        ColorCastConfig(window_width=800).save(path)
        ColorCastConfig(window_width=1024).save(path)
        assert ColorCastConfig.load(path).window_width == 1024

    def test_save_uses_unique_temp_file_per_call(self, tmp_path: Path):
        """Each save writes its own uniquely named sibling temp file."""
        path = tmp_path / "config.json"
        with mock.patch.object(os, "replace", wraps=os.replace) as mocked_replace:
            ColorCastConfig(window_width=800).save(path)
            ColorCastConfig(window_width=1024).save(path)
        tmp_names = [Path(call.args[0]).name for call in mocked_replace.call_args_list]
        assert len(tmp_names) == 2
        assert tmp_names[0] != tmp_names[1]
        assert list(tmp_path.glob("*.tmp")) == []
        assert ColorCastConfig.load(path).window_width == 1024

    def test_save_concurrent_calls_leave_valid_config(self, tmp_path: Path):
        """Concurrent saves to one target never fail or corrupt the file."""
        path = tmp_path / "config.json"
        widths = range(800, 832)

        def save_one(width: int) -> None:
            ColorCastConfig(window_width=width).save(path)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(save_one, widths))
        loaded = ColorCastConfig.load(path)  # parses: no torn writes
        assert loaded.window_width in widths
        assert list(tmp_path.glob("*.tmp")) == []

    @pytest.mark.skipif(os.name != "posix", reason="permission bits are POSIX-specific")
    def test_save_new_file_is_owner_only(self, tmp_path: Path):
        """A freshly saved configuration is readable only by its owner."""
        path = tmp_path / "config.json"
        ColorCastConfig().save(path)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    @pytest.mark.skipif(os.name != "posix", reason="permission bits are POSIX-specific")
    @pytest.mark.parametrize("mode", [0o600, 0o640, 0o644])
    def test_save_preserves_existing_permissions(self, tmp_path: Path, mode: int):
        """Overwriting a configuration keeps the existing file's mode."""
        path = tmp_path / "config.json"
        path.write_text("{}", encoding="utf-8")
        path.chmod(mode)
        ColorCastConfig().save(path)
        assert stat.S_IMODE(path.stat().st_mode) == mode
