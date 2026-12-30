"""Tests for the command-line interface functions.

These tests exercise the CLI functions directly (parse_args, cmd_transfer,
cmd_batch, cmd_list_methods, cmd_info, main) rather than through subprocess.
"""

import argparse
import pathlib
import sys
from unittest import mock

import numpy as np
import pytest

from colorcast.__main__ import (
    cmd_batch,
    cmd_info,
    cmd_list_methods,
    cmd_transfer,
    main,
    parse_args,
)
from colorcast.processing.blending import blend_images
from colorcast.processing.image_loader import ALLOWED_IMAGE_EXTENSIONS, load_image
from colorcast.processing.registry import registry


@pytest.fixture
def rng():
    """Return a seeded random generator for reproducible image data."""
    return np.random.default_rng(2027)


def _write_image(path: pathlib.Path, array: np.ndarray) -> None:
    """Write a float array in [0, 1] to disk as a uint8 image."""
    import imageio.v3 as iio

    iio.imwrite(str(path), np.round(np.clip(array, 0, 1) * 255).astype(np.uint8))


def _make_args(**overrides):
    """Build an argparse.Namespace with sensible defaults."""
    defaults = {
        "command": "transfer",
        "content": pathlib.Path("fake_content.jpg"),
        "style": pathlib.Path("fake_style.jpg"),
        "output": pathlib.Path("fake_output.jpg"),
        "method": "histogram",
        "intensity": 1.0,
        "alpha": 1.0,
        "shadow_threshold": 0.3,
        "highlight_threshold": 0.7,
        "content_dir": pathlib.Path("fake_content_dir"),
        "workers": 4,
        "pattern": None,
        "version": False,
        "image": pathlib.Path("fake_image.jpg"),
        "appearance": "cielab",
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestParseArgs:
    """Tests for CLI argument parsing."""

    def test_transfer_command(self):
        argv = ["colorcast", "transfer", "content.jpg", "style.jpg", "-o", "output.jpg"]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
            assert args.command == "transfer"
            assert args.method == "histogram"
            assert args.intensity == 1.0
            assert args.alpha == 1.0

    def test_transfer_command_with_method(self):
        argv = [
            "colorcast",
            "transfer",
            "content.jpg",
            "style.jpg",
            "-o",
            "output.jpg",
            "-m",
            "meanstd",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
            assert args.command == "transfer"
            assert args.method == "meanstd"

    def test_batch_command(self):
        argv = ["colorcast", "batch", "content_dir", "style.jpg", "-o", "output_dir"]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
            assert args.command == "batch"

    def test_list_methods_command(self):
        argv = ["colorcast", "list-methods"]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
            assert args.command == "list-methods"

    def test_info_command(self):
        argv = ["colorcast", "info"]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
            assert args.command == "info"

    def test_info_command_version(self):
        argv = ["colorcast", "info", "--version"]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
            assert args.command == "info"
            assert args.version is True

    def test_transfer_alpha_option(self):
        argv = [
            "colorcast",
            "transfer",
            "content.jpg",
            "style.jpg",
            "-o",
            "output.jpg",
            "--alpha",
            "0.4",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
        assert args.alpha == pytest.approx(0.4)

    def test_batch_pattern_defaults_to_none(self):
        argv = ["colorcast", "batch", "content_dir", "-o", "output_dir"]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
        assert args.command == "batch"
        assert args.pattern is None

    @pytest.mark.parametrize("command", ["transfer", "batch"])
    def test_style_help_mentions_reference_free_methods(self, command, capsys):
        argv = ["colorcast", command, "--help"]
        with mock.patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc_info:
            parse_args()
        assert exc_info.value.code == 0
        help_text = capsys.readouterr().out
        assert "simulate_*" in help_text
        assert "daltonize_*" in help_text


class TestCmdTransfer:
    """Tests for the transfer command handler."""

    def test_transfer_with_simulator_requires_no_style(self, tmp_path, rng):
        source = rng.random((50, 50, 3), dtype=np.float32)
        content_path = tmp_path / "content.jpg"
        output_path = tmp_path / "output.png"

        import imageio.v3 as iio

        iio.imwrite(str(content_path), (source * 255).astype(np.uint8))

        args = _make_args(
            command="transfer",
            content=content_path,
            style=None,
            output=output_path,
            method="simulate_protanopia",
            intensity=1.0,
        )
        cmd_transfer(args)
        assert output_path.exists()

    def test_transfer_with_style(self, tmp_path, rng):
        source = rng.random((50, 50, 3), dtype=np.float32)
        reference = rng.random((50, 50, 3), dtype=np.float32)
        content_path = tmp_path / "content.jpg"
        style_path = tmp_path / "style.jpg"
        output_path = tmp_path / "output.png"

        import imageio.v3 as iio

        iio.imwrite(str(content_path), (source * 255).astype(np.uint8))
        iio.imwrite(str(style_path), (reference * 255).astype(np.uint8))

        args = _make_args(
            command="transfer",
            content=content_path,
            style=style_path,
            output=output_path,
            method="histogram",
            intensity=1.0,
        )
        cmd_transfer(args)
        assert output_path.exists()

    def test_transfer_with_intensity_blend(self, tmp_path, rng):
        content = rng.random((24, 24, 3), dtype=np.float32)
        reference = rng.random((24, 24, 3), dtype=np.float32)
        content_path = tmp_path / "content.png"
        style_path = tmp_path / "style.png"
        output_path = tmp_path / "output.png"

        _write_image(content_path, content)
        _write_image(style_path, reference)

        args = _make_args(
            command="transfer",
            content=content_path,
            style=style_path,
            output=output_path,
            method="histogram",
            intensity=0.5,
        )
        cmd_transfer(args)

        loaded_content = load_image(str(content_path))
        loaded_style = load_image(str(style_path))
        full = registry.get_method("histogram").transfer(loaded_content, loaded_style)
        expected = blend_images(loaded_content, full, 0.5)
        saved = load_image(str(output_path))

        assert not np.allclose(saved, full, atol=2 / 255)
        assert not np.allclose(saved, loaded_content, atol=2 / 255)
        np.testing.assert_allclose(saved, expected, atol=2 / 255)

    def test_transfer_missing_style_for_style_method_raises(self, tmp_path, rng):
        source = rng.random((50, 50, 3), dtype=np.float32)
        content_path = tmp_path / "content.jpg"
        output_path = tmp_path / "output.png"

        import imageio.v3 as iio

        iio.imwrite(str(content_path), (source * 255).astype(np.uint8))

        args = _make_args(
            command="transfer",
            content=content_path,
            style=None,
            output=output_path,
            method="histogram",
        )
        with pytest.raises(ValueError, match="requires a style image"):
            cmd_transfer(args)

    def test_transfer_creates_output_parent_dirs(self, tmp_path, rng):
        source = rng.random((50, 50, 3), dtype=np.float32)
        reference = rng.random((50, 50, 3), dtype=np.float32)
        content_path = tmp_path / "content.jpg"
        style_path = tmp_path / "style.jpg"
        output_path = tmp_path / "subdir" / "nested" / "output.png"

        import imageio.v3 as iio

        iio.imwrite(str(content_path), (source * 255).astype(np.uint8))
        iio.imwrite(str(style_path), (reference * 255).astype(np.uint8))

        args = _make_args(
            command="transfer",
            content=content_path,
            style=style_path,
            output=output_path,
            method="histogram",
            intensity=1.0,
        )
        cmd_transfer(args)
        assert output_path.exists()

    def test_transfer_forwards_intensity_to_declaring_method(self, tmp_path, rng):
        content = rng.random((16, 16, 3), dtype=np.float32)
        content_path = tmp_path / "content.png"
        output_path = tmp_path / "output.png"
        _write_image(content_path, content)

        args = _make_args(
            command="transfer",
            content=content_path,
            style=None,
            output=output_path,
            method="daltonize_deuteranopia",
            intensity=0.5,
        )
        cmd_transfer(args)

        loaded = load_image(str(content_path))
        method = registry.get_method("daltonize_deuteranopia")
        expected = method.transfer(loaded, None, intensity=0.5)
        fallback = blend_images(loaded, method.transfer(loaded, None), 0.5)
        saved = load_image(str(output_path))

        np.testing.assert_allclose(saved, expected, atol=2 / 255)
        assert not np.allclose(saved, fallback, atol=2 / 255)

    def test_transfer_simulator_uses_blend_fallback_for_intensity(self, tmp_path, rng):
        content = rng.random((16, 16, 3), dtype=np.float32)
        content_path = tmp_path / "content.png"
        output_path = tmp_path / "output.png"
        _write_image(content_path, content)

        args = _make_args(
            command="transfer",
            content=content_path,
            style=None,
            output=output_path,
            method="simulate_protanopia",
            intensity=0.5,
        )
        cmd_transfer(args)

        loaded = load_image(str(content_path))
        full = registry.get_method("simulate_protanopia").transfer(loaded, None)
        expected = blend_images(loaded, full, 0.5)
        saved = load_image(str(output_path))

        np.testing.assert_allclose(saved, expected, atol=2 / 255)
        assert not np.allclose(saved, full, atol=2 / 255)
        assert not np.allclose(saved, loaded, atol=2 / 255)

    def test_transfer_forwards_alpha_to_declaring_method(self, tmp_path, rng):
        content = rng.random((16, 16, 3), dtype=np.float32)
        reference = rng.random((16, 16, 3), dtype=np.float32)
        content_path = tmp_path / "content.png"
        style_path = tmp_path / "style.png"
        output_path = tmp_path / "output.png"
        _write_image(content_path, content)
        _write_image(style_path, reference)

        args = _make_args(
            command="transfer",
            content=content_path,
            style=style_path,
            output=output_path,
            method="lab_reinhard",
            alpha=0.5,
        )
        cmd_transfer(args)

        loaded_content = load_image(str(content_path))
        loaded_style = load_image(str(style_path))
        method = registry.get_method("lab_reinhard")
        expected = method.transfer(loaded_content, loaded_style, alpha=0.5)
        default = method.transfer(loaded_content, loaded_style, alpha=1.0)
        saved = load_image(str(output_path))

        np.testing.assert_allclose(saved, expected, atol=2 / 255)
        assert not np.allclose(saved, default, atol=2 / 255)

    def test_transfer_supports_legacy_namespace_without_alpha(self, tmp_path, rng):
        content = rng.random((16, 16, 3), dtype=np.float32)
        reference = rng.random((16, 16, 3), dtype=np.float32)
        content_path = tmp_path / "content.png"
        style_path = tmp_path / "style.png"
        output_path = tmp_path / "output.png"
        _write_image(content_path, content)
        _write_image(style_path, reference)

        args = _make_args(
            command="transfer",
            content=content_path,
            style=style_path,
            output=output_path,
            method="histogram",
        )
        delattr(args, "alpha")
        delattr(args, "intensity")
        cmd_transfer(args)

        loaded_content = load_image(str(content_path))
        loaded_style = load_image(str(style_path))
        expected = registry.get_method("histogram").transfer(loaded_content, loaded_style)
        saved = load_image(str(output_path))

        np.testing.assert_allclose(saved, expected, atol=2 / 255)


class TestCmdBatch:
    """Tests for the batch command handler."""

    def _run_batch(self, args):
        fake_processor = mock.MagicMock()
        fake_processor.failed_files = []
        fake_processor.process_directory.return_value = []
        with mock.patch("colorcast.__main__.BatchProcessor", return_value=fake_processor):
            cmd_batch(args)
        return fake_processor.process_directory.call_args

    def test_pattern_omitted_when_none(self, tmp_path):
        args = _make_args(
            command="batch",
            content_dir=tmp_path,
            style=None,
            output=tmp_path / "out",
            method="simulate_protanopia",
            pattern=None,
        )
        call = self._run_batch(args)
        assert "pattern" not in call.kwargs
        assert call.kwargs["content_dir"] == tmp_path
        assert call.kwargs["style_image"] is None
        assert call.kwargs["output_dir"] == tmp_path / "out"

    def test_pattern_forwarded_when_supplied(self, tmp_path):
        args = _make_args(
            command="batch",
            content_dir=tmp_path,
            style=None,
            output=tmp_path / "out",
            method="simulate_protanopia",
            pattern="*.png",
        )
        call = self._run_batch(args)
        assert call.kwargs["pattern"] == "*.png"

    def test_pattern_omitted_for_legacy_namespace(self, tmp_path):
        args = _make_args(
            command="batch",
            content_dir=tmp_path,
            style=None,
            output=tmp_path / "out",
            method="simulate_protanopia",
        )
        delattr(args, "pattern")
        call = self._run_batch(args)
        assert "pattern" not in call.kwargs


class TestCmdListMethods:
    """Tests for the list-methods command."""

    def test_list_methods_runs(self, capsys):
        cmd_list_methods()
        captured = capsys.readouterr()
        assert "Available transfer methods" in captured.out
        assert "histogram" in captured.out


class TestCmdInfo:
    """Tests for the info command."""

    def test_info_version(self, capsys):
        args = argparse.Namespace(version=True)
        cmd_info(args)
        captured = capsys.readouterr()
        assert "Version:" in captured.out

    def test_info_full(self, capsys):
        args = argparse.Namespace(version=False)
        cmd_info(args)
        captured = capsys.readouterr()
        assert "ColorCast" in captured.out
        for ext in ALLOWED_IMAGE_EXTENSIONS:
            assert ext in captured.out


class TestMain:
    """Tests for the CLI main entry point."""

    def test_main_no_command_exits(self):
        argv = ["colorcast"]
        with mock.patch.object(sys, "argv", argv):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 1

    def test_main_info_command(self, capsys):
        argv = ["colorcast", "info", "--version"]
        with mock.patch.object(sys, "argv", argv):
            main()
        captured = capsys.readouterr()
        assert "Version:" in captured.out

    def test_main_list_methods_command(self, capsys):
        argv = ["colorcast", "list-methods"]
        with mock.patch.object(sys, "argv", argv):
            main()
        captured = capsys.readouterr()
        assert "Available transfer methods" in captured.out

    def test_main_unknown_command_exits(self):
        argv = ["colorcast", "bogus-command"]
        with mock.patch.object(sys, "argv", argv), pytest.raises(SystemExit):
            main()

    def test_main_transfer_simulate(self, tmp_path, rng, capsys):
        source = rng.random((50, 50, 3), dtype=np.float32)
        content_path = tmp_path / "content.png"
        output_path = tmp_path / "output.png"
        _write_image(content_path, source)

        argv = [
            "colorcast",
            "transfer",
            str(content_path),
            "-o",
            str(output_path),
            "-m",
            "simulate_protanopia",
        ]
        with mock.patch.object(sys, "argv", argv):
            main()

        loaded = load_image(str(content_path))
        expected = registry.get_method("simulate_protanopia").transfer(loaded, None)
        saved = load_image(str(output_path))
        assert output_path.exists()
        np.testing.assert_allclose(saved, expected, atol=2 / 255)

    def test_main_transfer_selective_shadows_high_threshold(self, tmp_path, rng):
        """A single-band shadows threshold above the default highlight succeeds."""
        source = rng.random((32, 32, 3), dtype=np.float32)
        reference = rng.random((32, 32, 3), dtype=np.float32)
        content_path = tmp_path / "content.png"
        style_path = tmp_path / "style.png"
        output_path = tmp_path / "output.png"
        _write_image(content_path, source)
        _write_image(style_path, reference)

        argv = [
            "colorcast",
            "transfer",
            str(content_path),
            str(style_path),
            "-o",
            str(output_path),
            "-m",
            "selective_shadows",
            "--shadow-threshold",
            "0.8",
        ]
        with mock.patch.object(sys, "argv", argv):
            main()

        loaded_content = load_image(str(content_path))
        loaded_style = load_image(str(style_path))
        expected = registry.get_method("selective_shadows").transfer(
            loaded_content, loaded_style, shadow_threshold=0.8
        )
        saved = load_image(str(output_path))
        assert output_path.exists()
        np.testing.assert_allclose(saved, expected, atol=2 / 255)


class TestArgValidation:
    """Tests for argparse-level validation of numeric options."""

    @pytest.mark.parametrize("value", ["1.5", "-0.1", "nan"])
    def test_shadow_threshold_out_of_range_rejected(self, value):
        argv = [
            "colorcast",
            "transfer",
            "content.jpg",
            "style.jpg",
            "-o",
            "out.jpg",
            "--shadow-threshold",
            value,
        ]
        with mock.patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc_info:
            parse_args()
        assert exc_info.value.code == 2

    def test_highlight_threshold_out_of_range_rejected(self):
        argv = [
            "colorcast",
            "transfer",
            "content.jpg",
            "style.jpg",
            "-o",
            "out.jpg",
            "--highlight-threshold",
            "2.0",
        ]
        with mock.patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc_info:
            parse_args()
        assert exc_info.value.code == 2

    @pytest.mark.parametrize("value", ["1.5", "-0.1", "nan"])
    def test_alpha_out_of_range_rejected(self, value):
        argv = [
            "colorcast",
            "transfer",
            "content.jpg",
            "style.jpg",
            "-o",
            "out.jpg",
            "--alpha",
            value,
        ]
        with mock.patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc_info:
            parse_args()
        assert exc_info.value.code == 2

    def test_workers_zero_rejected(self):
        argv = ["colorcast", "batch", "content_dir", "-o", "out_dir", "--workers", "0"]
        with mock.patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc_info:
            parse_args()
        assert exc_info.value.code == 2

    def test_workers_positive_accepted(self):
        argv = ["colorcast", "batch", "content_dir", "-o", "out_dir", "--workers", "2"]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
        assert args.workers == 2


class TestMainBatch:
    """Tests for the batch command through main()."""

    def test_main_batch_empty_directory(self, tmp_path, capsys):
        content_dir = tmp_path / "content"
        content_dir.mkdir()
        output_dir = tmp_path / "output"

        argv = [
            "colorcast",
            "batch",
            str(content_dir),
            "-o",
            str(output_dir),
            "-m",
            "simulate_protanopia",
        ]
        with mock.patch.object(sys, "argv", argv):
            main()
        captured = capsys.readouterr()
        assert "unexpected internal error" not in captured.err
        assert "Successfully processed: 0 files" in captured.out

    def test_main_batch_missing_content_dir(self, tmp_path, capsys):
        argv = [
            "colorcast",
            "batch",
            str(tmp_path / "does_not_exist"),
            "-o",
            str(tmp_path / "output"),
            "-m",
            "simulate_protanopia",
        ]
        with mock.patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 2
        captured = capsys.readouterr()
        assert "unexpected internal error" not in captured.err
        assert "does not exist or is not a directory" in captured.err


class TestCmdDashboard:
    """Tests for the dashboard command."""

    def test_missing_matplotlib_reports_install_extra(self, tmp_path, rng, monkeypatch, capsys):
        image = rng.random((8, 8, 3), dtype=np.float32)
        image_path = tmp_path / "image.png"
        output_path = tmp_path / "dashboard.png"
        _write_image(image_path, image)

        for name in list(sys.modules):
            if name == "matplotlib" or name.startswith("matplotlib."):
                monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.setitem(sys.modules, "matplotlib", None)

        argv = ["colorcast", "dashboard", str(image_path), "-o", str(output_path)]
        with mock.patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 2
        captured = capsys.readouterr()
        assert "matplotlib" in captured.err
        assert 'pip install "colorcast[analysis]"' in captured.err
        assert "unexpected internal error" not in captured.err
        assert not output_path.exists()
