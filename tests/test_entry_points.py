"""Smoke tests for CLI and GUI entry points."""

import shutil
import subprocess
import sys
from importlib import metadata
from importlib.util import find_spec

import pytest

# Tests that invoke the console scripts exercise the INSTALLED entry points,
# not the in-tree package, so each carries a per-script PATH skip. Tests that
# only need the distribution metadata or an importable package are gated
# separately, so a partial installation (one script missing) fails the
# metadata test instead of silently skipping the whole module.
needs_cli_script = pytest.mark.skipif(
    shutil.which("colorcast") is None, reason="colorcast console script not on PATH"
)
needs_gui_script = pytest.mark.skipif(
    shutil.which("colorcast-gui") is None, reason="colorcast-gui console script not on PATH"
)
needs_pyqt5 = pytest.mark.skipif(
    find_spec("PyQt5") is None,
    reason="PyQt5 is not installed; install the gui extra to run GUI tests",
)


def _package_installed() -> bool:
    """Return True when the colorcast distribution metadata is installed."""
    try:
        metadata.version("colorcast")
    except metadata.PackageNotFoundError:
        return False
    return True


class TestEntryPoints:
    """Smoke tests for installed and module entry points."""

    @needs_cli_script
    def test_cli_help(self):
        """`colorcast --help` exits cleanly and prints usage."""
        result = subprocess.run(
            ["colorcast", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0
        assert "usage: colorcast" in result.stdout

    @needs_gui_script
    def test_gui_help(self):
        """`colorcast-gui --help` exits cleanly and prints usage."""
        result = subprocess.run(
            ["colorcast-gui", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0
        assert "colorcast-gui" in result.stdout
        assert "graphical interface" in result.stdout.lower()

    def test_module_help(self):
        """`python -m colorcast --help` exits cleanly and prints GUI usage."""
        result = subprocess.run(
            [sys.executable, "-m", "colorcast", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0
        assert "colorcast-gui" in result.stdout
        assert "graphical interface" in result.stdout.lower()

    def test_main_functions_are_exposed(self):
        """Both CLI and GUI launchers are importable from the package."""
        from colorcast.__main__ import gui_main, main

        assert callable(main)
        assert callable(gui_main)

    @pytest.mark.skipif(
        not _package_installed(), reason="colorcast package metadata is not installed"
    )
    def test_entry_points_registered(self):
        """Console scripts are registered in package metadata."""
        scripts = metadata.entry_points(group="console_scripts")
        names = {ep.name for ep in scripts}
        assert "colorcast" in names
        assert "colorcast-gui" in names

    @needs_cli_script
    def test_cli_transfer_simulator_without_style(self, tmp_path):
        """A simulator method runs without a style image argument."""
        import numpy as np
        from skimage import io

        content_path = tmp_path / "content.png"
        output_path = tmp_path / "out.png"
        io.imsave(content_path, (np.random.rand(16, 16, 3) * 255).astype(np.uint8))

        result = subprocess.run(
            [
                "colorcast",
                "transfer",
                str(content_path),
                "-m",
                "simulate_protanopia",
                "-o",
                str(output_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )

        assert result.returncode == 0
        assert output_path.exists()

    @needs_cli_script
    def test_cli_transfer_requires_style_for_transfer_methods(self, tmp_path):
        """Omitting the style image fails with a clear error."""
        import numpy as np
        from skimage import io

        content_path = tmp_path / "content.png"
        io.imsave(content_path, (np.random.rand(16, 16, 3) * 255).astype(np.uint8))

        result = subprocess.run(
            [
                "colorcast",
                "transfer",
                str(content_path),
                "-m",
                "histogram",
                "-o",
                str(tmp_path / "out.png"),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )

        assert result.returncode == 2
        assert (
            "requires a style image" in result.stdout or "requires a style image" in result.stderr
        )

    @needs_cli_script
    def test_cli_error_shows_traceback_with_verbose(self, tmp_path):
        """A failing transfer with --verbose includes a traceback."""
        import numpy as np
        from skimage import io

        content_path = tmp_path / "content.png"
        io.imsave(content_path, (np.random.rand(16, 16, 3) * 255).astype(np.uint8))

        result = subprocess.run(
            [
                "colorcast",
                "transfer",
                str(content_path),
                "-m",
                "histogram",
                "-o",
                str(tmp_path / "out.png"),
                "--verbose",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )

        assert result.returncode == 2
        assert "Traceback" in result.stderr

    @needs_pyqt5
    def test_gui_import_does_not_configure_root_logger(self):
        """Importing colorcast.gui must not add handlers to the root logger."""
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import logging, colorcast.gui; "
                "raise SystemExit(0 if not logging.getLogger().handlers else 1)",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )

        assert result.returncode == 0
