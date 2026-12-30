"""Configuration management for ColorCast."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, fields
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints


def _matches_type(value: Any, expected: Any) -> bool:
    """Return True when a JSON value satisfies an annotated field type."""
    if expected is Any:
        return True
    origin = get_origin(expected)
    if origin is UnionType or origin is Union:
        return any(_matches_type(value, branch) for branch in get_args(expected))
    target = origin or expected
    if target is bool:
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    return isinstance(value, target)


def _type_name(expected: Any) -> str:
    """Return a readable name for an annotated field type."""
    if expected is Any:
        return "any"
    origin = get_origin(expected)
    if origin is UnionType or origin is Union:
        return " or ".join(_type_name(branch) for branch in get_args(expected))
    target = origin or expected
    if target is type(None):
        return "None"
    return getattr(target, "__name__", str(target))


@dataclass
class ColorCastConfig:
    """Application configuration and persisted GUI preferences.

    Every field is serialized to JSON by :meth:`save` and restored by
    :meth:`load`.  Default values follow the contracts of the consumers:
    ``default_method`` is a registered method id, ``default_intensity`` lies
    in ``[0.0, 1.0]``, ``output_format`` is an image extension without a
    leading dot, and ``max_image_dimension`` matches the optional
    ``max_dimension`` argument of the image loader.  Construction rejects
    non-finite ``default_intensity`` values with ``ValueError``.

    Attributes:
        window_width: Initial main window width in pixels.
        window_height: Initial main window height in pixels.
        preview_size: Edge length in pixels of the square preview cards.
        default_method: Registered transfer method id selected at startup;
            unknown ids fall back to ``"histogram"`` in the GUI.
        default_intensity: Initial slider position in ``[0.0, 1.0]``.
        slider_debounce_ms: Slider debounce delay in milliseconds.
        max_image_dimension: Optional longest-side limit in pixels forwarded
            to :func:`colorcast.processing.image_loader.load_image_with_meta`
            as ``max_dimension``.  ``None`` (the default) applies no
            side-length limit, matching the loader default, so only the
            loader pixel budget limits image size.  A positive integer
            downscales larger images to that longest side; values above 8192
            are valid because ``MAX_IMAGE_DIMENSION`` is a named constant and
            not a default cap.
        last_content_dir: Directory used to start the content file dialog;
            empty string lets Qt choose its default location.
        last_style_dir: Directory used to start the style file dialog; empty
            string lets Qt choose its default location.
        output_format: Default save format without a leading dot; one of
            ``"png"``, ``"jpg"``, ``"jpeg"``, ``"bmp"``, ``"tif"``, or
            ``"tiff"``.  Unknown values fall back to ``"png"`` when saving.
    """

    # UI settings
    window_width: int = 1000
    window_height: int = 700
    preview_size: int = 300

    # Processing settings
    default_method: str = "histogram"
    default_intensity: float = 0.85
    slider_debounce_ms: int = 50

    # Performance settings
    max_image_dimension: int | None = None

    # File settings
    last_content_dir: str = ""
    last_style_dir: str = ""
    output_format: str = "png"

    def __post_init__(self) -> None:
        """Validate that ``default_intensity`` is finite."""
        message = f"default_intensity: expected a finite number, got {self.default_intensity!r}"
        try:
            is_finite = math.isfinite(self.default_intensity)
        except OverflowError as exc:
            raise ValueError(message) from exc
        if not is_finite:
            raise ValueError(message)

    @staticmethod
    def get_config_path() -> Path:
        """
        Return the default configuration file path.

        Platform convention for user config directories:
        - macOS: ``~/Library/Application Support/ColorCast/config.json``
        - Linux: ``~/.config/ColorCast/config.json``
        - Windows: ``%APPDATA%/ColorCast/config.json``
        """
        import sys

        if sys.platform == "darwin":
            base = Path.home() / "Library" / "Application Support"
        elif sys.platform == "win32":
            base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        else:
            base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        return base / "ColorCast" / "config.json"

    def save(self, path: str | Path | None = None) -> Path:
        """
        Serialize the current configuration to a JSON file.

        The write is atomic: the payload goes to a unique sibling
        temporary file first and is then moved over the target with
        ``os.replace``.  The temporary file is created with
        ``tempfile.mkstemp`` in the target directory, so concurrent saves to
        the same target never share a path and cleanup only ever removes the
        caller's own file.  New files start owner-only (mode 0600, the
        ``mkstemp`` default); when the target already exists, its permission
        bits are copied onto the temporary file before replacement, so an
        existing configuration keeps its intended permissions.

        Args:
            path: File path.  When None, ``get_config_path()`` is used.

        Returns:
            The resolved path that was written.

        Raises:
            OSError: If the parent directory cannot be created.
        """
        resolved = Path(path) if path is not None else self.get_config_path()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        fd, tmp_name = tempfile.mkstemp(
            dir=resolved.parent, prefix=resolved.name + ".", suffix=".tmp"
        )
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(data, indent=2, default=str))
            if resolved.exists():
                shutil.copymode(resolved, tmp)
            os.replace(tmp, resolved)
        finally:
            tmp.unlink(missing_ok=True)
        return resolved

    @classmethod
    def load(cls, path: str | Path | None = None) -> ColorCastConfig:
        """
        Load configuration from a JSON file.

        The file must exist and contain a JSON object.  Unknown keys are
        silently ignored so configuration written by another version remains
        loadable.  Values for known fields must match their declared types;
        integer values are accepted for floating-point fields because JSON
        does not distinguish the two numeric types.  ``max_image_dimension``
        must be ``None`` or a positive integer, and ``default_intensity``
        must be finite.  The finite check is part of ``ColorCastConfig``
        construction, so direct instantiation rejects non-finite values with
        the same ``ValueError``.

        Missing or invalid files are not replaced with defaults here.  Callers
        that need fallback behavior, such as the GUI entry point, catch the
        exceptions below and use ``ColorCastConfig()`` instead.

        Args:
            path: File path.  When None, ``get_config_path()`` is used.

        Returns:
            A ``ColorCastConfig`` populated from the file, with defaults for
            any field not present.

        Raises:
            FileNotFoundError: If the file does not exist.
            OSError: If the file cannot be read.
            json.JSONDecodeError: If the file contains malformed JSON.
            UnicodeDecodeError: If the file is not valid UTF-8.
            TypeError: If the top-level JSON value is not an object, or a
                known field has an incompatible value type.
            ValueError: If ``max_image_dimension`` is not ``None`` and is
                less than 1, or if ``default_intensity`` is not finite or
                cannot be converted to a finite float.
        """
        resolved = Path(path) if path is not None else cls.get_config_path()
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError(f"Expected a JSON object in {resolved}, got {type(raw).__name__}")
        known_fields = {f.name: f for f in fields(cls)}
        field_types = get_type_hints(cls)
        filtered: dict[str, Any] = {}
        for key, value in raw.items():
            if key not in known_fields:
                continue
            expected = field_types.get(key, Any)
            if expected is float and isinstance(value, int) and not isinstance(value, bool):
                # JSON does not distinguish int from float; accept ints here.
                try:
                    filtered[key] = float(value)
                except OverflowError as exc:
                    raise ValueError(f"{key}: expected a finite number, got {value!r}") from exc
                continue
            if _matches_type(value, expected):
                if key == "max_image_dimension" and value is not None and value < 1:
                    raise ValueError(
                        f"max_image_dimension: expected a positive integer or None, got {value!r}"
                    )
                filtered[key] = value
            else:
                raise TypeError(
                    f"{key}: expected {_type_name(expected)}, "
                    f"got {type(value).__name__} ({value!r})"
                )
        if "default_intensity" in filtered:
            intensity = filtered["default_intensity"]
            if not math.isfinite(intensity):
                raise ValueError(f"default_intensity: expected a finite number, got {intensity!r}")
        return cls(**filtered)


__all__ = ["ColorCastConfig"]
