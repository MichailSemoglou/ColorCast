"""Command-line interface for ColorCast."""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from colorcast import (
    blend_images,
    load_image,
    registry,
    save_image,
)
from colorcast.processing.batch import BatchProcessor
from colorcast.processing.image_loader import ALLOWED_IMAGE_EXTENSIONS
from colorcast.processing.registry import TransferMethod
from colorcast.utils.exceptions import ImageProcessingError, ValidationError


def _unit_interval_validator(param_name: str) -> Callable[[str], float]:
    """Build an argparse type validator for a float parameter in [0, 1]."""
    from colorcast.utils.validators_enhanced import validate_float_parameter

    def validator(value: str) -> float:
        try:
            f = float(value)
        except (TypeError, ValueError):
            raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from None
        try:
            return validate_float_parameter(f, param_name, 0.0, 1.0)
        except ValidationError as e:
            raise argparse.ArgumentTypeError(str(e)) from None

    return validator


def _validate_workers(value: str) -> int:
    """argparse type validator for --workers (int >= 1)."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError("workers must be at least 1")
    return n


_validate_intensity = _unit_interval_validator("intensity")
_validate_alpha = _unit_interval_validator("alpha")


def _add_verbose_argument(
    parser: argparse.ArgumentParser, *, suppress_default: bool = False
) -> None:
    """Add the shared --verbose flag to a parser."""
    if suppress_default:
        parser.add_argument(
            "--verbose",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Show traceback on errors",
        )
    else:
        parser.add_argument(
            "--verbose",
            action="store_true",
            help="Show traceback on errors",
        )


def _add_transfer_subparser(subparsers: Any) -> None:
    """Register the transfer subcommand."""
    transfer_parser = subparsers.add_parser(
        "transfer",
        help="Apply color transfer between two images",
    )
    _add_verbose_argument(transfer_parser, suppress_default=True)
    transfer_parser.add_argument(
        "content",
        type=Path,
        help="Path to content image",
    )
    transfer_parser.add_argument(
        "style",
        type=Path,
        nargs="?",
        help="Path to style image (not required for simulate_* and daltonize_* methods)",
    )
    transfer_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path to save result",
    )
    transfer_parser.add_argument(
        "-m",
        "--method",
        default="histogram",
        choices=list(registry.list_methods().keys()),
        help="Transfer method (default: histogram)",
    )
    transfer_parser.add_argument(
        "-i",
        "--intensity",
        type=_validate_intensity,
        default=1.0,
        help="Blend intensity 0.0-1.0 (default: 1.0)",
    )
    transfer_parser.add_argument(
        "--alpha",
        type=_validate_alpha,
        default=1.0,
        help="Alpha strength 0.0-1.0 for methods that accept alpha (default: 1.0)",
    )
    transfer_parser.add_argument(
        "--shadow-threshold",
        type=_unit_interval_validator("shadow threshold"),
        default=0.3,
        help="Shadow threshold for selective methods (default: 0.3)",
    )
    transfer_parser.add_argument(
        "--highlight-threshold",
        type=_unit_interval_validator("highlight threshold"),
        default=0.7,
        help="Highlight threshold for selective methods (default: 0.7)",
    )


def _add_batch_subparser(subparsers: Any) -> None:
    """Register the batch subcommand."""
    batch_parser = subparsers.add_parser(
        "batch",
        help="Batch process multiple images",
    )
    _add_verbose_argument(batch_parser, suppress_default=True)
    batch_parser.add_argument(
        "content_dir",
        type=Path,
        help="Directory containing content images",
    )
    batch_parser.add_argument(
        "style",
        type=Path,
        nargs="?",
        help="Path to style image (not required for simulate_* and daltonize_* methods)",
    )
    batch_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output directory for results",
    )
    batch_parser.add_argument(
        "-m",
        "--method",
        default="histogram",
        choices=list(registry.list_methods().keys()),
        help="Transfer method (default: histogram)",
    )
    batch_parser.add_argument(
        "-w",
        "--workers",
        type=_validate_workers,
        default=4,
        help="Number of parallel workers (default: 4)",
    )
    batch_parser.add_argument(
        "-p",
        "--pattern",
        default=None,
        help="File pattern to match (default: common image formats)",
    )


def _add_list_methods_subparser(subparsers: Any) -> None:
    """Register the list-methods subcommand."""
    subparsers.add_parser(
        "list-methods",
        help="List available transfer methods",
    )


def _add_info_subparser(subparsers: Any) -> None:
    """Register the info subcommand."""
    info_parser = subparsers.add_parser(
        "info",
        help="Show package information",
    )
    info_parser.add_argument(
        "--version",
        action="store_true",
        help="Show version information",
    )


def _add_dashboard_subparser(subparsers: Any) -> None:
    """Register the dashboard subcommand."""
    dashboard_parser = subparsers.add_parser(
        "dashboard",
        help="Generate a CVD accessibility dashboard report",
    )
    _add_verbose_argument(dashboard_parser, suppress_default=True)
    dashboard_parser.add_argument(
        "image",
        type=Path,
        help="Path to the image to analyze",
    )
    dashboard_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("dashboard_report.png"),
        help="Output path for the dashboard report (default: dashboard_report.png)",
    )
    dashboard_parser.add_argument(
        "--appearance",
        choices=["cielab", "ictcp"],
        default="cielab",
        help="Appearance space for DeltaE ranking (default: cielab)",
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="colorcast",
        description="Advanced color and style transfer toolkit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic histogram matching
  colorcast transfer content.jpg style.jpg -o output.jpg

  # Mean/Std transfer with 70% intensity
  colorcast transfer content.jpg style.jpg -o output.jpg -m meanstd -i 0.7

  # Batch process directory
  colorcast batch ./content_dir style.jpg -o ./output_dir

  # List available methods
  colorcast list-methods

  # Selective transfer on shadows
  colorcast transfer content.jpg style.jpg -o output.jpg -m selective_shadows
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --verbose is available on the top-level parser and on the subcommands
    # that perform processing (transfer, batch, dashboard), so both
    # `colorcast --verbose transfer ...` and `colorcast transfer --verbose ...`
    # work. list-methods and info do not accept it.
    _add_verbose_argument(parser)
    _add_transfer_subparser(subparsers)
    _add_batch_subparser(subparsers)
    _add_list_methods_subparser(subparsers)
    _add_info_subparser(subparsers)
    _add_dashboard_subparser(subparsers)

    return parser.parse_args()


def _ensure_style_image(method_id: str, style_arg: Path | None) -> None:
    """Raise ValueError if a style image is required but not provided."""
    if style_arg is None:
        raise ValueError(
            f"Method '{method_id}' requires a style image. "
            "Pass one as the second positional argument."
        )


def _method_parameter_kwargs(method: TransferMethod, args: argparse.Namespace) -> dict[str, float]:
    """Build transfer kwargs for the parameters that a method declares."""
    cli_values = {
        "alpha": getattr(args, "alpha", 1.0),
        "intensity": getattr(args, "intensity", 1.0),
        "shadow_threshold": getattr(args, "shadow_threshold", 0.3),
        "highlight_threshold": getattr(args, "highlight_threshold", 0.7),
    }
    return {name: value for name, value in cli_values.items() if name in method.parameters}


def cmd_transfer(args: argparse.Namespace) -> None:
    """Handle transfer command."""
    method = registry.get_method(args.method)

    print(f"Loading content image: {args.content}")
    content = load_image(str(args.content))

    if method.requires_reference:
        _ensure_style_image(args.method, args.style)
        print(f"Loading style image: {args.style}")
        style: np.ndarray | None = load_image(str(args.style))
    else:
        # Reference-free methods transform the content image alone.
        style = None

    print(f"Applying {args.method} transfer...")

    # Build kwargs from the CLI options that the method declares in its
    # parameter metadata. This prevents passing unrelated parameters to
    # reference-free methods while forwarding intensity and alpha to the
    # methods that implement them.
    kwargs = _method_parameter_kwargs(method, args)

    result = method.transfer(content, style, **kwargs)

    # Methods that declare an intensity parameter apply it internally, so
    # blending afterward would apply the control twice. Other methods use
    # the post-transfer blend as their intensity control.
    intensity = getattr(args, "intensity", 1.0)
    if "intensity" not in method.parameters and intensity < 1.0:
        print(f"Blending with intensity: {intensity:.2f}")
        result = blend_images(content, result, intensity)

    # Save result
    print(f"Saving result to: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_image(result, str(args.output))

    print("Transfer complete!")


def cmd_batch(args: argparse.Namespace) -> None:
    """Handle batch command."""
    print("Starting batch processing...")
    print(f"Content directory: {args.content_dir}")
    print(f"Output directory: {args.output}")
    print(f"Method: {args.method}")
    print(f"Workers: {args.workers}")

    method = registry.get_method(args.method)

    if method.requires_reference:
        _ensure_style_image(args.method, args.style)
        style_image: Path | None = args.style
    else:
        style_image = None

    # Progress callback
    def progress_callback(processed: int, total: int) -> None:
        percent = (processed / total) * 100 if total else 0.0
        print(f"Progress: {processed}/{total} ({percent:.1f}%)")

    # Process batch
    processor = BatchProcessor(
        transfer_method=method.transfer,
        max_workers=args.workers,
        progress_callback=progress_callback,
    )

    # Pass pattern only when supplied so the BatchProcessor default applies.
    pattern = getattr(args, "pattern", None)
    process_kwargs: dict[str, str] = {}
    if pattern is not None:
        process_kwargs["pattern"] = pattern

    results = processor.process_directory(
        content_dir=args.content_dir,
        style_image=style_image,
        output_dir=args.output,
        **process_kwargs,
    )

    # Report results
    print("\nBatch processing complete!")
    print(f"Successfully processed: {len(results)} files")
    if processor.failed_files:
        print(f"Failed: {len(processor.failed_files)} files")
        for failed_path, error in processor.failed_files[:5]:
            print(f"  - {failed_path.name}: {error}")
        if len(processor.failed_files) > 5:
            print(f"  ... and {len(processor.failed_files) - 5} more")


def cmd_list_methods() -> None:
    """Handle list-methods command."""
    print("Available transfer methods:")
    print("-" * 50)

    methods = registry.list_methods()
    for method_id, method_name in sorted(methods.items()):
        print(f"  {method_id:25} - {method_name}")

    print("-" * 50)
    print(f"Total: {len(methods)} methods")


def cmd_info(args: argparse.Namespace) -> None:
    """Handle info command."""
    from colorcast import __author__, __license__, __version__

    print("ColorCast — color and style transfer between images.")
    print("-" * 50)

    if not args.version:
        print("ColorCast provides style transfer, CVD simulation,")
        print("Daltonization correction, and analysis tools.")
        print()

    print(f"Version: {__version__}")
    print(f"Author: {__author__}")
    print(f"License: {__license__}")

    if not args.version:
        print()
        print("Supported image formats:")
        for ext in ALLOWED_IMAGE_EXTENSIONS:
            print(f"  {ext}")
        print()
        print("Use 'colorcast --help' for usage information.")
        print("Visit https://github.com/MichailSemoglou/ColorCast for more info.")


_MATPLOTLIB_INSTALL_HINT = (
    "The dashboard command requires matplotlib, which is not installed. "
    'Install the analysis extra with: pip install "colorcast[analysis]"'
)


def _is_missing_matplotlib(exc: ImportError) -> bool:
    """Return True when an ImportError reports a missing matplotlib module."""
    missing = exc.name or ""
    return missing.startswith("matplotlib") or "matplotlib" in str(exc)


def cmd_dashboard(args: argparse.Namespace) -> None:
    """Handle dashboard command."""
    try:
        from colorcast.analysis.appearance import make_appearance_space
        from colorcast.analysis.dashboard import compute_dashboard, generate_dashboard_report

        image = load_image(str(args.image))
        appearance = make_appearance_space(args.appearance)

        print(f"Computing CVD dashboard (appearance space: {appearance.name})…")
        result = compute_dashboard(image, appearance=appearance)

        print("Summary:")
        for deficiency in ("protanopia", "deuteranopia", "tritanopia"):
            stats = result.summary[deficiency]
            print(
                f"  {deficiency:14}  mean={stats['mean_error']:7.2f}  "
                f"median={stats['median_error']:7.2f}  "
                f"p95={stats['p95_error']:7.2f}  "
                f"affected={stats['percent_affected']:5.1f}%"
            )

        metric_label = result.metric_label
        title = f"CVD Accessibility Dashboard – {metric_label}"
        print(f"\nGenerating report: {args.output}")
        generate_dashboard_report(result, str(args.output), title=title)
        print(f"Dashboard saved to {args.output}")
    except ImportError as exc:
        if not _is_missing_matplotlib(exc):
            raise
        raise ValueError(_MATPLOTLIB_INSTALL_HINT) from exc


def main() -> None:
    """Main entry point for CLI."""
    args = parse_args()

    if not args.command:
        print("Error: No command specified", file=sys.stderr)
        print("Use 'colorcast --help' for usage information", file=sys.stderr)
        sys.exit(1)

    try:
        if args.command == "transfer":
            cmd_transfer(args)
        elif args.command == "batch":
            cmd_batch(args)
        elif args.command == "list-methods":
            cmd_list_methods()
        elif args.command == "info":
            cmd_info(args)
        elif args.command == "dashboard":
            cmd_dashboard(args)
        else:
            print(f"Error: Unknown command '{args.command}'", file=sys.stderr)
            sys.exit(1)
    except (ValueError, FileNotFoundError, OSError, ImageProcessingError) as e:
        print(f"Error: {e}", file=sys.stderr)
        if getattr(args, "verbose", False):
            import traceback

            traceback.print_exc(file=sys.stderr)
        sys.exit(2)
    except Exception:  # noqa: BLE001 - last-resort handler; prints a generic message to stderr
        print("Error: An unexpected internal error occurred.", file=sys.stderr)
        if getattr(args, "verbose", False):
            import traceback

            traceback.print_exc(file=sys.stderr)
        sys.exit(3)


def gui_main() -> None:
    """Main entry point for the graphical interface."""
    from colorcast import __version__

    parser = argparse.ArgumentParser(
        prog="colorcast-gui",
        description="Launch the ColorCast graphical interface.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"ColorCast {__version__}",
    )
    parser.parse_args()

    from colorcast.gui import main as _run_gui

    _run_gui()


if __name__ == "__main__":
    gui_main()
