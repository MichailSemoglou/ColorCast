# ColorCast

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/MichailSemoglou/ColorCast/actions/workflows/ci.yml/badge.svg)](https://github.com/MichailSemoglou/ColorCast/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18550038.svg)](https://doi.org/10.5281/zenodo.18550038)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/colorcast?period=total&units=INTERNATIONAL_SYSTEM&left_color=GREY&right_color=BLUE&left_text=downloads)](https://pepy.tech/projects/colorcast)

**ColorCast** is a Python toolkit for color vision deficiency simulation, daltonization, and accessibility analysis of images. It also provides nine color and style transfer methods: histogram matching, mean/std transfer, LUT-based curves (linear, S-curve, contrast), and selective regional color transfer across shadows, midtones, and highlights. Color vision deficiency simulation covers deuteranopia, protanopia, and tritanopia, and the Daltonization pipeline re-encodes chromatic information these deficiencies would otherwise hide into channels that affected observers can still perceive.

v3.0.0 · released December 2026 · MIT

## Features

### Core Capabilities

- **9 Transfer Methods** - Choose from multiple algorithms for different effects
- **Intensity Control** - Smooth slider (0-100%) to blend between original and styled images
- **Selective Regional Transfer** - Target shadows, midtones, or highlights specifically
- **Modular Package** - Use as Python API or run GUI/CLI
- **Caching and Batch Processing** - LRU cache for repeated operations and parallel batch processing
- **Tested** – pytest suite covering transfer, analysis, CLI, and GUI behavior
- **Documented** – Sphinx documentation source in `docs/` and usage examples
- **Perceptually Uniform ΔE Metrics** – CIELAB (defaults to CIEDE2000) and ICtCp (HDR, BT.2100) appearance spaces for ranking CVD deficiency severity
- **Plugin Architecture** – Add custom transfer methods through plugins
- **Minimal Dark Theme** – Dark interface with a neutral canvas, bordered cards, and white action buttons

### Transfer Methods

1. **Histogram Matching** - Classic histogram equalization, preserves local contrast
2. **Mean/Std Transfer** - Statistical color matching using mean and standard deviation
3. **Lab Color Transfer (Reinhard)** - Industry-standard perceptually uniform color transfer in L*a*b\* space
4. **LUT + Linear Curve** - Histogram matching with linear tone mapping
5. **LUT + S-Curve** - Adds smooth contrast enhancement to histogram matching
6. **LUT + Contrast** - Linear contrast stretch around the 0.5 midpoint with clipping
7. **Selective: Shadows** - Transfers colors only in dark regions (luminance < 0.3)
8. **Selective: Midtones** - Transfers colors only in mid-tones (0.3 to 0.7)
9. **Selective: Highlights** - Transfers colors only in bright regions (luminance > 0.7)

## Interface

![ColorCast Interface](https://raw.githubusercontent.com/MichailSemoglou/ColorCast/main/imgs/interface.png)

_The ColorCast interface: content image, style image, and result panels_

![ColorCast Daltonize (P) mode](https://raw.githubusercontent.com/MichailSemoglou/ColorCast/main/imgs/interface_2.png)

_Daltonize (P) mode correcting an image for protanopia, with correction intensity control_

![CVD Accessibility Dashboard](https://raw.githubusercontent.com/MichailSemoglou/ColorCast/main/imgs/CVD-Accessibility-Dashboard.png)

_CVD Accessibility Dashboard: side-by-side simulations and error maps for all three deficiency types_

![Compare Transfer Methods](https://raw.githubusercontent.com/MichailSemoglou/ColorCast/main/imgs/Compare-Transfer-Methods.png)

_Method comparison: ranked results across multiple metrics and transfer algorithms_

![Dashboard Report](https://raw.githubusercontent.com/MichailSemoglou/ColorCast/main/imgs/dashboard_report_ICtCp.png)

_Full dashboard report summarizing simulation results and Daltonization efficacy_

## Installation

### From PyPI (Recommended)

Install ColorCast using pip:

```bash
pip install colorcast
```

Install optional extras for analysis visualizations, the GUI, or GPU support:

```bash
# Matplotlib plots, comparison figures, and dashboard reports
pip install "colorcast[analysis]"

# PyQt5 desktop GUI
pip install "colorcast[gui]"

# GPU support (requires CUDA 12)
pip install "colorcast[gpu]"

# Sphinx documentation toolchain
pip install "colorcast[docs]"
```

### From Source

```bash
# Clone the repository
git clone https://github.com/MichailSemoglou/ColorCast.git
cd ColorCast

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install the core package and CLI
pip install -e .

# Add Matplotlib for plots and dashboard reports
pip install -e ".[analysis]"

# Add PyQt5 for the desktop GUI
pip install -e ".[gui]"

# For development and tests (includes GUI, analysis, and test dependencies)
pip install -e ".[dev]"

# For documentation builds
pip install -e ".[docs]"

# For GPU support (requires CUDA 12)
pip install -e ".[gpu]"
```

### Requirements

Core requirements (installed with `pip install colorcast`):

- Python 3.10+
- NumPy >= 1.20.0
- scikit-image >= 0.20.0
- SciPy >= 1.7.0

Optional extras:

- `analysis`: Matplotlib >= 3.5.0 for plots, heatmaps, comparison figures, and dashboard reports
- `gui`: PyQt5 >= 5.15.0 for the desktop GUI; PyQt5 is optional and not required for core library or CLI use
- `gpu`: `cupy-cuda12x` for CUDA 12 GPU support
- `docs`: Sphinx and theme dependencies for building the documentation
- `dev`: pytest, pytest-cov, pytest-qt, pytest-benchmark, Hypothesis, imageio, Pillow, Matplotlib, PyQt5, black, isort, mypy, and ruff for development and tests

See `pyproject.toml` for complete dependency specifications.

## Usage

### 1. GUI Application

The GUI requires the `gui` extra:

```bash
pip install "colorcast[gui]"
```

Run the graphical interface:

```bash
colorcast-gui
```

Or use the package entry point:

```bash
python -m colorcast
```

**Step-by-step:**

1. **Select Transfer Method**: Choose from 15 methods at the top: 9 transfer algorithms, 3 color-vision-deficiency simulators, and 3 Daltonization corrections
2. **Load Content Image**: Click to select your base image
3. **Load Style Image**: Click to select the image whose style you want to copy (not required for simulator and correction modes)
4. **Apply Style Transfer**: Click to process the images
5. **Adjust Intensity**: Use the slider to control effect strength (0-100%)
6. **Save Result**: Export your final image in your preferred format
7. **Clear Images**: Reset and start over with new images

### 2. Command-Line Interface

Basic color transfer:

```bash
colorcast transfer content.jpg style.jpg -o output.jpg
```

With method, intensity, and alpha strength:

```bash
colorcast transfer content.jpg style.jpg -o output.jpg -m meanstd -i 0.7
colorcast transfer content.jpg style.jpg -o output.jpg -m lab_reinhard -i 0.7 --alpha 0.8
```

Simulate a color-vision deficiency (no style image needed):

```bash
colorcast transfer content.jpg -m simulate_protanopia -o output.png
```

Batch process directory:

```bash
colorcast batch ./content_dir style.jpg -o ./output_dir
```

List available methods:

```bash
colorcast list-methods
```

Get package information:

```bash
colorcast info --version
```

Generate a CVD accessibility dashboard report (requires the `analysis` extra):

```bash
colorcast dashboard image.jpg -o report.png --appearance ictcp
```

**CLI Options:**

Global option:

- `--verbose`: Show tracebacks on errors. Also accepted by the `transfer`, `batch`, and `dashboard` subcommands.

`transfer content [style]` options:

- `-o, --output`: Output image path (required)
- `-m, --method`: Transfer method ID (default: `histogram`). Available methods: histogram, meanstd, lab_reinhard, lut_linear, lut_scurve, lut_contrast, selective_shadows, selective_midtones, selective_highlights, simulate_protanopia, simulate_deuteranopia, simulate_tritanopia, daltonize_protanopia, daltonize_deuteranopia, daltonize_tritanopia
- `-i, --intensity`: Blend intensity from 0.0 to 1.0 (default: `1.0`)
- `--alpha`: Alpha strength from 0.0 to 1.0 for methods that declare an `alpha` parameter (default: `1.0`)
- `--shadow-threshold`: Shadow threshold from 0.0 to 1.0 for selective methods (default: `0.3`)
- `--highlight-threshold`: Highlight threshold from 0.0 to 1.0 for selective methods (default: `0.7`)
- `--verbose`: Show tracebacks on errors

The `style` image is optional for `simulate_*` and `daltonize_*` methods.

`batch content_dir [style]` options:

- `-o, --output`: Output directory (required)
- `-m, --method`: Transfer method ID (default: `histogram`)
- `-w, --workers`: Number of parallel workers, at least 1 (default: `4`)
- `-p, --pattern`: File pattern to match (default: common image formats for all supported extensions)
- `--verbose`: Show tracebacks on errors

`dashboard image` options:

- `-o, --output`: Output path for the dashboard report (default: `dashboard_report.png`)
- `--appearance`: Appearance space for ΔE ranking, either `cielab` or `ictcp` (default: `cielab`)
- `--verbose`: Show tracebacks on errors

Other commands:

- `colorcast list-methods`: List registered transfer methods
- `colorcast info [--version]`: Show package information or only the version

### 3. Python API

```python
from colorcast import load_image, match_histograms_multichannel, save_image

# Load images
content = load_image("content.jpg")
style = load_image("style.jpg")

# Apply histogram matching
result = match_histograms_multichannel(content, style)

# Save result
save_image(result, "output.jpg")
```

#### Using Different Methods

```python
from colorcast import (
    load_image,
    color_transfer_meanstd,
    color_transfer_lab,
    lut_transfer_with_curve,
    selective_color_transfer,
    blend_images,
    save_image,
)

content = load_image("content.jpg")
style = load_image("style.jpg")

# Mean/Std transfer
result1 = color_transfer_meanstd(content, style)

# Lab color transfer (Reinhard method)
result_lab = color_transfer_lab(content, style, alpha=0.8)

# LUT with S-curve
result2 = lut_transfer_with_curve(content, style, "s-curve")

# Selective shadows transfer
result3 = selective_color_transfer(content, style, mode="shadows")

# Blend with 70% intensity
final = blend_images(content, result2, intensity=0.7)
save_image(final, "output.jpg")
```

#### Using the Plugin Registry

```python
from colorcast import load_image, registry

# List available methods
methods = registry.list_methods()
print(f"Available methods: {methods}")

# Get method and use it
content = load_image("content.jpg")
style = load_image("style.jpg")

method = registry.get_method("histogram")
result = method.transfer(content, style)
```

#### Using Appearance Spaces for Perceptually Uniform Metrics

Analysis visualizations and dashboard reports require the `analysis` extra (`pip install "colorcast[analysis]"`); the appearance-space computation below runs with a core install.

```python
from colorcast.analysis import make_appearance_space, get_error_map
from colorcast.processing.simulation import ColorBlindSimulator
from colorcast import load_image

# Load image and simulate color-vision deficiency
image = load_image("content.jpg")
simulator = ColorBlindSimulator()
simulated = simulator.transform_color_space(image, "deuteranopia")

# Create appearance space by name (CIELAB defaults to CIEDE2000)
cielab = make_appearance_space("cielab")
ictcp = make_appearance_space("ictcp")  # HDR-aware BT.2100

# Compute error map with appearance-based ΔE
error_map = get_error_map(image, simulated, appearance=ictcp)

# Access the appearance delta
print(f"Space: {error_map.appearance_delta_name}")
print(f"Mean ΔE: {error_map.appearance_delta.mean():.2f}")
```

#### Batch Processing

```python
from colorcast.processing.batch import BatchProcessor
from colorcast import match_histograms_multichannel

# Create batch processor
processor = BatchProcessor(
    transfer_method=match_histograms_multichannel,
    max_workers=4,
)

# Process directory (omit pattern to process all supported image formats)
results = processor.process_directory(
    content_dir="./content_images",
    style_image="style.jpg",
    output_dir="./output",
)

# Check for failed files
if processor.failed_files:
    print(f"Failed to process {len(processor.failed_files)} files")
```

#### Using Caching

```python
from colorcast.processing.cache import StyleTransferCache

# Create cache
cache = StyleTransferCache(max_size=100)

# Use cache for expensive operations
result = cache.get_or_compute(
    key="transfer_key",
    compute_func=lambda: match_histograms_multichannel(content, style),
)

# Get cache statistics
stats = cache.stats()
print(f"Cache hits: {stats['hits']}, misses: {stats['misses']}")
```

## Tips for Best Results

### Choosing the Right Method

- **Histogram Matching**: Best for artistic effects and dramatic color shifts
- **Mean/Std Transfer**: Better for subtle, natural-looking color grading
- **Lab Color Transfer (Reinhard)**: Industry-standard method for professional color grading with perceptually uniform results
- **LUT Curves**: Experiment with different curves for varied contrast effects
  - Linear: Standard transfer
  - S-Curve: Enhanced midtones
  - Contrast: Linear contrast stretch around the 0.5 midpoint with clipping
- **Selective Transfer**: Target specific tonal ranges for precise control
  - Shadows: Affect only dark areas
  - Midtones: Affect only mid-tones (most natural for skin tones)
  - Highlights: Affect only bright areas

### Intensity Blending

- **0-30%**: Very subtle color correction
- **30-60%**: Natural color grading
- **60-80%**: Noticeable style transfer
- **80-100%**: Full style application

### Image Preparation

- Use images with similar aspect ratios for best results
- Higher resolution images produce better quality transfers
- For selective transfer, ensure good dynamic range in both images

## Testing

Install the development extra first. It includes pytest, Hypothesis, Matplotlib, PyQt5, and the lint and type-check tools:

```bash
pip install -e ".[dev]"
```

Run the test suite:

```bash
# Run the test suite (configured to report coverage and skip slow and benchmark markers)
pytest

# Run with coverage reports
pytest --cov=colorcast --cov-report=html --cov-report=term

# Run a specific test file
pytest tests/test_transfer_methods.py

# Run with verbose output
pytest -v

# Run GUI tests on a headless Linux machine
QT_QPA_PLATFORM=offscreen pytest tests/test_gui.py
```

The test suite includes unit, integration, property-based, and GUI tests. Property-based tests use Hypothesis, which is included in the `dev` extra.

## Reproducible Daltonization Efficacy Workflow

The standardized stimulus set and efficacy harness are in `scripts/stimuli/`, `scripts/generate_stimuli.py`, and `scripts/daltonization_efficacy.py`. The workflow requires the development extra:

```bash
pip install -e ".[dev]"

# Verify the committed stimulus set against SHA256SUMS.txt
python scripts/generate_stimuli.py --check

# Run the daltonization efficacy harness
python scripts/daltonization_efficacy.py
```

`python scripts/generate_stimuli.py` regenerates the synthetic stimuli deterministically from the pinned seed and, by default, verifies every file on disk against `SHA256SUMS.txt`, failing without rewriting the manifest on any mismatch or missing, unexpected, or malformed entry; pass `--update` to re-pin the manifest after an intended stimulus change. Open [notebooks/daltonization_efficacy.ipynb](notebooks/daltonization_efficacy.ipynb) to reproduce the headline efficacy table. Stimulus provenance, licensing, and regeneration details are in [scripts/stimuli/README.md](scripts/stimuli/README.md).

The notebook evaluates the fixed-gain Daltonization implementation shipped in v3.0.0, which uses fixed Lab shifts rather than per-image optimization. Its figures report what that implementation achieves on this stimulus set, including its limits, and serve as a baseline for future correction methods.

## Technical Details

### Algorithms Implemented

**1. Histogram Matching**

```python
matched = exposure.match_histograms(source, reference)
```

- Per-channel histogram equalization
- Preserves complete color distribution
- Best for dramatic color transformations

**2. Mean/Standard Deviation Transfer**

```python
result = ((source - μ_source) × (σ_ref / σ_source)) + μ_ref
```

- Matches statistical properties per channel
- Better color balance for photographic work

**3. Lab Color Space Transfer (Reinhard)**

```python
result_lab = ((source_lab - μ_source) × (σ_ref / σ_source)) + μ_ref
```

- Operates in perceptually uniform L*a*b\* color space
- Industry-standard in professional color grading
- Preserves color relationships better than RGB methods
- More natural-looking results

**4. LUT with Curves**

- **Linear**: Standard histogram matching
- **S-Curve**: `0.5 + 0.5 × sin(π(x - 0.5))` - smooth midtone enhancement
- **Contrast**: Linear contrast stretch around the 0.5 midpoint with clipping to `[0, 1]`

**5. Selective Color Transfer**

A smoothstep mask feathered over a ±0.05 luminance band blends the
matched result into the source only within the targeted tonal range
(shadows, midtones, or highlights), producing a smooth transition
without hard edges.

- Region-based masking using luminance
- Precise tonal range targeting

### Processing Features

- **LRU Cache**: Reuses cached results for repeated content, style, method, and parameter combinations
- **Batch Processing**: Parallel processing with ThreadPoolExecutor
- **Debounced Updates**: 50 ms slider debounce in the GUI
- **Automatic Format Conversion**: Grayscale → RGB, RGBA → RGB (alpha composited onto a white background)

## Use Cases

- Film color grading across different shooting conditions
- Photography: applying vintage or cinematic looks
- Style transfer for game assets and art creation
- Consistent color themes for social media content
- Academic research in color transfer

## Contributing

Contributions are welcome! Please feel free to:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

For development:

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Check formatting and lint
black --check --diff colorcast tests scripts
isort --check-only --diff colorcast tests scripts
ruff check colorcast tests scripts

# Run type checking
mypy colorcast
```

## Citing ColorCast

If you use ColorCast in academic work, please cite it as:

```bibtex
@software{Semoglou_ColorCast,
  author    = {Semoglou, Michail},
  title     = {ColorCast: Color Transfer Toolkit for Python},
  doi       = {10.5281/zenodo.18550038},
  url       = {https://github.com/MichailSemoglou/ColorCast},
  version   = {3.0.0},
  year      = {2026},
}
```

A `CITATION.cff` file is included in the repository for GitHub’s citation
tooling.

## License

Released under the [MIT License](LICENSE).

## Author

**Michail Semoglou**

- Email: m.semoglou@tongji.edu.cn

## Acknowledgments

- Built with [scikit-image](https://scikit-image.org/) for image processing
- GUI powered by [PyQt5](https://www.riverbankcomputing.com/software/pyqt/)
- Numerical array operations with [NumPy](https://numpy.org/)

## Support

For issues, questions, or suggestions:

- [Report a bug](https://github.com/MichailSemoglou/ColorCast/issues)
- [Request a feature](https://github.com/MichailSemoglou/ColorCast/issues)
