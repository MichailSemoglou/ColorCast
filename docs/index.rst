ColorCast Documentation
=======================

.. image:: https://img.shields.io/badge/version-|release|-blue.svg
   :target: https://github.com/MichailSemoglou/ColorCast
   :alt: Version

.. image:: https://img.shields.io/badge/python-3.10%2B-green.svg
   :target: https://www.python.org/downloads/
   :alt: Python Version

ColorCast is a Python library for color and style transfer between images. It
also provides color-vision-deficiency simulation, Daltonization, error maps,
and a CVD accessibility dashboard.

Features
--------

* Nine color and style transfer methods: histogram matching, mean and
  standard-deviation transfer, Lab transfer after Reinhard, LUT-based curve
  adjustments, and selective regional transfer for shadows, midtones, and
  highlights.
* Color-vision-deficiency simulation for protanopia, deuteranopia, and
  tritanopia.
* Daltonization correction that re-encodes lost chromatic information into
  channels that remain perceptible.
* Per-pixel error maps and comparison metrics.
* Batch processing with an LRU cache and a plugin registry for custom methods.
* Command-line interface, optional PyQt5 GUI, and Python library API.

Installation
------------

Core library:

.. code-block:: bash

    pip install colorcast

Optional extras:

.. code-block:: bash

    pip install "colorcast[analysis]"   # Matplotlib dashboards and plots
    pip install "colorcast[gui]"        # PyQt5 desktop interface
    pip install "colorcast[gpu]"        # CuPy acceleration
    pip install "colorcast[docs]"       # Sphinx documentation build
    pip install "colorcast[dev]"        # tests, linters, and type checks

From source:

.. code-block:: bash

    git clone https://github.com/MichailSemoglou/ColorCast.git
    cd ColorCast
    pip install -e ".[dev]"

Quick Start
-----------

.. code-block:: python

    from colorcast import load_image, color_transfer_meanstd, save_image

    content = load_image("content.jpg")
    style = load_image("style.jpg")
    result = color_transfer_meanstd(content, style)
    save_image(result, "output.jpg")

Command-line interface
----------------------

.. code-block:: bash

    colorcast --help
    colorcast list-methods
    colorcast transfer content.jpg style.jpg -m histogram -o output.png
    colorcast batch content_dir style.jpg -o output_dir
    colorcast dashboard image.png -o dashboard_report.png

The ``dashboard`` subcommand requires the ``analysis`` extra. The GUI entry
point is ``colorcast-gui`` and requires the ``gui`` extra. See ``README.md``
for the full CLI option reference and package usage examples.

API Documentation
-----------------

Sphinx configuration lives in ``docs/conf.py`` and reads the package version
from ``colorcast/_version.py``. The API reference is generated from the
Google-style docstrings in the source tree. To build the HTML documentation
locally:

.. code-block:: bash

    pip install -e ".[docs]"
    sphinx-build -b html docs docs/_build/html

The public API is organized as follows:

* ``colorcast``: image loading and saving, color transfer methods, blending,
  curves, the transfer registry, configuration, and CVD simulation.
* ``colorcast.analysis``: error maps, comparison metrics, appearance spaces,
  Daltonization, the accessibility dashboard, and Matplotlib visualization
  helpers (analysis extra).
* ``colorcast.processing``: transfer implementations, simulation, batch
  processing, caching, and GPU fallbacks.
* ``colorcast.utils``: validation, color utilities, and configuration.

Project links
-------------

* Source repository: https://github.com/MichailSemoglou/ColorCast
* Issue tracker: https://github.com/MichailSemoglou/ColorCast/issues
* Changelog: https://github.com/MichailSemoglou/ColorCast/blob/main/CHANGELOG.md

License
-------

This project is licensed under the MIT License. See the LICENSE file for
details.

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
