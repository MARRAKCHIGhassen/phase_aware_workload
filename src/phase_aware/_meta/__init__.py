# -*- coding: utf-8 -*-
"""
Metadata access for the :mod:`frame_theo` package.

This subpackage centralizes access to installation metadata for
the phase‑aware, scattering‑inspired encoder–decoder framework with
DT‑CWT backbones implemented in :mod:`frame_theo`.[file:2]
The metadata includes fields such as the project title, summary,
author, license and homepage URL, which are loaded from the installed
distribution using :mod:`importlib.metadata`.[file:3]

The public attributes are defined in :mod:`frame_theo._meta.info` and
re‑exported here for convenience:[file:1]

- ``__title__``: Human‑readable distribution name (``"Name"`` field in
  core metadata).[file:3]
- ``__summary__`` / ``__description__``: Short project description taken
  from the ``"Summary"`` field.[file:3]
- ``__author__``, ``__author_email__``: Author identification and
  contact, from ``"Author"`` and ``"Author-email"``.[file:3]
- ``__maintainer__``, ``__maintainer_email__``: Maintainer contact, if
  present, from ``"Maintainer"`` and ``"Maintainer-email"``.[file:3]
- ``__url__`` / ``__project_url__``: Canonical project homepage from the
  ``"Home-page"`` field.[file:3]
- ``__license__``: License identifier or short license summary from the
  ``"License"`` field.[file:3]
- ``__classifiers_raw__``: Raw Trove classifiers as a newline‑separated
  string combining all ``"Classifier"`` entries.[file:3]
- ``__requires__``: List of declared runtime dependencies from repeated
  ``"Requires-Dist"`` fields.[file:3]
- ``__metadata_version__``, ``__platform__``, ``__python_requires__``:
  Selected metadata fields such as ``"Metadata-Version"``, ``"Platform"``
  and ``"Requires-Python"`` from the core metadata specification.[file:3]
- ``print_about()``: Convenience function that prints a formatted
  "about" banner using the current metadata and writes it to standard
  output.[file:3]

The style and structure of these docstrings follow the conventions
described in PEP 257 ("Docstring Conventions").[file:1]
"""

# -------------------------------------------------------------------------------------------------------------------

from .info import (
    __title__,
    __summary__,
    __description__,
    __keywords__,
    __author__,
    __author_email__,
    __maintainer__,
    __maintainer_email__,
    __url__,
    __project_url__,
    __license__,
    __classifiers_raw__,
    __requires__,
    __metadata_version__,
    __platform__,
    __python_requires__,
    __copyright__,
    log_meta,
)

# -------------------------------------------------------------------------------------------------------------------

_PACKAGE_NAME = __name__

# -------------------------------------------------------------------------------------------------------------------

__all__: list = [
    # DUNDERS
    "__title__",
    "__summary__",
    "__description__",
    "__keywords__",
    "__author__",
    "__author_email__",
    "__maintainer__",
    "__maintainer_email__",
    "__url__",
    "__project_url__",
    "__license__",
    "__classifiers_raw__",
    "__requires__",
    "__metadata_version__",
    "__platform__",
    "__python_requires__",
    "__copyright__",
    # INTERFACE
    "log_meta",
]
