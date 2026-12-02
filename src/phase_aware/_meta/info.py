# -*- coding: utf-8 -*-
"""
Access to installed package metadata for :mod:`frame_theo`.

This module provides a thin wrapper around :mod:`importlib.metadata`
for the installed :mod:`frame_theo` distribution, which implements an
end‑to‑end experimental framework for phase‑aware, scattering‑inspired
encoder–decoder architectures with DT‑CWT backbones.[file:2][file:3]
It exposes commonly used metadata fields (project title, summary,
authors, license, homepage URL and requirements) as module‑level
attributes for convenient access in the rest of the codebase.[file:3]

At import time, the module loads the distribution metadata into a
private mapping via :func:`importlib.metadata.metadata` and derives
attributes such as ``__title__``, ``__summary__``, ``__license__``,
``__url__`` and ``__requires__`` from the corresponding core metadata
fields (for example ``"Name"``, ``"Summary"``, ``"Home-page"``,
``"Author"`` and ``"License"``).[file:3]
These attributes are used across the project to report configuration
and environment information in experiments and CLI entry points.

In addition, the :func:`log_early_meta` helper prints a short,
human‑readable "about" banner containing key project information
(project name, license, authors, maintainers, summary and URL) to
standard output, which is useful in logs for denoising and segmentation
runs described in the main package documentation.[file:2][file:3]

The documentation style follows PEP 257 ("Docstring Conventions") for
module and function docstrings.
"""

# Importing Global Libraries
from __future__ import annotations

from typing import Final
from importlib.metadata import metadata, PackageMetadata

# Import custom libraries

# -------------------------------------------------------------------------------------------------------------------

PACKAGE_NAME: Final[str] = "phase_aware"

# -------------------------------------------------------------------------------------------------------------------

# -- _load_metadata
def _load_metadata() -> PackageMetadata:
    """
    Load and return the distribution metadata mapping for this package.

    The returned mapping is obtained by calling
    :func:`importlib.metadata.metadata` with :data:`PACKAGE_NAME`. The
    mapping contains raw metadata fields such as ``\"Name\"``,
    ``\"Summary\"``, ``\"Home-page\"``, ``\"Author\"`` and ``\"License\"``,
    as described in the Python standard library documentation for
    ``importlib.metadata`` and in the Python packaging core metadata
    specification.

    Returns
    -------
    Mapping[str, str]
        A mapping of metadata keys to raw string values for the installed
        :mod:`frame_theo` distribution. The concrete type is provided by
        :mod:`importlib.metadata` and is treated as read-only in this
        module.

    Raises
    ------
    importlib.metadata.PackageNotFoundError
        If the distribution named by :data:`PACKAGE_NAME` is not installed
        in the current environment, as documented for
        :func:`importlib.metadata.metadata`.
    """
    
    # ------------------------------------------------

    # 
    return metadata(PACKAGE_NAME)

def _meta(key: str, default: str = "") -> str:
    try:
        return __META[key]
    except KeyError:
        return default

__META: Final[PackageMetadata] = _load_metadata()

# -------------------------------------------------------------------------------------------------------------------

# Project
__title__: str = _meta("Name", PACKAGE_NAME)                   # distribution name
__summary__: str = _meta("Summary", "")                        # short description
__description__: str = __summary__                             # alias; optional but common
__keywords__: str = _meta("Keywords", "")                      # comma/space separated

# Authors / contacts
__author__: str = _meta("Author", "")                          # human author string
__author_email__: str = _meta("Author-email", "")              # contact email
__maintainer__: str = _meta("Maintainer", "")                  # if present
__maintainer_email__: str = _meta("Maintainer-email", "")      # if present

# Project URLs / homepage
__url__: str = _meta("Home-page", "")                          # canonical homepage
__project_url__: str = __url__                                 # optional alias

# License
__license__: str = _meta("License", "")                        # SPDX id or text summary

# Classifiers ( Trove classifiers as a multi-line string )
__classifiers_raw__: str = "\n".join(__META.get_all("Classifier", []))

# Requirements (these reflect install metadata, not pyproject tables directly)
__requires__: list[str] = list(__META.get_all("Requires-Dist", [])) # dependencies

# Optional: source distribution / metadata file references (may be empty)
__metadata_version__: str = _meta("Metadata-Version", "")      # PEP 566/metadata version
__platform__: str = _meta("Platform", "")                      # legacy; often empty
__python_requires__: str = _meta("Requires-Python", "")        # Python version range

# Copyright
__copyright__: str = __license__

# -------------------------------------------------------------------------------------------------------------------

# -- log_meta
def log_meta() -> None:
    """
    Print a formatted "about" banner for :mod:`frame_theo`.

    This function writes a multi-line summary of the installed
    :mod:`frame_theo` distribution to standard output, using the
    metadata fields obtained from :mod:`importlib.metadata` and
    exposed as module-level attributes in this module.[file:3]
    It includes the project title, license, author and maintainer
    contact information, a short summary and the project homepage
    URL, which describe the phase-aware, scattering-inspired
    encoder–decoder framework with DT-CWT backbones.[file:2][file:3]

    The function is intended for use in CLI entry points, experiment
    launchers or diagnostics where a concise description of the
    current installation is helpful.[file:3]
    It writes to the standard output stream and returns ``None``.
    """
    
    # ------------------------------------------------

    # Fetch metadata
    print(
        "=====================================================\n"
        "=== {} -- {} \n"
        "=== By {} \n"
        "=== Maintained by {} \n"
        "=====================================================\n"
        "=== {} \n"
        "=====================================================\n"
        "=== {} \n"
        "--------------------------------------------\n".format(
            __title__,
            __license__,
            "{} ({})".format(__author__, __author_email__),
            "{} ({})".format(__maintainer__, __maintainer_email__),
            __summary__,
            __url__,
        )
    )
    