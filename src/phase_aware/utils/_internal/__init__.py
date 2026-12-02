# -*- coding: utf-8 -*-
"""frame_theo.utils
====================

Top-level public API for the simple_package utilities for the Frame‑Theoretic Adaptive Scattering package.

This module provides:

- Logging utilities
  - configure_logging
    Central entry point to configure project-wide logging behavior
    (debug vs normal/notebook modes, console vs file handlers).

- Dataset constants (public, treated as read-only)
  - DATASET_UNDEFINED
  - DATASET_CIFAR
  - DATASET_PATHMNIST

- Dataset helper functions
  - get_all_datasets()
      Return the mapping from dataset string identifiers to integer codes.
  - get_dataset_int(dataset_str: str) -> int
      Convert a dataset string identifier (e.g. "cifar") to its integer code.
  - get_dataset_string(dataset_int: int) -> str
      Convert a dataset integer code back to its string identifier.

The objects listed in __all__ define the stable, supported public API of this
package. Internal modules (e.g. under _constants) are implementation details
and should not be imported directly by user code.
"""

# -------------------------------------------------------------------------------------------------------------------

# IMPORTS
# from .utils import *

# -------------------------------------------------------------------------------------------------------------------

_PACKAGE_NAME = __name__

# -------------------------------------------------------------------------------------------------------------------

# __all__ = [
#     # IMPORTS
# ]
