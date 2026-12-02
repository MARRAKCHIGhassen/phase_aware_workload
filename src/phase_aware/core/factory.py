# -*- coding: utf-8 -*-
"""
Factory Dispatcher.
"""

# Importing Global Libraries
from __future__ import annotations
from typing import Any

# Import custom libraries
from .registry import (
    KIND_DATA, KIND_MODEL, KIND_OPTIM, KIND_LOSS, 
    KIND_METRIC, KIND_PATTERN, KIND_PLOT, KIND_PROFILER
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# CORE LOOKUP LOGIC
# ---------------------------------------------------------------------

# -- get_factory
def get_factory(kind: str, element_id: str) -> Any:
    """
    Returns the callable factory (Class or Function) for the given element.
    """
    if kind == KIND_DATA:
        from .data import get_element_factory as _get
    elif kind == KIND_MODEL:
        from .models import get_element_factory as _get
    elif kind == KIND_OPTIM:
        from .optimizers import get_element_factory as _get
    elif kind == KIND_LOSS:
        from .losses import get_element_factory as _get
    elif kind == KIND_METRIC:
        from .metrics import get_element_factory as _get
    elif kind == KIND_PATTERN:
        from .patterns import get_element_factory as _get
    elif kind == KIND_PLOT:
        from .plots import get_element_factory as _get
    elif kind == KIND_PROFILER:
        from .profilers import get_element_factory as _get
    else:
        raise ValueError(f"Unknown kind '{kind}'")

    return _get(element_id)