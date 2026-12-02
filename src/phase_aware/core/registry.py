# -*- coding: utf-8 -*-
"""
Central Registry.
The Single Source of Truth for accessing Specs across all kinds.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
from typing import Optional, Any

# Import custom libraries
from ..utils._internal.core import ElementSpec, VariantSpec
from ..constants import (
    KIND_DATA, KIND_MODEL, KIND_OPTIM, KIND_LOSS, 
    KIND_METRIC, KIND_PATTERN, KIND_PLOT, KIND_PROFILER
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# LOGGERS
# ---------------------------------------------------------------------

debug_logger: logging.Logger = logging.getLogger(f"{__name__.split('.')[0]}.debug")
semantic_logger: logging.Logger = logging.getLogger(f"{__name__.split('.')[0]}.semantic")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# CORE LOOKUP LOGIC
# ---------------------------------------------------------------------

def _get_registry_module(kind: str):
    if kind == KIND_DATA:
        from . import data as m
    elif kind == KIND_MODEL:
        from . import models as m
    elif kind == KIND_OPTIM:
        from . import optimizers as m
    elif kind == KIND_LOSS:
        from . import losses as m
    elif kind == KIND_METRIC:
        from . import metrics as m
    elif kind == KIND_PATTERN:
        from . import patterns as m
    elif kind == KIND_PLOT:
        from . import plots as m
    elif kind == KIND_PROFILER:
        from . import profilers as m
    else:
        raise ValueError(f"Unknown kind {kind!r}")
    return m

def get_default_variant(kind: str, element_id: str) -> str:
    """Retrieves the default variant ID for an element."""
    # Using the existing registry logic to fetch specs
    if kind == KIND_DATA:
        from .data import DATA_SPECS
        return DATA_SPECS[element_id].default_variant # type: ignore
    if kind == KIND_MODEL:
        from .models import MODEL_SPECS
        return MODEL_SPECS[element_id].default_variant # type: ignore
    if kind == KIND_OPTIM:
        from .optimizers import OPTIMIZER_SPECS
        return OPTIMIZER_SPECS[element_id].default_variant # type: ignore
    if kind == KIND_LOSS:
        from .losses import LOSS_SPECS
        return LOSS_SPECS[element_id].default_variant # type: ignore
    if kind == KIND_PATTERN:
        from .patterns import PATTERN_SPECS
        return PATTERN_SPECS[element_id].default_variant # type: ignore
    
    # ADD THESE FOR THE REMAINING KINDS
    if kind == KIND_METRIC:
        from .metrics import METRIC_SPECS
        return METRIC_SPECS[element_id].default_variant # type: ignore
    if kind == KIND_PLOT:
        from .plots import PLOT_SPECS
        return PLOT_SPECS[element_id].default_variant # type: ignore
    if kind == KIND_PROFILER:
        from .profilers import PROFILER_SPECS
        return PROFILER_SPECS[element_id].default_variant # type: ignore
        
    raise ValueError(f"Cannot resolve default variant for kind: {kind}")

def resolve_element_from_variant(kind: str, variant_id: str) -> Optional[str]:
    """
    Scans the registry of a given kind to find which Element owns the Variant ID.
    """
    m = _get_registry_module(kind)
    # Most registries define a SPEC map we can iterate
    specs_attr = f"{kind.upper()}_SPECS" # e.g., OPTIM_SPECS
    registry_map = getattr(m, specs_attr, {})
    
    for element_id, spec in registry_map.items():
        if variant_id in spec.variants:
            return element_id
    return None

# -- get_element_spec
def get_element_spec(kind: str, element_id: str) -> ElementSpec:
    """
    Retrieves the ElementSpec for a specific ID within a specific Kind.
    """
    m = _get_registry_module(kind)
    print(f"  IN get_element_spec > Validating {kind} id: '{element_id}'")
    return m.get_element_spec(element_id)

# -- get_variant_spec
def get_variant_spec(kind: str, variant_id: str, element_id: Optional[str] = None) -> Optional[VariantSpec]:
    """
    Retrieves a specific VariantSpec.
    """
    m = _get_registry_module(kind)
    return m.get_variant_spec(variant_id, element_id)

# -- get_available_variants
def get_available_variants(kind: str, element_id: Optional[str] = None, structured: bool = False) -> Any:
    """
    List all variants for an element.
    """
    m = _get_registry_module(kind)
    return m.get_available_variants(element_id, structured)

# -- is_valid_element
def is_valid_element(kind: str, element_id: str) -> bool:
    print(f"  IN is_valid_element > Validating {kind} id: '{element_id}'")
    m = _get_registry_module(kind)
    return m.is_valid_element(element_id)

# -- is_valid_variant
def is_valid_variant(kind: str, variant_id: str, element_id: Optional[str] = None) -> bool:
    m = _get_registry_module(kind)
    return m.is_valid_variant(variant_id, element_id)

# -- get_hyperparam_spec
def get_hyperparam_spec(kind: str, hyperparam_name: str, variant_id: Optional[str] = None, element_id: Optional[str] = None) -> Any:
    m = _get_registry_module(kind)
    return m.get_hyperparam_spec(hyperparam_name, variant_id, element_id)

# -- get_available_hyperparams
def get_available_hyperparams(kind: str, variant_id: Optional[str] = None, element_id: Optional[str] = None, structured: bool = False) -> Any:
    m = _get_registry_module(kind)
    return m.get_available_hyperparams(variant_id, element_id, structured)
