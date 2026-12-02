# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Data Package
=============================================================

This package serves as the central registry for all data-related elements, 
including datasets and their associated components. It provides automated 
discovery of dataset modules and manages the retrieval of Element, Variant, 
and Hyperparameter specifications.
"""

# -------------------------------------------------------------------------------------------------------------------

# IMPORTS
from __future__ import annotations

import logging
from typing import Any, Dict, Final, List, Optional
from ...utils._internal.core import ComponentSpec, ElementSpec, VariantSpec

from ...utils._internal.package_manager import (
    discover_modules,
    validate_and_extract_element,
    build_elements_meta_data
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# LOGGERS
# ---------------------------------------------------------------------

debug_logger = logging.getLogger(f"{__name__.split('.')[0]}.debug")
semantic_logger = logging.getLogger(f"{__name__.split('.')[0]}.semantic")

# ---------------------------------------------------------------------
# REGISTRATION
# ---------------------------------------------------------------------

_PACKAGE_NAME = __name__

# Auto-discovery and metadata building for Dataset Elements
__registries = build_elements_meta_data(
    {
        name: validate_and_extract_element(name, module)
        for name, module in discover_modules(_PACKAGE_NAME, __file__).items()
    }
)

DATA_SPECS: Final[Dict[str, ElementSpec]] = __registries["specs"]
DATA_FACTORIES: Final[Dict[str, Any]] = __registries["factories"]
DATA_MODULES: Final[Dict[str, Any]] = __registries["modules"]

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# COMPONENT ACCESSORS
# ---------------------------------------------------------------------

# -- get_component_spec
def get_component_spec(component_id: str) -> ComponentSpec:
    """
    Retrieves the specification for a data component (e.g., augmentation).

    Parameters
    ----------
    component_id : str
        The unique identifier for the component.

    Returns
    -------
    ComponentSpec
        The metadata specification.
    """
    # ------------------------------------------------
    from .components import get_component_spec
    return get_component_spec(component_id)


# -- get_component_factory
def get_component_factory(component_id: str) -> Any:
    """
    Retrieves the factory constructor for a data component.

    Parameters
    ----------
    component_id : str
        The identifier for the component factory.

    Returns
    -------
    Any
        The callable factory.
    """
    # ------------------------------------------------
    from .components import get_component_factory
    return get_component_factory(component_id)


# -- get_component_module
def get_component_module(component_id: str) -> Any:
    """
    Retrieves the module object where a component is defined.

    Parameters
    ----------
    component_id : str
        The identifier for the component.

    Returns
    -------
    Any
        The Python module.
    """
    # ------------------------------------------------
    from .components import get_component_module
    return get_component_module(component_id)


# -- get_available_components
def get_available_components() -> List[str]:
    """Lists all registered data component IDs."""
    # ------------------------------------------------
    from .components import get_available_components
    return get_available_components()


# -- is_valid_component
def is_valid_component(component_id: str) -> bool:
    """Checks if a component ID exists in the registry."""
    # ------------------------------------------------
    from .components import is_valid_component
    return is_valid_component(component_id)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# ELEMENT ACCESSORS (DATASETS)
# ---------------------------------------------------------------------

# -- get_element_spec
def get_element_spec(element_id: str) -> ElementSpec:
    """
    Retrieves the specification for a dataset element.

    Parameters
    ----------
    element_id : str
        The identifier for the dataset (e.g., 'bsd', 'isic').

    Returns
    -------
    ElementSpec
        The dataset element specification.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Retrieving ElementSpec for: {element_id}")
    if element_id not in DATA_SPECS:
        raise ValueError(f"Data Element '{element_id}' not found in registry.")
    return DATA_SPECS[element_id]


# -- get_element_factory
def get_element_factory(element_id: str) -> Any:
    """Retrieves the factory for a dataset element."""
    # ------------------------------------------------
    if element_id not in DATA_FACTORIES:
        raise ValueError(f"Data Factory '{element_id}' not found in registry.")
    return DATA_FACTORIES[element_id]


# -- get_element_module
def get_element_module(element_id: str) -> Any:
    """Retrieves the module containing a dataset element."""
    # ------------------------------------------------
    if element_id not in DATA_MODULES:
        raise ValueError(f"Data Module '{element_id}' not found.")
    return DATA_MODULES[element_id]


# -- get_available_elements
def get_available_elements() -> List[str]:
    """Lists all registered dataset element IDs."""
    # ------------------------------------------------
    return list(DATA_SPECS.keys())


# -- is_valid_element
def is_valid_element(element_id: str) -> bool:
    """Verifies if a dataset element ID is valid."""
    # ------------------------------------------------
    debug_logger.debug(f"Validating element ID: {element_id}")
    return element_id in DATA_SPECS

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# VARIANT ACCESSORS
# ---------------------------------------------------------------------

# -- get_variant_spec
def get_variant_spec(variant_id: str, element_id: Optional[str] = None)-> Optional[VariantSpec]:
    """
    Retrieves a VariantSpec with support for global and scoped searches.

    Parameters
    ----------
    variant_id : str
        The unique ID of the variant.
    element_id : Optional[str], default=None
        If provided, limits the search to a specific dataset element.

    Returns
    -------
    Optional[VariantSpec]
        The found variant spec or None.
    """
    # ------------------------------------------------

    # 1. Scoped Search
    if element_id is not None:
        if element_id not in DATA_SPECS:
            debug_logger.warning(f"Scoped search failed: Element {element_id} unknown.")
            return None
        spec = DATA_SPECS[element_id]
        return spec.variants.get(variant_id) if spec.variants else None
    
    # 2. Global Search with Ambiguity Check
    matching_specs = []
    parent_elements = []

    for eid, spec in DATA_SPECS.items():
        if spec.variants and variant_id in spec.variants:
            matching_specs.append(spec.variants[variant_id])
            parent_elements.append(eid)

    if len(matching_specs) == 0:
        debug_logger.debug(f"Global search for variant '{variant_id}' returned no results.")
        return None
    
    if len(matching_specs) > 1:
        semantic_logger.error(f"Ambiguity detected for variant '{variant_id}' across: {parent_elements}")
        raise ValueError(
            f"Ambiguous variant ID '{variant_id}' found in multiple elements: {parent_elements}. "
            f"Please specify 'element_id' to disambiguate."
        )
    
    return matching_specs[0]


# -- get_element_id_by_variant
def get_element_id_by_variant(variant_id: str) -> Optional[str]:
    """
    Finds the Element ID that owns a given Variant ID.

    Parameters
    ----------
    variant_id : str
        The variant identifier to look up.

    Returns
    -------
    Optional[str]
        The parent Element ID if found.
    """
    # ------------------------------------------------
    matches = []
    for eid, spec in DATA_SPECS.items():
        if spec.variants and variant_id in spec.variants:
            matches.append(eid)
            
    if len(matches) == 0: 
        return None
    
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous variant ID '{variant_id}' belongs to multiple elements: {matches}."
        )
        
    return matches[0]


# -- get_variant_module
def get_variant_module(variant_id: str, element_id: Optional[str]) -> Any:
    """Retrieves the module associated with a specific variant."""
    # ------------------------------------------------
    if element_id is None:
        element_id = get_element_id_by_variant(variant_id)
        if element_id is None:
            return None
    
    if is_valid_variant(variant_id, element_id):
        return get_element_module(element_id)
    return None


# -- get_available_variants
def get_available_variants(element_id: Optional[str] = None, structured: bool = False) -> Any:    
    """
    Lists available variants across all or specific elements.

    Parameters
    ----------
    element_id : Optional[str]
        Optional filter for a specific element.
    structured : bool, default=False
        If True, returns a mapping of element_id -> variant_ids.
    """
    # ------------------------------------------------

    if element_id is not None:
        if element_id not in DATA_SPECS:
            return {} if structured else []
        spec = DATA_SPECS[element_id]
        variants = list(spec.variants.keys()) if (spec and spec.variants) else []
        return {element_id: variants} if structured else variants
    
    if structured:
        return {eid: list(spec.variants.keys()) if spec.variants else [] for eid, spec in DATA_SPECS.items()}
    
    results_flat = []
    for spec in DATA_SPECS.values():
        if spec.variants:
            results_flat.extend(spec.variants.keys())
    return list(set(results_flat))


# -- is_valid_variant
def is_valid_variant(variant_id: str, element_id: Optional[str] = None) -> bool:
    """Checks if a variant ID is valid within the current context."""
    # ------------------------------------------------
    spec = get_variant_spec(variant_id, element_id)
    return spec is not None

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# HYPERPARAMETER ACCESSORS
# ---------------------------------------------------------------------

# -- get_hyperparam_spec
def get_hyperparam_spec(hyperparam_name: str, variant_id: Optional[str] = None, element_id: Optional[str] = None) -> Any:
    """
    Searches for a hyperparameter definition within variants.

    Parameters
    ----------
    hyperparam_name : str
        The name of the hyperparameter to find.
    variant_id : Optional[str]
        Scope the search to this variant.
    element_id : Optional[str]
        Scope the search to this element.
    """
    # ------------------------------------------------

    # 1. Determine search scope
    if element_id:
        elements_to_search = [element_id]
    elif variant_id:
        try:
            found_eid = get_element_id_by_variant(variant_id)
            elements_to_search = [found_eid] if found_eid else get_available_elements()
        except ValueError:
            elements_to_search = get_available_elements()
    else:
        elements_to_search = get_available_elements()

    # 2. Iterate and search
    for eid in elements_to_search:
        if eid not in DATA_SPECS: continue
        spec = DATA_SPECS[eid]
        if not spec.variants: continue
        
        variants_to_check = [variant_id] if (variant_id and variant_id in spec.variants) else spec.variants.keys()
        
        for vid in variants_to_check:
            v_spec = spec.variants[vid]
            if v_spec.hyperparams:
                for hp in v_spec.hyperparams:
                    if hp.name == hyperparam_name:
                        return hp
    return None


# -- get_available_hyperparams
def get_available_hyperparams(variant_id: Optional[str] = None, element_id: Optional[str] = None, structured: bool = False) -> Any:    
    """Lists hyperparameter names associated with elements/variants."""
    # ------------------------------------------------
    
    results_structured = {}
    results_flat = []

    elements = [element_id] if element_id is not None else get_available_elements()

    for eid in elements:
        if not is_valid_element(eid): continue
        spec = DATA_SPECS[eid]
        if not spec.variants: continue

        variants = [variant_id] if (variant_id and variant_id in spec.variants) else list(spec.variants.keys())

        element_hps = {}
        for vid in variants:
            vspec = spec.variants[vid]
            hps = [hp.name for hp in vspec.hyperparams] if vspec.hyperparams else []
            if structured:
                element_hps[vid] = hps
            else:
                results_flat.extend(hps)
        
        if structured and element_hps:
            results_structured[eid] = element_hps

    return results_structured if structured else list(set(results_flat))