# -*- coding: utf-8 -*-
"""
Metrics Package.
===============

This package handles the auto-discovery of metric definition modules and 
maintains registries for specifications, factories, and source modules. 
It provides a unified interface for accessing evaluation metrics, their 
variants, and associated hyperparameters across the project.
"""

# ---------------------------------------------------------------------
# GLOBAL LIBRARIES
# ---------------------------------------------------------------------

from __future__ import annotations

import logging
from typing import Any, Dict, Final, List, Optional, Union

# ---------------------------------------------------------------------
# CUSTOM LIBRARIES
# ---------------------------------------------------------------------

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

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# REGISTRY INITIALIZATION
# ---------------------------------------------------------------------

_PACKAGE_NAME = __name__

semantic_logger.info(f"Initializing metrics registries for package: {_PACKAGE_NAME}")
debug_logger.debug("Starting auto-discovery of metric modules...")

# Auto-discovery and registration process
__registries = build_elements_meta_data(
    {
        name: validate_and_extract_element(name, module)
        for name, module in discover_modules(_PACKAGE_NAME, __file__).items()
    }
)

METRIC_SPECS: Final[Dict[str, ElementSpec]] = __registries["specs"]
METRIC_FACTORIES: Final[Dict[str, Any]] = __registries["factories"]
METRIC_MODULES: Final[Dict[str, Any]] = __registries["modules"]

debug_logger.debug(f"Registries built. Found {len(METRIC_SPECS)} metric elements.")
semantic_logger.info("Metrics package registries successfully populated.")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# COMPONENT DELEGATES
# ---------------------------------------------------------------------

# -- get_component_spec
def get_component_spec(component_id: str) -> ComponentSpec:
    """
    Retrieves the specification for a metric sub-component.

    Parameters
    ----------
    component_id : str
        The unique identifier for the component.

    Returns
    -------
    ComponentSpec
        The metadata specification for the requested component.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Delegating metric component spec retrieval for: {component_id}")
    from .components import get_component_spec
    return get_component_spec(component_id)


# -- get_component_factory
def get_component_factory(component_id: str) -> Any:
    """
    Retrieves the factory function for a metric sub-component.

    Parameters
    ----------
    component_id : str
        The unique identifier for the component.

    Returns
    -------
    Any
        The factory callable for the requested component.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Delegating metric component factory retrieval for: {component_id}")
    from .components import get_component_factory
    return get_component_factory(component_id)


# -- get_component_module
def get_component_module(component_id: str) -> Any:
    """
    Retrieves the module containing the metric component definition.

    Parameters
    ----------
    component_id : str
        The unique identifier for the component.

    Returns
    -------
    Any
        The python module object.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Delegating metric component module retrieval for: {component_id}")
    from .components import get_component_module
    return get_component_module(component_id)


# -- get_available_components
def get_available_components() -> List[str]:
    """
    Lists all available metric component IDs in the registry.

    Returns
    -------
    List[str]
        A list of registered component identifiers.
    """
    # ------------------------------------------------
    debug_logger.debug("Retrieving list of all available metric components.")
    from .components import get_available_components
    return get_available_components()


# -- is_valid_component
def is_valid_component(component_id: str) -> bool:
    """
    Checks if a metric component exists in the registry.

    Parameters
    ----------
    component_id : str
        The ID to validate.

    Returns
    -------
    bool
        True if the component is registered, False otherwise.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Validating metric component existence: {component_id}")
    from .components import is_valid_component
    return is_valid_component(component_id)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# ELEMENT ACCESSORS
# ---------------------------------------------------------------------

# -- get_element_spec
def get_element_spec(element_id: str) -> ElementSpec:
    """
    Retrieves the specification for a primary metric element.

    Parameters
    ----------
    element_id : str
        The unique identifier for the metric element.

    Returns
    -------
    ElementSpec
        The specification object from the METRIC_SPECS registry.

    Raises
    ------
    ValueError
        If the element_id is not found in the registry.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Accessing registry for metric element spec: {element_id}")
    
    if element_id not in METRIC_SPECS:
        semantic_logger.error(f"Metric element lookup failed: {element_id}")
        raise ValueError(f"Metric Element '{element_id}' not found in registry.")
    
    return METRIC_SPECS[element_id]


# -- get_element_factory
def get_element_factory(element_id: str) -> Any:
    """
    Retrieves the factory callable for a primary metric element.

    Parameters
    ----------
    element_id : str
        The unique identifier for the metric element.

    Returns
    -------
    Any
        The factory function from the METRIC_FACTORIES registry.

    Raises
    ------
    ValueError
        If the element_id is not found in the registry.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Accessing registry for metric factory: {element_id}")
    
    if element_id not in METRIC_FACTORIES:
        semantic_logger.error(f"Metric factory lookup failed: {element_id}")
        raise ValueError(f"Metric Factory '{element_id}' not found in registry.")
    
    return METRIC_FACTORIES[element_id]


# -- get_element_module
def get_element_module(element_id: str) -> Any:
    """
    Retrieves the source module for a primary metric element.

    Parameters
    ----------
    element_id : str
        The unique identifier for the metric element.

    Returns
    -------
    Any
        The module object from the METRIC_MODULES registry.

    Raises
    ------
    ValueError
        If the element_id is not found in the registry.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Accessing registry for metric module: {element_id}")
    
    if element_id not in METRIC_MODULES:
        semantic_logger.error(f"Metric module lookup failed: {element_id}")
        raise ValueError(f"Metric Module '{element_id}' not found.")
    
    return METRIC_MODULES[element_id]


# -- get_available_elements
def get_available_elements() -> List[str]:
    """
    Lists all registered metric element IDs.

    Returns
    -------
    List[str]
        A list of keys from the METRIC_SPECS registry.
    """
    # ------------------------------------------------
    debug_logger.debug("Fetching list of all registered metric elements.")
    return list(METRIC_SPECS.keys())


# -- is_valid_element
def is_valid_element(element_id: str) -> bool:
    """
    Verifies if a metric element ID exists in the registry.

    Parameters
    ----------
    element_id : str
        The ID to check.

    Returns
    -------
    bool
        True if present, False otherwise.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Verifying validity of metric element: {element_id}")
    return element_id in METRIC_SPECS

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# VARIANT LOGIC
# ---------------------------------------------------------------------

# -- get_variant_spec
def get_variant_spec(variant_id: str, element_id: Optional[str] = None)-> Optional[VariantSpec]:
    """
    Retrieves the specification for a specific metric variant.

    This function performs either a scoped search (within a provided element) 
    or a global search across all registered metric elements.

    Parameters
    ----------
    variant_id : str
        The ID of the variant to retrieve.
    element_id : Optional[str], optional
        The specific element to search within. If None, a global search is performed.

    Returns
    -------
    Optional[VariantSpec]
        The specification if found, otherwise None.

    Raises
    ------
    ValueError
        If element_id is None and the variant_id is found in multiple elements 
        (Ambiguity Check).
    """
    # ------------------------------------------------

    # 1. Scoped Search Logic
    if element_id is not None:
        debug_logger.debug(f"Performing scoped metric variant search for '{variant_id}' in '{element_id}'")
        if element_id not in METRIC_SPECS: 
            return None
        spec = METRIC_SPECS[element_id]
        return spec.variants.get(variant_id) if spec.variants else None
    
    # 2. Global Search Logic with Ambiguity Check
    debug_logger.debug(f"Performing global metric variant search for '{variant_id}'")
    matching_specs = []
    parent_elements = []

    for eid, spec in METRIC_SPECS.items():
        if spec.variants and variant_id in spec.variants:
            matching_specs.append(spec.variants[variant_id])
            parent_elements.append(eid)

    # 3. Result Handling
    if len(matching_specs) == 0:
        debug_logger.debug(f"No metric variant matches found for '{variant_id}'")
        return None
    
    if len(matching_specs) > 1:
        semantic_logger.error(f"Ambiguity detected: Variant '{variant_id}' found in {parent_elements}")
        raise ValueError(
            f"Ambiguous variant ID '{variant_id}' found in multiple elements: {parent_elements}. "
            f"Please specify 'element_id' to disambiguate."
        )
    
    return matching_specs[0]


# -- get_element_id_by_variant
def get_element_id_by_variant(variant_id: str) -> Optional[str]:
    """
    Identifies the parent Metric Element ID that owns a specific variant.

    Parameters
    ----------
    variant_id : str
        The variant ID to look up.

    Returns
    -------
    Optional[str]
        The ID of the parent element if a unique match is found, otherwise None.

    Raises
    ------
    ValueError
        If the variant ID belongs to multiple metric elements.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Reverse lookup: Finding parent metric element for variant '{variant_id}'")
    matches = []
    for eid, spec in METRIC_SPECS.items():
        if spec.variants and variant_id in spec.variants:
            matches.append(eid)
            
    if len(matches) == 0: 
        return None
    
    if len(matches) > 1:
        semantic_logger.error(f"Ambiguous reverse lookup for metric variant '{variant_id}': {matches}")
        raise ValueError(
            f"Ambiguous variant ID '{variant_id}' belongs to multiple elements: {matches}. "
            f"Cannot determine unique element ID."
        )
        
    return matches[0]


# -- get_variant_module
def get_variant_module(variant_id: str, element_id: Optional[str]) -> Any:
    """
    Retrieves the source module associated with a specific metric variant.

    Parameters
    ----------
    variant_id : str
        The variant identifier.
    element_id : Optional[str]
        The parent element ID. Resolved automatically if None.

    Returns
    -------
    Any
        The python module containing the variant definition.
    """
    # ------------------------------------------------
    
    # 1. Resolve element ID
    if element_id is None:
        debug_logger.debug(f"Resolving element ID for metric variant '{variant_id}' for module retrieval.")
        element_id = get_element_id_by_variant(variant_id)
        if element_id is None:
            return None
    
    # 2. Verification and Extraction
    if is_valid_variant(variant_id, element_id):
        debug_logger.debug(f"Retrieving source module for metric element: {element_id}")
        return get_element_module(element_id)
    return None


# -- get_available_variants
def get_available_variants(element_id: Optional[str] = None, structured: bool = False) -> Any:    
    """
    Lists available metric variants globally or for a specific element.

    Parameters
    ----------
    element_id : Optional[str], optional
        Limit results to this metric element.
    structured : bool, optional
        If True, returns a dictionary mapping element_id to variant lists. 
        If False, returns a unique set of variant IDs.

    Returns
    -------
    Any
        List of strings or Dictionary depending on the 'structured' flag.
    """
    # ------------------------------------------------

    # Case A: Specific Element Requested
    if element_id is not None:
        debug_logger.debug(f"Fetching variants for specific metric element: {element_id}")
        if element_id not in METRIC_SPECS:
            return {} if structured else []
        spec = METRIC_SPECS[element_id]
        variants = list(spec.variants.keys()) if (spec and spec.variants) else []
        return {element_id: variants} if structured else variants
    
    # Case B: Global Search
    debug_logger.debug(f"Fetching global metric variants (Structured={structured})")
    if structured:
        results = {}
        for eid, spec in METRIC_SPECS.items():
            results[eid] = list(spec.variants.keys()) if spec.variants else []
        return results
    else:
        results_flat = []
        for spec in METRIC_SPECS.values():
            if spec.variants:
                results_flat.extend(spec.variants.keys())
        return list(set(results_flat))


# -- is_valid_variant
def is_valid_variant(variant_id: str, element_id: Optional[str] = None) -> bool:
    """
    Checks if a metric variant ID is valid.

    Parameters
    ----------
    variant_id : str
        The variant to check.
    element_id : Optional[str], optional
        The scope of the check.

    Returns
    -------
    bool
        True if valid.
    """
    # ------------------------------------------------
    spec = get_variant_spec(variant_id, element_id)
    return spec is not None

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# HYPERPARAMETER LOGIC
# ---------------------------------------------------------------------

# -- get_hyperparam_spec
def get_hyperparam_spec(hyperparam_name: str, variant_id: Optional[str] = None, element_id: Optional[str] = None) -> Any:
    """
    Searches for a hyperparameter definition across metric registries.

    Parameters
    ----------
    hyperparam_name : str
        The name of the hyperparameter to find.
    variant_id : Optional[str], optional
        Variant hint to narrow the search scope.
    element_id : Optional[str], optional
        Element hint to narrow the search scope.

    Returns
    -------
    Any
        The hyperparameter specification if found, otherwise None.
    """
    # ------------------------------------------------

    # 1. Determine search scope
    debug_logger.debug(f"Searching for metric hyperparameter '{hyperparam_name}'...")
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

    # 2. Iterate through determined scope
    for eid in elements_to_search:
        if eid not in METRIC_SPECS: continue
        spec = METRIC_SPECS[eid]
        if not spec.variants: continue
        
        # Determine variant iteration list
        variants_to_check = [variant_id] if (variant_id and variant_id in spec.variants) else spec.variants.keys()
        
        for vid in variants_to_check:
            v_spec = spec.variants[vid]
            if v_spec.hyperparams:
                for hp in v_spec.hyperparams:
                    if hp.name == hyperparam_name:
                        debug_logger.debug(f"Found hyperparameter '{hyperparam_name}' in metric variant '{vid}'")
                        return hp
    return None


# -- get_available_hyperparams
def get_available_hyperparams(variant_id: Optional[str] = None, element_id: Optional[str] = None, structured: bool = False) -> Any:    
    """
    Aggregates all available metric hyperparameters within a given scope.

    Parameters
    ----------
    variant_id : Optional[str], optional
        Filter by specific metric variant.
    element_id : Optional[str], optional
        Filter by specific metric element.
    structured : bool, optional
        If True, returns hierarchical dict {element: {variant: [hps]}}.

    Returns
    -------
    Any
        List of names or Structured Dictionary.
    """
    # ------------------------------------------------
    
    results_structured = {}
    results_flat = []

    # 1. Scope determination
    debug_logger.debug(f"Fetching available metric hyperparameters (Structured={structured})")
    if element_id is not None:
        if not is_valid_element(element_id):
            return {} if structured else []
        elements = [element_id]
    else:
        elements = get_available_elements()

    # 2. Iterative Aggregation
    for eid in elements:
        spec = METRIC_SPECS[eid]
        if not spec.variants:
            continue

        # Variant determination
        if variant_id is not None:
            variants = [variant_id] if variant_id in spec.variants else []
        else:
            variants = list(spec.variants.keys())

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

    # 3. Final Formatting
    if structured:
        return results_structured
    return list(set(results_flat))