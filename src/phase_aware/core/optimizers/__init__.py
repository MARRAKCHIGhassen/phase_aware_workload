# -*- coding: utf-8 -*-
"""
Optimizers Package.
===================

Auto-discovers optimizer definition modules in this package and builds 
registries for specifications, factories, and modules. This entry point 
enables dynamic access to optimizer elements, variants, and sub-components.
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

semantic_logger.info(f"Initializing optimizer registries for package: {_PACKAGE_NAME}")
debug_logger.debug("Starting auto-discovery of optimizer modules...")

# Auto-discovery and registration process
__registries = build_elements_meta_data(
    {
        name: validate_and_extract_element(name, module)
        for name, module in discover_modules(_PACKAGE_NAME, __file__).items()
    }
)

OPTIMIZER_SPECS: Final[Dict[str, ElementSpec]] = __registries["specs"]
OPTIMIZER_FACTORIES: Final[Dict[str, Any]] = __registries["factories"]
OPTIMIZER_MODULES: Final[Dict[str, Any]] = __registries["modules"]

debug_logger.debug(f"Registries built. Found {len(OPTIMIZER_SPECS)} optimizer elements.")
semantic_logger.info("Optimizer package registries successfully populated.")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# COMPONENT DELEGATES
# ---------------------------------------------------------------------

# -- get_component_spec
def get_component_spec(component_id: str) -> ComponentSpec:
    """
    Retrieves the specification for an optimizer sub-component.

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
    debug_logger.debug(f"Delegating optimizer component spec retrieval for: {component_id}")
    from .components import get_component_spec
    return get_component_spec(component_id)


# -- get_component_factory
def get_component_factory(component_id: str) -> Any:
    """
    Retrieves the factory function for an optimizer sub-component.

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
    debug_logger.debug(f"Delegating optimizer component factory retrieval for: {component_id}")
    from .components import get_component_factory
    return get_component_factory(component_id)


# -- get_component_module
def get_component_module(component_id: str) -> Any:
    """
    Retrieves the module containing the optimizer component definition.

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
    debug_logger.debug(f"Delegating optimizer component module retrieval for: {component_id}")
    from .components import get_component_module
    return get_component_module(component_id)


# -- get_available_components
def get_available_components() -> List[str]:
    """
    Lists all available optimizer component IDs in the registry.

    Returns
    -------
    List[str]
        A list of registered component identifiers.
    """
    # ------------------------------------------------
    debug_logger.debug("Retrieving list of all available optimizer components.")
    from .components import get_available_components
    return get_available_components()


# -- is_valid_component
def is_valid_component(component_id: str) -> bool:
    """
    Checks if an optimizer component exists in the registry.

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
    debug_logger.debug(f"Validating optimizer component existence: {component_id}")
    from .components import is_valid_component
    return is_valid_component(component_id)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# ELEMENT ACCESSORS
# ---------------------------------------------------------------------

# -- get_element_spec
def get_element_spec(element_id: str) -> ElementSpec:
    """
    Retrieves the specification for a primary optimizer element.

    Parameters
    ----------
    element_id : str
        The unique identifier for the optimizer element (e.g., 'adam').

    Returns
    -------
    ElementSpec
        The specification object from the OPTIMIZER_SPECS registry.

    Raises
    ------
    ValueError
        If the element_id is not found in the registry.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Accessing registry for optimizer element spec: {element_id}")
    
    if element_id not in OPTIMIZER_SPECS:
        semantic_logger.error(f"Optimizer element lookup failed: {element_id}")
        raise ValueError(f"Optimizer Element '{element_id}' not found in registry.")
    
    return OPTIMIZER_SPECS[element_id]


# -- get_element_factory
def get_element_factory(element_id: str) -> Any:
    """
    Retrieves the factory callable for a primary optimizer element.

    Parameters
    ----------
    element_id : str
        The unique identifier for the optimizer element.

    Returns
    -------
    Any
        The factory function from the OPTIMIZER_FACTORIES registry.

    Raises
    ------
    ValueError
        If the element_id is not found in the registry.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Accessing registry for optimizer element factory: {element_id}")
    
    if element_id not in OPTIMIZER_FACTORIES:
        semantic_logger.error(f"Optimizer factory lookup failed: {element_id}")
        raise ValueError(f"Optimizer Factory '{element_id}' not found in registry.")
    
    return OPTIMIZER_FACTORIES[element_id]


# -- get_element_module
def get_element_module(element_id: str) -> Any:
    """
    Retrieves the source module for a primary optimizer element.

    Parameters
    ----------
    element_id : str
        The unique identifier for the optimizer element.

    Returns
    -------
    Any
        The module object from the OPTIMIZER_MODULES registry.

    Raises
    ------
    ValueError
        If the element_id is not found in the registry.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Accessing registry for optimizer element module: {element_id}")
    
    if element_id not in OPTIMIZER_MODULES:
        semantic_logger.error(f"Optimizer module lookup failed: {element_id}")
        raise ValueError(f"Optimizer Module '{element_id}' not found.")
    
    return OPTIMIZER_MODULES[element_id]


# -- get_available_elements
def get_available_elements() -> List[str]:
    """
    Lists all registered optimizer element IDs.

    Returns
    -------
    List[str]
        A list of keys from the OPTIMIZER_SPECS registry.
    """
    # ------------------------------------------------
    debug_logger.debug("Fetching list of all registered optimizer elements.")
    return list(OPTIMIZER_SPECS.keys())


# -- is_valid_element
def is_valid_element(element_id: str) -> bool:
    """
    Verifies if an optimizer element ID exists in the registry.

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
    debug_logger.debug(f"Verifying validity of optimizer element: {element_id}")
    return element_id in OPTIMIZER_SPECS

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# VARIANT LOGIC
# ---------------------------------------------------------------------

# -- get_variant_spec
def get_variant_spec(variant_id: str, element_id: Optional[str] = None)-> Optional[VariantSpec]:
    """
    Retrieves the specification for a specific optimizer variant.

    Performs a scoped search if element_id is provided, otherwise performs 
    a global search with safety checks for ambiguity.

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
        If element_id is None and the variant_id is found in multiple elements.
    """
    # ------------------------------------------------

    # 1. Scoped Search Logic
    if element_id is not None:
        debug_logger.debug(f"Performing scoped optimizer variant search for '{variant_id}' in '{element_id}'")
        if element_id not in OPTIMIZER_SPECS: 
            return None
        spec = OPTIMIZER_SPECS[element_id]
        return spec.variants.get(variant_id) if spec.variants else None
    
    # 2. Global Search with Ambiguity Check
    debug_logger.debug(f"Performing global optimizer variant search for '{variant_id}'")
    matching_specs = []
    parent_elements = []

    for eid, spec in OPTIMIZER_SPECS.items():
        if spec.variants and variant_id in spec.variants:
            matching_specs.append(spec.variants[variant_id])
            parent_elements.append(eid)

    # 3. Result Handling
    if len(matching_specs) == 0:
        debug_logger.debug(f"No optimizer variant matches found for '{variant_id}'")
        return None
    
    if len(matching_specs) > 1:
        semantic_logger.error(f"Ambiguity detected: Variant '{variant_id}' found in multiple elements: {parent_elements}")
        raise ValueError(
            f"Ambiguous variant ID '{variant_id}' found in multiple elements: {parent_elements}. "
            f"Please specify 'element_id' to disambiguate."
        )
    
    return matching_specs[0]


# -- get_element_id_by_variant
def get_element_id_by_variant(variant_id: str) -> Optional[str]:
    """
    Finds which optimizer Element ID owns a specific variant ID.

    Parameters
    ----------
    variant_id : str
        The variant identifier to look up.

    Returns
    -------
    Optional[str]
        The ID of the parent element if a unique match is found, otherwise None.

    Raises
    ------
    ValueError
        If the variant ID belongs to multiple optimizer elements.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Performing reverse lookup for variant ID: {variant_id}")
    matches = []
    for eid, spec in OPTIMIZER_SPECS.items():
        if spec.variants and variant_id in spec.variants:
            matches.append(eid)
            
    if len(matches) == 0: 
        debug_logger.debug(f"No parent element found for variant: {variant_id}")
        return None
    
    if len(matches) > 1:
        semantic_logger.error(f"Ambiguous reverse lookup for variant '{variant_id}': {matches}")
        raise ValueError(
            f"Ambiguous variant ID '{variant_id}' belongs to multiple elements: {matches}. "
            f"Cannot determine unique element ID."
        )
        
    return matches[0]


# -- get_variant_module
def get_variant_module(variant_id: str, element_id: Optional[str]) -> Any:
    """
    Retrieves the source module for a specific optimizer variant.

    Parameters
    ----------
    variant_id : str
        The variant identifier.
    element_id : Optional[str]
        The parent element identifier.

    Returns
    -------
    Any
        The module object, or None if the variant/element is invalid.
    """
    # ------------------------------------------------
    
    # 1. Resolve element ID
    if element_id is None:
        debug_logger.debug(f"Resolving parent element for variant '{variant_id}' for module retrieval.")
        element_id = get_element_id_by_variant(variant_id)
        if element_id is None:
            return None
    
    # 2. Extract module
    if is_valid_variant(variant_id, element_id):
        debug_logger.debug(f"Extracting module for element '{element_id}' associated with variant '{variant_id}'")
        return get_element_module(element_id)
    return None


# -- get_available_variants
def get_available_variants(element_id: Optional[str] = None, structured: bool = False) -> Any:    
    """
    Lists available optimizer variants globally or for a specific element.

    Parameters
    ----------
    element_id : Optional[str], optional
        Limit results to this element.
    structured : bool, optional
        If True, returns a dictionary mapping element_id to variants.

    Returns
    -------
    Any
        List of variant IDs or structured dictionary.
    """
    # ------------------------------------------------

    # Case A: Specific Element
    if element_id is not None:
        debug_logger.debug(f"Listing variants for specific optimizer element: {element_id}")
        if element_id not in OPTIMIZER_SPECS:
            return {} if structured else []
        spec = OPTIMIZER_SPECS[element_id]
        variants = list(spec.variants.keys()) if (spec and spec.variants) else []
        return {element_id: variants} if structured else variants
    
    # Case B: Global Search
    debug_logger.debug(f"Listing all optimizer variants (Structured={structured})")
    if structured:
        results = {}
        for eid, spec in OPTIMIZER_SPECS.items():
            results[eid] = list(spec.variants.keys()) if spec.variants else []
        return results
    else:
        results_flat = []
        for spec in OPTIMIZER_SPECS.values():
            if spec.variants:
                results_flat.extend(spec.variants.keys())
        return list(set(results_flat)) 


# -- is_valid_variant
def is_valid_variant(variant_id: str, element_id: Optional[str] = None) -> bool:
    """
    Checks if a variant ID is valid within the optimizer registry.

    Parameters
    ----------
    variant_id : str
        The variant to check.
    element_id : Optional[str], optional
        Scope for validation.

    Returns
    -------
    bool
        True if valid, False otherwise.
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
    Searches for a hyperparameter definition within optimizer variants.

    Parameters
    ----------
    hyperparam_name : str
        The name of the hyperparameter to retrieve.
    variant_id : Optional[str], optional
        Optional variant scope.
    element_id : Optional[str], optional
        Optional element scope.

    Returns
    -------
    Any
        The hyperparameter specification if found, otherwise None.
    """
    # ------------------------------------------------

    # 1. Determine search scope
    debug_logger.debug(f"Searching for hyperparameter spec: {hyperparam_name}")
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

    # 2. Iterative search
    for eid in elements_to_search:
        if eid not in OPTIMIZER_SPECS: continue
        spec = OPTIMIZER_SPECS[eid]
        if not spec.variants: continue
        
        variants_to_check = [variant_id] if (variant_id and variant_id in spec.variants) else spec.variants.keys()
        
        for vid in variants_to_check:
            v_spec = spec.variants[vid]
            if v_spec.hyperparams:
                for hp in v_spec.hyperparams:
                    if hp.name == hyperparam_name:
                        debug_logger.debug(f"Hyperparameter '{hyperparam_name}' found in {eid}->{vid}")
                        return hp
    return None


# -- get_available_hyperparams
def get_available_hyperparams(variant_id: Optional[str] = None, element_id: Optional[str] = None, structured: bool = False) -> Any:    
    """
    Aggregates available hyperparameters for optimizers.

    Parameters
    ----------
    variant_id : Optional[str], optional
        Filter by variant.
    element_id : Optional[str], optional
        Filter by element.
    structured : bool, optional
        If True, returns hierarchical dictionary.

    Returns
    -------
    Any
        List of names or structured dictionary.
    """
    # ------------------------------------------------
    
    results_structured = {}
    results_flat = []

    # 1. Scope determination
    debug_logger.debug(f"Fetching available hyperparameters (Structured={structured})")
    if element_id is not None:
        if not is_valid_element(element_id):
            return {} if structured else []
        elements = [element_id]
    else:
        elements = get_available_elements()

    # 2. Aggregation
    for eid in elements:
        spec = OPTIMIZER_SPECS[eid]
        if not spec.variants:
            continue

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

    # 3. Results
    if structured:
        return results_structured
    return list(set(results_flat))