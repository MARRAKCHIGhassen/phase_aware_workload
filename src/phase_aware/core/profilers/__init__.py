# -*- coding: utf-8 -*-
"""
Models package.
==============

Auto-discovers model definition modules in this package and builds
registries of:
    - PROFILER_SPECS: model_id -> ElementSpec
    - PROFILER_FACTORIES: model_id -> callable (nn.Module factory)
    - PROFILER_MODULES: model_id -> module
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

semantic_logger.info(f"Initializing model registries for package: {_PACKAGE_NAME}")
debug_logger.debug("Starting auto-discovery of model modules...")

# Auto-discovery and registration process
__registries = build_elements_meta_data(
    {
        name: validate_and_extract_element(name, module)
        for name, module in discover_modules(_PACKAGE_NAME, __file__).items()
    }
)

# Registry Exports
PROFILER_SPECS: Final[Dict[str, ElementSpec]] = __registries["specs"]
PROFILER_FACTORIES: Final[Dict[str, Any]] = __registries["factories"]
PROFILER_MODULES: Final[Dict[str, Any]] = __registries["modules"]

debug_logger.debug(f"Registries built. Found {len(PROFILER_SPECS)} elements.")
semantic_logger.info("Model package registries successfully populated.")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# COMPONENT DELEGATES
# ---------------------------------------------------------------------

# -- get_component_spec
def get_component_spec(component_id: str) -> ComponentSpec:
    """
    Retrieves the specification for a sub-component.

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

    debug_logger.debug(f"Delegating component spec retrieval for: {component_id}")
    from .components import get_component_spec
    return get_component_spec(component_id)


# -- get_component_factory
def get_component_factory(component_id: str) -> Any:
    """
    Retrieves the factory function for a sub-component.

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

    debug_logger.debug(f"Delegating component factory retrieval for: {component_id}")
    from .components import get_component_factory
    return get_component_factory(component_id)


# -- get_component_module
def get_component_module(component_id: str) -> Any:
    """
    Retrieves the module containing the component definition.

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

    debug_logger.debug(f"Delegating component module retrieval for: {component_id}")
    from .components import get_component_module
    return get_component_module(component_id)


# -- get_available_components
def get_available_components() -> List[str]:
    """
    Lists all available component IDs in the registry.

    Returns
    -------
    List[str]
        A list of registered component identifiers.
    """
    # ------------------------------------------------

    debug_logger.debug("Retrieving list of all available components.")
    from .components import get_available_components
    return get_available_components()


# -- is_valid_component
def is_valid_component(component_id: str) -> bool:
    """
    Checks if a component exists in the registry.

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

    debug_logger.debug(f"Validating component existence: {component_id}")
    from .components import is_valid_component
    return is_valid_component(component_id)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# ELEMENT ACCESSORS
# ---------------------------------------------------------------------

# -- get_element_spec
def get_element_spec(element_id: str) -> ElementSpec:
    """
    Retrieves the specification for a primary model element.

    Parameters
    ----------
    element_id : str
        The unique identifier for the model element.

    Returns
    -------
    ElementSpec
        The specification object from the PROFILER_SPECS registry.

    Raises
    ------
    ValueError
        If the element_id is not found in the registry.
    """
    # ------------------------------------------------

    debug_logger.debug(f"Accessing registry for element spec: {element_id}")
    
    if element_id not in PROFILER_SPECS:
        semantic_logger.error(f"Element lookup failed: {element_id}")
        raise ValueError(f"Profiler Element '{element_id}' not found in registry.")
    
    return PROFILER_SPECS[element_id]


# -- get_element_factory
def get_element_factory(element_id: str) -> Any:
    """
    Retrieves the factory callable for a primary model element.

    Parameters
    ----------
    element_id : str
        The unique identifier for the model element.

    Returns
    -------
    Any
        The factory function from the PROFILER_FACTORIES registry.

    Raises
    ------
    ValueError
        If the element_id is not found in the registry.
    """
    # ------------------------------------------------

    debug_logger.debug(f"Accessing registry for element factory: {element_id}")
    
    if element_id not in PROFILER_FACTORIES:
        semantic_logger.error(f"Factory lookup failed: {element_id}")
        raise ValueError(f"Profiler Factory '{element_id}' not found in registry.")
    
    return PROFILER_FACTORIES[element_id]


# -- get_element_module
def get_element_module(element_id: str) -> Any:
    """
    Retrieves the source module for a primary model element.

    Parameters
    ----------
    element_id : str
        The unique identifier for the model element.

    Returns
    -------
    Any
        The module object from the PROFILER_MODULES registry.

    Raises
    ------
    ValueError
        If the element_id is not found in the registry.
    """
    # ------------------------------------------------

    debug_logger.debug(f"Accessing registry for element module: {element_id}")
    
    if element_id not in PROFILER_MODULES:
        semantic_logger.error(f"Module lookup failed: {element_id}")
        raise ValueError(f"Profiler Module '{element_id}' not found.")
    
    return PROFILER_MODULES[element_id]


# -- get_available_elements
def get_available_elements() -> List[str]:
    """
    Lists all registered model element IDs.

    Returns
    -------
    List[str]
        A list of keys from the PROFILER_SPECS registry.
    """
    # ------------------------------------------------

    debug_logger.debug("Fetching list of all registered elements.")
    return list(PROFILER_SPECS.keys())


# -- is_valid_element
def is_valid_element(element_id: str) -> bool:
    """
    Verifies if an element ID exists in the registry.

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

    debug_logger.debug(f"Verifying validity of element: {element_id}")
    return element_id in PROFILER_SPECS

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# VARIANT LOGIC
# ---------------------------------------------------------------------

# -- get_variant_spec
def get_variant_spec(variant_id: str, element_id: Optional[str] = None)-> Optional[VariantSpec]:
    """
    Retrieves the specification for a specific model variant.

    This function performs either a scoped search (within a provided element) 
    or a global search across all registered elements.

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
        debug_logger.debug(f"Performing scoped variant search for '{variant_id}' in '{element_id}'")
        if element_id not in PROFILER_SPECS: 
            return None
        spec = PROFILER_SPECS[element_id]
        return spec.variants.get(variant_id) if spec.variants else None
    
    # 2. Global Search Logic
    debug_logger.debug(f"Performing global variant search for '{variant_id}'")
    matching_specs = []
    parent_elements = []

    for eid, spec in PROFILER_SPECS.items():
        if spec.variants and variant_id in spec.variants:
            matching_specs.append(spec.variants[variant_id])
            parent_elements.append(eid)

    # 3. Result Handling and Ambiguity Check
    if len(matching_specs) == 0:
        debug_logger.debug(f"No variant matches found for '{variant_id}'")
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
    Identifies the parent Element ID that owns a specific variant.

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
        If the variant ID belongs to multiple elements.
    """
    # ------------------------------------------------

    debug_logger.debug(f"Reverse lookup: Finding parent element for variant '{variant_id}'")
    matches = []
    for eid, spec in PROFILER_SPECS.items():
        if spec.variants and variant_id in spec.variants:
            matches.append(eid)
            
    if len(matches) == 0: 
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
    Retrieves the module associated with a specific variant.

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
        debug_logger.debug(f"Resolving element ID for variant '{variant_id}' for module retrieval.")
        element_id = get_element_id_by_variant(variant_id)
        if element_id is None:
            return None
    
    # 2. Verification and Extraction
    if is_valid_variant(variant_id, element_id):
        debug_logger.debug(f"Retrieving module for element: {element_id}")
        return get_element_module(element_id)
    return None


# -- get_available_variants
def get_available_variants(element_id: Optional[str] = None, structured: bool = False) -> Any:    
    """
    Lists available variants globally or for a specific element.

    Parameters
    ----------
    element_id : Optional[str], optional
        Limit results to this element.
    structured : bool, optional
        If True, returns a dictionary mapping element_id to variant lists. 
        If False, returns a flat list of unique variant IDs.

    Returns
    -------
    Any
        List of strings or Dictionary depending on the 'structured' flag.
    """
    # ------------------------------------------------

    # Case A: Specific Element Requested
    if element_id is not None:
        debug_logger.debug(f"Fetching variants for specific element: {element_id}")
        if element_id not in PROFILER_SPECS:
            return {} if structured else []
        spec = PROFILER_SPECS[element_id]
        variants = list(spec.variants.keys()) if (spec and spec.variants) else []
        return {element_id: variants} if structured else variants
    
    # Case B: Global Search
    debug_logger.debug(f"Fetching global variants (Structured={structured})")
    if structured:
        results = {}
        for eid, spec in PROFILER_SPECS.items():
            results[eid] = list(spec.variants.keys()) if spec.variants else []
        return results
    else:
        results_flat = []
        for spec in PROFILER_SPECS.values():
            if spec.variants:
                results_flat.extend(spec.variants.keys())
        return list(set(results_flat)) 


# -- is_valid_variant
def is_valid_variant(variant_id: str, element_id: Optional[str] = None) -> bool:
    """
    Checks if a variant ID is valid.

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
    Searches for a hyperparameter definition across registries.

    Optimized to search scope first (element -> variant), then fallback to global search.

    Parameters
    ----------
    hyperparam_name : str
        The name of the hyperparameter to find.
    variant_id : Optional[str], optional
        Variant hint to narrow search.
    element_id : Optional[str], optional
        Element hint to narrow search.

    Returns
    -------
    Any
        The hyperparameter specification if found, otherwise None.
    """
    # ------------------------------------------------

    # 1. Determine search scope
    debug_logger.debug(f"Searching for hyperparameter '{hyperparam_name}'...")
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
        if eid not in PROFILER_SPECS: continue
        spec = PROFILER_SPECS[eid]
        if not spec.variants: continue
        
        # Determine variant iteration list
        variants_to_check = [variant_id] if (variant_id and variant_id in spec.variants) else spec.variants.keys()
        
        for vid in variants_to_check:
            v_spec = spec.variants[vid]
            if v_spec.hyperparams:
                for hp in v_spec.hyperparams:
                    if hp.name == hyperparam_name:
                        debug_logger.debug(f"Found hyperparameter '{hyperparam_name}' in variant '{vid}'")
                        return hp
    return None


# -- get_available_hyperparams
def get_available_hyperparams(variant_id: Optional[str] = None, element_id: Optional[str] = None, structured: bool = False) -> Any:    
    """
    Aggregates all available hyperparameters within a given scope.

    Parameters
    ----------
    variant_id : Optional[str], optional
        Filter by variant.
    element_id : Optional[str], optional
        Filter by element.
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
    debug_logger.debug(f"Fetching available hyperparameters (Structured={structured})")
    if element_id is not None:
        if not is_valid_element(element_id):
            return {} if structured else []
        elements = [element_id]
    else:
        elements = get_available_elements()

    # 2. Iterative Aggregation
    for eid in elements:
        spec = PROFILER_SPECS[eid]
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