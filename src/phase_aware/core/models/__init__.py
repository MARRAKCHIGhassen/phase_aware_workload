# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Models Registry
================================================================

This package serves as the central hub for model management. It auto-discovers 
model definition modules within this directory and builds centralized 
registries for specifications, factories, and module references.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
from typing import Any, Dict, Final, List, Optional, Union

# Import custom libraries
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

# Auto-discovery and Registry Building
# This section triggers the package manager to scan the directory for valid element modules.
debug_logger.debug(f"Initiating model discovery for package: {_PACKAGE_NAME}")

__registries = build_elements_meta_data(
    {
        name: validate_and_extract_element(name, module)
        for name, module in discover_modules(_PACKAGE_NAME, __file__).items()
    }
)

MODEL_SPECS: Final[Dict[str, ElementSpec]] = __registries["specs"]
MODEL_FACTORIES: Final[Dict[str, Any]] = __registries["factories"]
MODEL_MODULES: Final[Dict[str, Any]] = __registries["modules"]

semantic_logger.info(f"Model registry initialized with {len(MODEL_SPECS)} elements.")
debug_logger.debug(f"Registered Model Elements: {list(MODEL_SPECS.keys())}")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# COMPONENT ACCESSORS
# ---------------------------------------------------------------------

# -- get_component_spec
def get_component_spec(component_id: str) -> ComponentSpec:
    """
    Retrieves the specification for a sub-model component.

    Parameters
    ----------
    component_id : str
        The unique identifier for the component.

    Returns
    -------
    ComponentSpec
        The requested component specification.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Fetching component spec for: {component_id}")
    from .components import get_component_spec
    return get_component_spec(component_id)


# -- get_component_factory
def get_component_factory(component_id: str) -> Any:
    """
    Retrieves the factory function for a sub-model component.

    Parameters
    ----------
    component_id : str
        The unique identifier for the component.

    Returns
    -------
    Any
        The callable factory (usually a class or function) for the component.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Fetching component factory for: {component_id}")
    from .components import get_component_factory
    return get_component_factory(component_id)


# -- get_component_module
def get_component_module(component_id: str) -> Any:
    """
    Retrieves the Python module object where the component is defined.

    Parameters
    ----------
    component_id : str
        The unique identifier for the component.

    Returns
    -------
    Any
        The module object.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Fetching component module for: {component_id}")
    from .components import get_component_module
    return get_component_module(component_id)


# -- get_available_components
def get_available_components() -> List[str]:
    """
    Returns a list of all registered component identifiers.

    Returns
    -------
    List[str]
        Identifiers for all available components.
    """
    # ------------------------------------------------
    from .components import get_available_components
    return get_available_components()


# -- is_valid_component
def is_valid_component(component_id: str) -> bool:
    """
    Checks if a component identifier exists in the registry.

    Parameters
    ----------
    component_id : str
        Identifier to verify.

    Returns
    -------
    bool
        True if the component is registered, False otherwise.
    """
    # ------------------------------------------------
    from .components import is_valid_component
    return is_valid_component(component_id)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# ELEMENT ACCESSORS
# ---------------------------------------------------------------------

# -- get_element_spec
def get_element_spec(element_id: str) -> ElementSpec:
    """
    Retrieves the high-level ElementSpec for a registered model.

    Parameters
    ----------
    element_id : str
        The unique identifier for the model element.

    Returns
    -------
    ElementSpec
        The specification object.

    Raises
    ------
    ValueError
        If the element_id is not found in the registry.
    """
    # ------------------------------------------------
    if element_id not in MODEL_SPECS:
        semantic_logger.error(f"Registry lookup failed: Model Element '{element_id}' unknown.")
        raise ValueError(f"Model Element '{element_id}' not found in registry.")
    
    debug_logger.debug(f"Element spec retrieved for: {element_id}")
    return MODEL_SPECS[element_id]


# -- get_element_factory
def get_element_factory(element_id: str) -> Any:
    """
    Retrieves the public factory function for the specified model element.

    Parameters
    ----------
    element_id : str
        The unique identifier for the model element.

    Returns
    -------
    Any
        The factory callable (e.g., ModelFactory).

    Raises
    ------
    ValueError
        If the element_id is not found in the registry.
    """
    # ------------------------------------------------
    if element_id not in MODEL_FACTORIES:
        semantic_logger.error(f"Registry lookup failed: Model Factory '{element_id}' unknown.")
        raise ValueError(f"Model Factory '{element_id}' not found in registry.")
    
    debug_logger.debug(f"Element factory retrieved for: {element_id}")
    return MODEL_FACTORIES[element_id]


# -- get_element_module
def get_element_module(element_id: str) -> Any:
    """
    Retrieves the Python module object for the specified model element.

    Parameters
    ----------
    element_id : str
        The unique identifier for the model element.

    Returns
    -------
    Any
        The module object.

    Raises
    ------
    ValueError
        If the element_id is not found in the registry.
    """
    # ------------------------------------------------
    if element_id not in MODEL_MODULES:
        semantic_logger.error(f"Registry lookup failed: Model Module '{element_id}' unknown.")
        raise ValueError(f"Model Module '{element_id}' not found.")
    
    debug_logger.debug(f"Element module retrieved for: {element_id}")
    return MODEL_MODULES[element_id]


# -- get_available_elements
def get_available_elements() -> List[str]:
    """
    Returns a list of all model element IDs currently registered.

    Returns
    -------
    List[str]
        List of element IDs.
    """
    # ------------------------------------------------
    return list(MODEL_SPECS.keys())


# -- is_valid_element
def is_valid_element(element_id: str) -> bool:
    """
    Verifies if a model element is registered.

    Parameters
    ----------
    element_id : str
        ID to check.

    Returns
    -------
    bool
        True if registered.
    """
    # ------------------------------------------------
    return element_id in MODEL_SPECS

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# VARIANT ACCESSORS
# ---------------------------------------------------------------------

# -- get_variant_spec
def get_variant_spec(variant_id: str, element_id: Optional[str] = None)-> Optional[VariantSpec]:
    """
    Retrieves a VariantSpec based on ID, with support for scoped or global search.

    If element_id is provided, the search is restricted to that element. 
    If element_id is None, a global search is performed across all elements.

    Parameters
    ----------
    variant_id : str
        The identifier of the variant.
    element_id : str, optional
        The specific model element to search within, by default None.

    Returns
    -------
    Optional[VariantSpec]
        The specification if found, otherwise None.

    Raises
    ------
    ValueError
        If the variant_id is found in multiple elements during a global search 
        (ambiguity check).
    """
    # ------------------------------------------------

    # 1. Scoped Search: Narrow search to a specific parent element
    if element_id is not None:
        debug_logger.debug(f"Scoped search for variant '{variant_id}' in element '{element_id}'.")
        if element_id not in MODEL_SPECS: 
            return None
        spec = MODEL_SPECS[element_id]
        return spec.variants.get(variant_id) if spec.variants else None
    
    # 2. Global Search: Iterate through all elements with Ambiguity Check
    debug_logger.debug(f"Global search for variant '{variant_id}' across all model elements.")
    matching_specs = []
    parent_elements = []

    for eid, spec in MODEL_SPECS.items():
        if spec.variants and variant_id in spec.variants:
            matching_specs.append(spec.variants[variant_id])
            parent_elements.append(eid)

    # Outcome handling
    if len(matching_specs) == 0:
        debug_logger.debug(f"Variant '{variant_id}' not found in any registered element.")
        return None
    
    if len(matching_specs) > 1:
        # Critical safety check: Ambiguity prevents deterministic resolution
        semantic_logger.error(f"Ambiguity Error: Variant '{variant_id}' exists in {parent_elements}.")
        raise ValueError(
            f"Ambiguous variant ID '{variant_id}' found in multiple elements: {parent_elements}. "
            f"Please specify 'element_id' to disambiguate."
        )
    
    debug_logger.debug(f"Variant '{variant_id}' successfully resolved to element '{parent_elements[0]}'.")
    return matching_specs[0]


# -- get_element_id_by_variant
def get_element_id_by_variant(variant_id: str) -> Optional[str]:
    """
    Performs a reverse lookup to find which Model Element owns a specific variant ID.

    Useful when only the variant is provided (e.g., via CLI) and the 
    corresponding element/factory must be determined.

    Parameters
    ----------
    variant_id : str
        The identifier of the variant.

    Returns
    -------
    Optional[str]
        The element ID of the owner, or None if not found.

    Raises
    ------
    ValueError
        If the variant belongs to multiple elements.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Reverse lookup: Finding owner element for variant '{variant_id}'.")
    matches = []
    for eid, spec in MODEL_SPECS.items():
        if spec.variants and variant_id in spec.variants:
            matches.append(eid)
            
    if len(matches) == 0: 
        return None
    
    if len(matches) > 1:
        semantic_logger.error(f"Reverse lookup ambiguity for variant '{variant_id}': {matches}.")
        raise ValueError(
            f"Ambiguous variant ID '{variant_id}' belongs to multiple elements: {matches}. "
            f"Cannot determine unique element ID."
        )
        
    return matches[0]


# -- get_variant_module
def get_variant_module(variant_id: str, element_id: Optional[str]) -> Any:
    """
    Retrieves the module object associated with a specific variant.

    Parameters
    ----------
    variant_id : str
        The identifier of the variant.
    element_id : str, optional
        The specific model element ID.

    Returns
    -------
    Any
        The module object, or None if the variant/element is invalid.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Resolving module for variant '{variant_id}'.")

    # Resolve element ID first if not provided
    if element_id is None:
        element_id = get_element_id_by_variant(variant_id)
        if element_id is None:
            return None
    
    # Verify variant exists within that element
    if is_valid_variant(variant_id, element_id):
        return get_element_module(element_id)
    return None


# -- get_available_variants
def get_available_variants(element_id: Optional[str] = None, structured: bool = False) -> Any:    
    """
    Lists all available variants, optionally filtered by element or structured as a dict.

    Parameters
    ----------
    element_id : str, optional
        Filter variants by a specific element, by default None.
    structured : bool, optional
        If True, returns a dict mapping element_id to lists of variants. 
        If False, returns a flat list of unique variant IDs.

    Returns
    -------
    Any
        List of variants or Dictionary depending on 'structured' parameter.
    """
    # ------------------------------------------------

    # Case A: Specific Element Requested
    if element_id is not None:
        debug_logger.debug(f"Listing variants for specific element: {element_id}")
        if element_id not in MODEL_SPECS:
            return {} if structured else []
        spec = MODEL_SPECS[element_id]
        variants = list(spec.variants.keys()) if (spec and spec.variants) else []
        return {element_id: variants} if structured else variants
    
    # Case B: All Elements
    debug_logger.debug(f"Listing all available variants (structured={structured}).")
    if structured:
        results = {}
        for eid, spec in MODEL_SPECS.items():
            results[eid] = list(spec.variants.keys()) if spec.variants else []
        return results
    else:
        results_flat = []
        for spec in MODEL_SPECS.values():
            if spec.variants:
                results_flat.extend(spec.variants.keys())
        return list(set(results_flat)) 


# -- is_valid_variant
def is_valid_variant(variant_id: str, element_id: Optional[str] = None) -> bool:
    """
    Checks if a variant identifier is valid within the registry.

    Parameters
    ----------
    variant_id : str
        The variant ID.
    element_id : str, optional
        Specific element scope.

    Returns
    -------
    bool
        True if the variant is found.
    """
    # ------------------------------------------------
    spec = get_variant_spec(variant_id, element_id)
    return spec is not None

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# HYPERPARAM ACCESSORS
# ---------------------------------------------------------------------

# -- get_hyperparam_spec
def get_hyperparam_spec(hyperparam_name: str, variant_id: Optional[str] = None, element_id: Optional[str] = None) -> Any:
    """
    Searches for a hyperparameter definition within specified or global scopes.

    The search order is optimized to check the provided scope (element -> variant) 
    first, before falling back to a global search across all elements.

    Parameters
    ----------
    hyperparam_name : str
        The name of the hyperparameter to find.
    variant_id : str, optional
        Specific variant scope.
    element_id : str, optional
        Specific element scope.

    Returns
    -------
    Any
        The hyperparameter specification object if found, otherwise None.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Searching for hyperparameter spec: '{hyperparam_name}'")

    # 1. Determine search scope (Optimization)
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
        if eid not in MODEL_SPECS: continue
        spec = MODEL_SPECS[eid]
        if not spec.variants: continue
        
        # Determine which variants to scan
        variants_to_check = [variant_id] if (variant_id and variant_id in spec.variants) else spec.variants.keys()
        
        for vid in variants_to_check:
            v_spec = spec.variants[vid]
            if v_spec.hyperparams:
                for hp in v_spec.hyperparams:
                    if hp.name == hyperparam_name:
                        debug_logger.debug(f"Hyperparam '{hyperparam_name}' found in {eid}/{vid}.")
                        return hp
    
    debug_logger.debug(f"Hyperparam '{hyperparam_name}' not found in registry.")
    return None


# -- get_available_hyperparams
def get_available_hyperparams(variant_id: Optional[str] = None, element_id: Optional[str] = None, structured: bool = False) -> Any:    
    """
    Returns names of available hyperparameters for specified scopes.

    Parameters
    ----------
    variant_id : str, optional
        Filter by variant.
    element_id : str, optional
        Filter by element.
    structured : bool, optional
        Whether to return a hierarchical dictionary.

    Returns
    -------
    Any
        List of names or nested dictionary of names.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Listing available hyperparameters (structured={structured}).")
    results_structured = {}
    results_flat = []

    # Scope determination
    if element_id is not None:
        if not is_valid_element(element_id):
            return {} if structured else []
        elements = [element_id]
    else:
        elements = get_available_elements()

    for eid in elements:
        spec = MODEL_SPECS[eid]
        if not spec.variants:
            continue

        # Variant determination within element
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

    if structured:
        return results_structured
    return list(set(results_flat))