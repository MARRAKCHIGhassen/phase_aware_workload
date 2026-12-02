# -*- coding: utf-8 -*-
"""
Models package.

Auto-discovers model definition modules in this package and builds
registries of:
    - MODELS_SPECS: model_id -> ElementSpec
    - MODELS_FACTORIES: model_id -> callable (nn.Module factory)
"""

# -------------------------------------------------------------------------------------------------------------------

# IMPORTS
from __future__ import annotations

from typing import Any, Dict, Final, List, Optional
from ...utils._internal.core import ComponentSpec, ElementSpec, VariantSpec

from ...utils._internal.package_manager import (
    discover_modules,
    validate_and_extract_element,
    build_elements_meta_data
)

# -------------------------------------------------------------------------------------------------------------------

_PACKAGE_NAME = __name__

# -------------------------------------------------------------------------------------------------------------------

__registries = build_elements_meta_data(
    {
        name: validate_and_extract_element(name, module)
        for name, module in discover_modules(_PACKAGE_NAME, __file__).items()
    }
)

PATTERN_SPECS: Final[Dict[str, ElementSpec]] = __registries["specs"]
PATTERN_FACTORIES: Final[Dict[str, Any]] = __registries["factories"]
PATTERN_MODULES: Final[Dict[str, Any]] = __registries["modules"]

# -------------------------------------------------------------------------------------------------------------------

# -- get_component_spec
def get_component_spec(component_id: str) -> ComponentSpec:
    from .components import get_component_spec
    return get_component_spec(component_id)

# -- get_component_factory
def get_component_factory(component_id: str) -> Any:
    from .components import get_component_factory
    return get_component_factory(component_id)

# -- get_component_module
def get_component_module(component_id: str) -> Any:
    from .components import get_component_module
    return get_component_module(component_id)

# -- get_available_components
def get_available_components() -> List[str]:
    from .components import get_available_components
    return get_available_components()

# -- is_valid_component
def is_valid_component(component_id: str) -> bool:
    from .components import is_valid_component
    return is_valid_component(component_id)

# -------------------------------------------------------------------------------------------------------------------

# -- get_element_spec
def get_element_spec(element_id: str) -> ElementSpec:
    if element_id not in PATTERN_SPECS:
        raise ValueError(f"Pattern Element '{element_id}' not found in registry.")
    return PATTERN_SPECS[element_id]

# -- get_element_factory
def get_element_factory(element_id: str) -> Any:
    if element_id not in PATTERN_FACTORIES:
        raise ValueError(f"Pattern Factory '{element_id}' not found in registry.")
    return PATTERN_FACTORIES[element_id]

# -- get_element_module
def get_element_module(element_id: str) -> Any:
    if element_id not in PATTERN_MODULES:
        raise ValueError(f"Pattern Module '{element_id}' not found.")
    return PATTERN_MODULES[element_id]

# -- get_available_elements
def get_available_elements() -> List[str]:
    return list(PATTERN_SPECS.keys())

# -- is_valid_element
def is_valid_element(element_id: str) -> bool:
    return element_id in PATTERN_SPECS

# -------------------------------------------------------------------------------------------------------------------

# -- get_variant_spec
def get_variant_spec(variant_id: str, element_id: Optional[str] = None)-> Optional[VariantSpec]:
    """
    Retrieves a VariantSpec.
    
    Behavior:
    - If element_id is provided: Looks only within that element. Returns None if not found.
    - If element_id is None: Global search.
        - Returns None if not found anywhere.
        - Returns VariantSpec if found exactly once.
        - RAISES ValueError if found in multiple elements (Ambiguity).
    """
    # 1. Scoped Search
    if element_id is not None:
        if element_id not in PATTERN_SPECS: 
            return None
        spec = PATTERN_SPECS[element_id]
        return spec.variants.get(variant_id) if spec.variants else None
    
    # 2. Global Search with Ambiguity Check
    matching_specs = []
    parent_elements = []

    for eid, spec in PATTERN_SPECS.items():
        if spec.variants and variant_id in spec.variants:
            matching_specs.append(spec.variants[variant_id])
            parent_elements.append(eid)

    if len(matching_specs) == 0:
        return None
    
    if len(matching_specs) > 1:
        # Critical safety check: If "standard" exists in both classification and segmentation,
        # we must force the user to specify which one.
        raise ValueError(
            f"Ambiguous variant ID '{variant_id}' found in multiple elements: {parent_elements}. "
            f"Please specify 'element_id' to disambiguate."
        )
    
    return matching_specs[0]

# -- get_element_id_by_variant
def get_element_id_by_variant(variant_id: str) -> Optional[str]:
    """
    Reverse lookup: Find which Element owns this variant ID.
    Useful when CLI provides only 'variant="pathmnist"' and we need the factory.
    """
    matches = []
    for eid, spec in PATTERN_SPECS.items():
        if spec.variants and variant_id in spec.variants:
            matches.append(eid)
            
    if len(matches) == 0: 
        return None
    
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous variant ID '{variant_id}' belongs to multiple elements: {matches}. "
            f"Cannot determine unique element ID."
        )
        
    return matches[0]

# -- get_variant_module
def get_variant_module(variant_id: str, element_id: Optional[str]) -> Any:
    # Resolve element ID first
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
    # Case A: Specific Element
    if element_id is not None:
        if element_id not in PATTERN_SPECS:
            return {} if structured else []
        spec = PATTERN_SPECS[element_id]
        variants = list(spec.variants.keys()) if (spec and spec.variants) else []
        return {element_id: variants} if structured else variants
    
    # Case B: All Elements
    if structured:
        results = {}
        for eid, spec in PATTERN_SPECS.items():
            results[eid] = list(spec.variants.keys()) if spec.variants else []
        return results
    else:
        # Flat list of all variant IDs (duplicates possible if different elements share names)
        # Note: This list might contain duplicates if structured=False is used for simple checks
        results_flat = []
        for spec in PATTERN_SPECS.values():
            if spec.variants:
                results_flat.extend(spec.variants.keys())
        return list(set(results_flat)) # Return unique set for checking

# -- is_valid_variant
def is_valid_variant(variant_id: str, element_id: Optional[str] = None) -> bool:
    spec = get_variant_spec(variant_id, element_id)
    return spec is not None

# -------------------------------------------------------------------------------------------------------------------

# -- get_hyperparam_spec
def get_hyperparam_spec(hyperparam_name: str, variant_id: Optional[str] = None, element_id: Optional[str] = None) -> Any:
    """
    Search for a hyperparam definition.
    Optimized to search scope first (element -> variant), then global.
    """
    # 1. Determine search scope
    if element_id:
        elements_to_search = [element_id]
    elif variant_id:
        # If only variant is given, try to find its element to narrow scope
        # (If ambiguous, this will raise ValueError via get_element_id_by_variant, which is good safety)
        try:
            found_eid = get_element_id_by_variant(variant_id)
            elements_to_search = [found_eid] if found_eid else get_available_elements()
        except ValueError:
            # If ambiguous variant, we must search all potential parents
            elements_to_search = get_available_elements()
    else:
        elements_to_search = get_available_elements()

    # 2. Iterate
    for eid in elements_to_search:
        if eid not in PATTERN_SPECS: continue
        spec = PATTERN_SPECS[eid]
        if not spec.variants: continue
        
        # If we know the variant, only check that one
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
        spec = PATTERN_SPECS[eid]
        if not spec.variants:
            continue

        # Variant determination
        if variant_id is not None:
            if variant_id in spec.variants:
                variants = [variant_id]
            else:
                variants = []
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
