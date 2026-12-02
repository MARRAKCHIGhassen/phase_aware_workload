# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Models Components Registry
========================================================================

This package serves as the core registry for model components. It leverages 
automated discovery to identify model definition modules, validates their 
content, and constructs global registries for specifications, factories, 
and module references.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
from typing import Any, Dict, Final, List

# Import custom libraries
from ....utils._internal.core import ComponentSpec
from ....utils._internal.package_manager import (
    discover_modules,
    validate_and_extract_component,
    build_components_meta_data
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# LOGGERS
# ---------------------------------------------------------------------

debug_logger = logging.getLogger(f"{__name__.split('.')[0]}.debug")
semantic_logger = logging.getLogger(f"{__name__.split('.')[0]}.semantic")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# REGISTRIES INITIALIZATION
# ---------------------------------------------------------------------

# 1. Package Identifier
_PACKAGE_NAME = __name__

# 2. Automated Component Discovery and Metadata Extraction
# This process crawls the current package directory to register available models.
debug_logger.debug(f"Initiating model component discovery in: {_PACKAGE_NAME}")

__registries = build_components_meta_data(
    {
        name: validate_and_extract_component(name, module)
        for name, module in discover_modules(_PACKAGE_NAME, __file__).items()
    }
)

# 3. Final Registry Definitions
MODEL_COMPONANTS_SPECS: Final[Dict[str, ComponentSpec]] = __registries["specs"]
MODEL_COMPONANTS_FACTORIES: Final[Dict[str, Any]] = __registries["factories"]
MODEL_COMPONANTS_MODULES: Final[Dict[str, Any]] = __registries["modules"]

semantic_logger.info(f"Models components registry initialized with {len(MODEL_COMPONANTS_SPECS)} entries.")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# IMPLEMENTATION
# ---------------------------------------------------------------------

# -- get_component_spec
def get_component_spec(component_id: str) -> ComponentSpec:
    # ------------------------------------------------
    """
    Retrieves the ComponentSpec for a registered model component.

    Parameters
    ----------
    component_id : str
        The unique identifier for the model component.

    Returns
    -------
    ComponentSpec
        The specification object containing the component's metadata.

    Raises
    ------
    ValueError
        If the component_id is not found in the registered specs.
    """
    # ------------------------------------------------

    # 1. Lookup Logic
    if component_id not in MODEL_COMPONANTS_SPECS.keys():
        semantic_logger.error(f"Spec Retrieval Error: Component '{component_id}' unknown.")
        raise ValueError(
            f"{component_id} not found in MODEL_COMPONANTS_SPECS.keys()"
        )
    
    debug_logger.debug(f"Retrieved ComponentSpec for: {component_id}")
    return MODEL_COMPONANTS_SPECS[component_id]


# -- get_component_factory
def get_component_factory(component_id: str) -> Any:
    # ------------------------------------------------
    """
    Retrieves the factory callable for a registered model component.

    Parameters
    ----------
    component_id : str
        The unique identifier for the model component.

    Returns
    -------
    Any
        The factory function/class used to instantiate the model component.

    Raises
    ------
    ValueError
        If the component_id is not found in the registered factories.
    """
    # ------------------------------------------------

    # 1. Lookup Logic
    if component_id not in MODEL_COMPONANTS_FACTORIES:
        semantic_logger.error(f"Factory Retrieval Error: Component '{component_id}' unknown.")
        raise ValueError(f"Component Factory '{component_id}' not found.")
    
    debug_logger.debug(f"Retrieved ComponentFactory for: {component_id}")
    return MODEL_COMPONANTS_FACTORIES[component_id]


# -- get_component_module
def get_component_module(component_id: str) -> Any:
    # ------------------------------------------------
    """
    Retrieves the Python module object associated with a registered component.

    Parameters
    ----------
    component_id : str
        The unique identifier for the model component.

    Returns
    -------
    Any
        The module object where the component is defined.

    Raises
    ------
    ValueError
        If the component_id is not found in the registered modules.
    """
    # ------------------------------------------------

    # 1. Lookup Logic
    if component_id not in MODEL_COMPONANTS_MODULES:
        semantic_logger.error(f"Module Retrieval Error: Component '{component_id}' unknown.")
        raise ValueError(f"Component Module '{component_id}' not found.")
    
    debug_logger.debug(f"Retrieved ComponentModule for: {component_id}")
    return MODEL_COMPONANTS_MODULES[component_id]


# -- get_available_components
def get_available_components() -> List[str]:
    # ------------------------------------------------
    """
    Returns a list of all component identifiers currently registered.

    Returns
    -------
    List[str]
        The list of available component IDs.
    """
    # ------------------------------------------------
    
    keys = list(MODEL_COMPONANTS_SPECS.keys())
    debug_logger.debug(f"Available components listed: {len(keys)} found.")
    return keys


# -- is_valid_component
def is_valid_component(component_id: str) -> bool:
    # ------------------------------------------------
    """
    Verifies if a specific component ID is present in the registry.

    Parameters
    ----------
    component_id : str
        The identifier to validate.

    Returns
    -------
    bool
        True if the component is registered, False otherwise.
    """
    # ------------------------------------------------
    
    exists = component_id in get_available_components()
    debug_logger.debug(f"Component validity check: '{component_id}' -> {exists}")
    return exists