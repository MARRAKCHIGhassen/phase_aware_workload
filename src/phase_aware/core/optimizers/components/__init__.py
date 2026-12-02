# -*- coding: utf-8 -*-
"""
Models package.
==============

Auto-discovers model definition modules in this package and builds 
registries of:
    - MODELS_SPECS: model_id -> ComponentSpec
    - MODELS_FACTORIES: model_id -> callable (nn.Module factory)
"""

# ---------------------------------------------------------------------
# GLOBAL LIBRARIES
# ---------------------------------------------------------------------

from __future__ import annotations

import logging
from typing import Any, Dict, Final, List

# ---------------------------------------------------------------------
# CUSTOM LIBRARIES
# ---------------------------------------------------------------------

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
# REGISTRY INITIALIZATION
# ---------------------------------------------------------------------

_PACKAGE_NAME = __name__

semantic_logger.info(f"Initializing optimizer components registries for: {_PACKAGE_NAME}")
debug_logger.debug(f"Starting auto-discovery for package: {_PACKAGE_NAME}")

# Auto-discovery and registration process
__registries = build_components_meta_data(
    {
        name: validate_and_extract_component(name, module)
        for name, module in discover_modules(_PACKAGE_NAME, __file__).items()
    }
)

OPTIMIZER_COMPONANTS_SPECS: Final[Dict[str, ComponentSpec]] = __registries["specs"]
OPTIMIZER_COMPONANTS_FACTORIES: Final[Dict[str, Any]] = __registries["factories"]
OPTIMIZER_COMPONANTS_MODULES: Final[Dict[str, Any]] = __registries["modules"]

debug_logger.debug(f"Registries populated. Found {len(OPTIMIZER_COMPONANTS_SPECS)} components.")
semantic_logger.info("Optimizer components registries successfully populated.")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# ACCESSORS
# ---------------------------------------------------------------------

# -- get_component_spec
def get_component_spec(component_id: str) -> ComponentSpec:
    """
    Retrieves the specification for a registered optimizer component.

    Parameters
    ----------
    component_id : str
        The unique identifier for the optimizer component.

    Returns
    -------
    ComponentSpec
        The metadata specification for the requested component.

    Raises
    ------
    ValueError
        If the component_id is not found in the specifications registry.
    """
    # ------------------------------------------------

    debug_logger.debug(f"Retrieving optimizer component spec for: {component_id}")
    
    if component_id not in OPTIMIZER_COMPONANTS_SPECS.keys():
        semantic_logger.error(f"Component spec lookup failed: {component_id}")
        raise ValueError(
            f"{component_id} not found in OPTIMIZER_COMPONANTS_SPECS.keys()"
        )
    return OPTIMIZER_COMPONANTS_SPECS[component_id]


# -- get_component_factory
def get_component_factory(component_id: str) -> Any:
    """
    Retrieves the factory callable for a registered optimizer component.

    Parameters
    ----------
    component_id : str
        The unique identifier for the component.

    Returns
    -------
    Any
        The factory callable (typically an nn.Module factory).

    Raises
    ------
    ValueError
        If the component_id is not found in the factories registry.
    """
    # ------------------------------------------------

    debug_logger.debug(f"Retrieving optimizer component factory for: {component_id}")
    
    if component_id not in OPTIMIZER_COMPONANTS_FACTORIES:
        semantic_logger.error(f"Component factory lookup failed: {component_id}")
        raise ValueError(f"Component Factory '{component_id}' not found.")
    return OPTIMIZER_COMPONANTS_FACTORIES[component_id]


# -- get_component_module
def get_component_module(component_id: str) -> Any:
    """
    Retrieves the module object for a specific optimizer component.

    Parameters
    ----------
    component_id : str
        The unique identifier for the component.

    Returns
    -------
    Any
        The python module containing the component definition.

    Raises
    ------
    ValueError
        If the component_id is not found in the modules registry.
    """
    # ------------------------------------------------

    debug_logger.debug(f"Retrieving optimizer component module for: {component_id}")
    
    if component_id not in OPTIMIZER_COMPONANTS_MODULES:
        semantic_logger.error(f"Component module lookup failed: {component_id}")
        raise ValueError(f"Component Module '{component_id}' not found.")
    return OPTIMIZER_COMPONANTS_MODULES[component_id]


# -- get_available_components
def get_available_components() -> List[str]:
    """
    Lists all available optimizer component IDs currently registered.

    Returns
    -------
    List[str]
        A list of registered component identifiers.
    """
    # ------------------------------------------------
    
    debug_logger.debug("Fetching list of all available optimizer components.")
    return list(OPTIMIZER_COMPONANTS_SPECS.keys())


# -- is_valid_component
def is_valid_component(component_id: str) -> bool:
    """
    Verifies if a component ID exists in the registry.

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
    return component_id in get_available_components()