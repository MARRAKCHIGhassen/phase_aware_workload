# -*- coding: utf-8 -*-
"""
Profiler Components Package.
============================

Auto-discovers component definition modules in this package and builds 
registries of:
    - PROFILER_COMPONANTS_SPECS: component_id -> ComponentSpec
    - PROFILER_COMPONANTS_FACTORIES: component_id -> callable (nn.Module factory)
    - PROFILER_COMPONANTS_MODULES: component_id -> module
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
# IMPLEMENTATION
# ---------------------------------------------------------------------

_PACKAGE_NAME = __name__

semantic_logger.info(f"Initializing profiler components package: {_PACKAGE_NAME}")
debug_logger.debug(f"Starting auto-discovery for package: {_PACKAGE_NAME}")

# == Registry Initialization ==
# Auto-discovers and extracts component metadata from submodules.
__registries = build_components_meta_data(
    {
        name: validate_and_extract_component(name, module)
        for name, module in discover_modules(_PACKAGE_NAME, __file__).items()
    }
)

PROFILER_COMPONANTS_SPECS: Final[Dict[str, ComponentSpec]] = __registries["specs"]
PROFILER_COMPONANTS_FACTORIES: Final[Dict[str, Any]] = __registries["factories"]
PROFILER_COMPONANTS_MODULES: Final[Dict[str, Any]] = __registries["modules"]

debug_logger.debug(f"Registries populated with {len(PROFILER_COMPONANTS_SPECS)} components.")
semantic_logger.info("Profiler components registries successfully initialized.")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# ACCESSORS
# ---------------------------------------------------------------------

# -- get_component_spec
def get_component_spec(component_id: str) -> ComponentSpec:
    """
    Retrieves the specification for a registered component.

    Parameters
    ----------
    component_id : str
        The unique identifier of the component to retrieve.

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

    debug_logger.debug(f"Retrieving component spec for: {component_id}")
    
    if component_id not in PROFILER_COMPONANTS_SPECS.keys():
        semantic_logger.error(f"Component spec lookup failed: {component_id}")
        raise ValueError(
            f"{component_id} not found in PROFILER_COMPONANTS_SPECS.keys()"
        )
        
    return PROFILER_COMPONANTS_SPECS[component_id]


# -- get_component_factory
def get_component_factory(component_id: str) -> Any:
    """
    Retrieves the factory callable for a registered component.

    Parameters
    ----------
    component_id : str
        The unique identifier of the component factory to retrieve.

    Returns
    -------
    Any
        The factory callable (typically a nn.Module factory).

    Raises
    ------
    ValueError
        If the component_id is not found in the factories registry.
    """
    # ------------------------------------------------

    debug_logger.debug(f"Retrieving component factory for: {component_id}")

    if component_id not in PROFILER_COMPONANTS_FACTORIES:
        semantic_logger.error(f"Component factory lookup failed: {component_id}")
        raise ValueError(f"Component Factory '{component_id}' not found.")
        
    return PROFILER_COMPONANTS_FACTORIES[component_id]


# -- get_component_module
def get_component_module(component_id: str) -> Any:
    """
    Retrieves the module where a specific component is defined.

    Parameters
    ----------
    component_id : str
        The unique identifier of the component module to retrieve.

    Returns
    -------
    Any
        The Python module object containing the component.

    Raises
    ------
    ValueError
        If the component_id is not found in the modules registry.
    """
    # ------------------------------------------------

    debug_logger.debug(f"Retrieving component module for: {component_id}")

    if component_id not in PROFILER_COMPONANTS_MODULES:
        semantic_logger.error(f"Component module lookup failed: {component_id}")
        raise ValueError(f"Component Module '{component_id}' not found.")
        
    return PROFILER_COMPONANTS_MODULES[component_id]


# -- get_available_components
def get_available_components() -> List[str]:
    """
    Lists all available component IDs currently registered in the package.

    Returns
    -------
    List[str]
        A list of registered component identifiers.
    """
    # ------------------------------------------------

    debug_logger.debug("Fetching list of all available component IDs.")
    return list(PROFILER_COMPONANTS_SPECS.keys())


# -- is_valid_component
def is_valid_component(component_id: str) -> bool:
    """
    Checks if a given component ID exists within the registry.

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

    debug_logger.debug(f"Validating component ID: {component_id}")
    return component_id in get_available_components()