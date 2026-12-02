# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Loss Components
================================================================

This package serves as a centralized registry for specialized loss functions 
and objective components. It utilizes an automated discovery mechanism to 
register ComponentSpecs and factories from all submodules within this directory.
"""

# -------------------------------------------------------------------------------------------------------------------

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
# REGISTRATION LOGIC
# ---------------------------------------------------------------------

_PACKAGE_NAME = __name__

# Auto-discovery and metadata building
# Scans the package submodules and extracts loss-specific ComponentSpecs and Factories.
__registries = build_components_meta_data(
    {
        name: validate_and_extract_component(name, module)
        for name, module in discover_modules(_PACKAGE_NAME, __file__).items()
    }
)

# Registries of discovered loss components
LOSS_COMPONENTS_SPECS: Final[Dict[str, ComponentSpec]] = __registries["specs"]
LOSS_COMPONENTS_FACTORIES: Final[Dict[str, Any]] = __registries["factories"]
LOSS_COMPONENTS_MODULES: Final[Dict[str, Any]] = __registries["modules"]

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# ACCESSORS
# ---------------------------------------------------------------------

# -- get_component_spec
def get_component_spec(component_id: str) -> ComponentSpec:
    """
    Retrieves the specification for a registered loss component.

    Parameters
    ----------
    component_id : str
        The unique identifier of the loss component.

    Returns
    -------
    ComponentSpec
        The metadata specification for the component.

    Raises
    ------
    ValueError
        If the component_id is not found in the registry.
    """
    # ------------------------------------------------

    if component_id not in LOSS_COMPONENTS_SPECS.keys():
        debug_logger.error(f"Loss spec lookup failed: {component_id} not registered.")
        raise ValueError(
            f"{component_id} not found in LOSS_COMPONENTS_SPECS.keys()"
        )
    return LOSS_COMPONENTS_SPECS[component_id]


# -- get_component_factory
def get_component_factory(component_id: str) -> Any:
    """
    Retrieves the factory (constructor) for a registered loss component.

    Parameters
    ----------
    component_id : str
        The unique identifier of the loss component.

    Returns
    -------
    Any
        The callable factory (typically an nn.Module class).

    Raises
    ------
    ValueError
        If the component factory is not found.
    """
    # ------------------------------------------------

    if component_id not in LOSS_COMPONENTS_FACTORIES:
        debug_logger.error(f"Loss factory lookup failed: {component_id} not registered.")
        raise ValueError(f"Loss Component Factory '{component_id}' not found.")
    return LOSS_COMPONENTS_FACTORIES[component_id]


# -- get_component_module
def get_component_module(component_id: str) -> Any:
    """
    Retrieves the Python module object where a loss component is defined.

    Parameters
    ----------
    component_id : str
        The unique identifier of the loss component.

    Returns
    -------
    Any
        The module object containing the component definition.

    Raises
    ------
    ValueError
        If the component module is not found.
    """
    # ------------------------------------------------

    if component_id not in LOSS_COMPONENTS_MODULES:
        debug_logger.error(f"Loss module lookup failed: {component_id} not registered.")
        raise ValueError(f"Loss Component Module '{component_id}' not found.")
    return LOSS_COMPONENTS_MODULES[component_id]


# -- get_available_components
def get_available_components() -> List[str]:
    """
    Lists all loss component identifiers currently available in the registry.

    Returns
    -------
    List[str]
        A list of registered component IDs.
    """
    # ------------------------------------------------
    return list(LOSS_COMPONENTS_SPECS.keys())


# -- is_valid_component
def is_valid_component(component_id: str) -> bool:
    """
    Verifies if a loss component ID is correctly registered within the package.

    Parameters
    ----------
    component_id : str
        The identifier to verify.

    Returns
    -------
    bool
        True if the component exists, False otherwise.
    """
    # ------------------------------------------------
    return component_id in get_available_components()