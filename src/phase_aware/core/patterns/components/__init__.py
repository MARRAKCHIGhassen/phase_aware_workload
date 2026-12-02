# -*- coding: utf-8 -*-
"""
Models package.

Auto-discovers model definition modules in this package and builds
registries of:
    - MODELS_SPECS: model_id -> ComponentSpec
    - MODELS_FACTORIES: model_id -> callable (nn.Module factory)
"""

# -------------------------------------------------------------------------------------------------------------------

# IMPORTS
from __future__ import annotations

from typing import Any, Dict, Final, List
from ....utils._internal.core import ComponentSpec

from ....utils._internal.package_manager import (
    discover_modules,
    validate_and_extract_component,
    build_components_meta_data
)

# -------------------------------------------------------------------------------------------------------------------

_PACKAGE_NAME = __name__

# -------------------------------------------------------------------------------------------------------------------

__registries = build_components_meta_data(
    {
        name: validate_and_extract_component(name, module)
        for name, module in discover_modules(_PACKAGE_NAME, __file__).items()
    }
)

PATTERN_COMPONANTS_SPECS: Final[Dict[str, ComponentSpec]] = __registries["specs"]
PATTERN_COMPONANTS_FACTORIES: Final[Dict[str, Any]] = __registries["factories"]
PATTERN_COMPONANTS_MODULES: Final[Dict[str, Any]] = __registries["modules"]

# -------------------------------------------------------------------------------------------------------------------

# -- get_component_spec
def get_component_spec(component_id: str) -> ComponentSpec:
    if component_id not in PATTERN_COMPONANTS_SPECS.keys():
        raise ValueError(
            f"{component_id} not found in PATTERN_COMPONANTS_SPECS.keys()"
        )
    return PATTERN_COMPONANTS_SPECS[component_id]

# -- get_component_factory
def get_component_factory(component_id: str) -> Any:
    if component_id not in PATTERN_COMPONANTS_FACTORIES:
        raise ValueError(f"Component Factory '{component_id}' not found.")
    return PATTERN_COMPONANTS_FACTORIES[component_id]

# -- get_component_module
def get_component_module(component_id: str) -> Any:
    if component_id not in PATTERN_COMPONANTS_MODULES:
        raise ValueError(f"Component Module '{component_id}' not found.")
    return PATTERN_COMPONANTS_MODULES[component_id]

# -- get_available_components
def get_available_components() -> List[str]:
    return list(PATTERN_COMPONANTS_SPECS.keys())

# -- is_valid_component
def is_valid_component(component_id: str) -> bool:
    return component_id in get_available_components()
