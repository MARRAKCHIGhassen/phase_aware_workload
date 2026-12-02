# -*- coding: utf-8 -*-
"""frame_theo.utils.utils
=========================

Logging and general utility functions for the Frame‑Theoretic Adaptive Scattering package.

This module provides:

- configure_logging: central entry point to configure project-wide logging
  behavior (debug vs normal/notebook modes, console vs file handlers), using
  the log mode constants defined in `_constants.log_constants`.
- get_corresponding_str_based_on_int: generic helper to invert a mapping from
  string identifiers to integer codes, used by higher-level helpers for
  datasets, logging modes, etc.

End users are expected to call `configure_logging` once at the start of their
script or notebook, and to rely on higher-level helpers (e.g. dataset or log
mode utilities) rather than importing internal constants modules directly.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging
import importlib
import inspect
import pkgutil

from pathlib import Path
from typing import Any, Dict

# Import custom libraries
from .core import ComponentSpec, ElementSpec

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# GLOBAL
# ---------------------------------------------------------------------

# -- get_package_name
def get_package_name() -> str:
    """
    Dynamically extract the top-level package name from the current module.
    
    For a module like `cloud_launcher.core.data.cifar`, returns `"cloud_launcher"`.
    
    Returns:
        str: Top-level package name.
    """
        
    # ------------------------------------------------

    # Get the module where this function is called
    frame = inspect.currentframe()
    if frame is None:
        raise Exception("NO FRAME")
    f_back = frame.f_back
    if f_back is None:
        raise Exception("NO F_BACK")
    module = f_back.f_globals["__name__"]
    
    if not module:
        from ... import __name__
        return __name__  # Fallback
    
    # Extract top-level package (before first dot)
    top_level = module.split(".")[0]
    return top_level

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# DISCOVERY
# ---------------------------------------------------------------------

# -- discover_modules
def discover_modules(
        package_name: str,
        package_path: str,
) -> Dict[str, Any]:
    """
    Discover all non-underscore .py modules in this package.
    """
        
    # ------------------------------------------------

    # 
    package_dir = Path(package_path).parent
    modules: Dict[str, Any] = {}

    for file_path in sorted(package_dir.glob("*.py")):
        if file_path.name.startswith("_"):
            continue
        module_name = file_path.stem  # e.g. "simple_cnn"
        full_name = f"{package_name}.{module_name}"
        module = importlib.import_module(full_name)
        modules[module_name] = module

    return modules

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------

# -- validate_and_extract_element
def validate_and_extract_element(module_name: str, module: Any) -> Dict[str, Any]:
    """
    Extract SPEC and FACTORY from a core module.

    Expected:
        - module.SPEC: ComponentSpec
        - module.FACTORY: callable (e.g. nn.Module subclass)
        - optional module.validate_spec() -> None
    """
        
    # ------------------------------------------------

    # Verify if the main elements exists
    if not hasattr(module, "VARIANTS"):
        raise ValueError(f"Model module {module_name!r} missing VARIANTS")
    if not hasattr(module, "SPEC"):
        raise ValueError(f"Model module {module_name!r} missing SPEC")
    if not hasattr(module, "FACTORY"):
        raise ValueError(f"Model module {module_name!r} missing FACTORY")

    spec = module.SPEC
    if not isinstance(spec, ElementSpec):
        raise TypeError(
            f"SPEC in module {module_name!r} must be a ComponentSpec, "
            f"got {type(spec)}"
        )
    factory = module.FACTORY
    if not callable(factory):
        raise TypeError(f"FACTORY in module {module_name!r} must be callable")

    module.validate_spec()

    return {"spec": spec, "factory": factory, "module": module}

# -- validate_and_extract_component
def validate_and_extract_component(module_name: str, module: Any) -> Dict[str, Any]:
    """
    Extract SPEC and FACTORY from a core module.

    Expected:
        - module.SPEC: ComponentSpec
        - module.FACTORY: callable (e.g. nn.Module subclass)
        - optional module.validate_spec() -> None
    """
        
    # ------------------------------------------------

    # Verify if the main elements exists
    if not hasattr(module, "SPEC"):
        raise ValueError(f"Model module {module_name!r} missing SPEC")
    if not hasattr(module, "FACTORY"):
        raise ValueError(f"Model module {module_name!r} missing FACTORY")

    spec = module.SPEC
    if not isinstance(spec, ComponentSpec):
        raise TypeError(
            f"SPEC in module {module_name!r} must be a ComponentSpec, "
            f"got {type(spec)}"
        )
    factory = module.FACTORY
    if not callable(factory):
        raise TypeError(f"FACTORY in module {module_name!r} must be callable")

    module.validate_spec()

    return {"spec": spec, "factory": factory, "module": module}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDING
# ---------------------------------------------------------------------

# -- build_elements_meta_data
def build_elements_meta_data(validated: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        
    # ------------------------------------------------

    # 
    specs: Dict[str, Any] = {}
    factories: Dict[str, Any] = {}
    modules: Dict[str, Any] = {}

    for module_name, info in validated.items():
        spec = info["spec"]
        factory = info["factory"]
        module = info["module"]

        element_id = spec.id

        if element_id in specs:
            raise ValueError(
                f"Duplicate model id {element_id!r} from module {module_name!r}"
            )

        specs[element_id] = spec
        factories[element_id] = factory
        modules[element_id] = module

    return {"specs": specs, "factories": factories, "modules": modules}

# -- build_components_meta_data
def build_components_meta_data(validated: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        
    # ------------------------------------------------

    # 
    specs: Dict[str, Any] = {}
    factories: Dict[str, Any] = {}
    modules: Dict[str, Any] = {}

    for module_name, info in validated.items():
        spec = info["spec"]
        factory = info["factory"]
        module = info["module"]

        componant_id = spec.id

        if componant_id in specs:
            raise ValueError(
                f"Duplicate model id {componant_id!r} from module {module_name!r}"
            )

        specs[componant_id] = spec
        factories[componant_id] = factory
        modules[componant_id] = module

    return {"specs": specs, "factories": factories, "modules": modules}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------

# -- build_components_meta_data
def instantiate_loggers_in_package(package_name: str) -> None:
    """
    Recursively walks through all modules in a package and its subpackages.
    If a global variable named 'logger' is found, it is instantiated with the correct naming.

    Args:
        package_name: The name of the package to scan.
    """
        
    # ------------------------------------------------

    # Import the top-level package
    package = importlib.import_module(package_name)

    # Walk through all modules in the package
    update_count = 0
    if hasattr(package, "__path__"):
        for _, module_name, is_pkg in pkgutil.walk_packages(package.__path__, prefix=f"{package_name}."):
            # Package
            if is_pkg:
                continue
            # Module
            try:
                module = importlib.import_module(module_name)
                
                # Check if 'semantic_logger' is a global variable in the module
                if hasattr(module, "semantic_logger") and isinstance(module.semantic_logger, logging.Logger):
                    # Re-instantiate the logger with the correct naming
                    logger_name = f"{module.__name__.split('.')[0]}.semantic"
                    new_logger = logging.getLogger(logger_name)
                    setattr(module, "semantic_logger", new_logger)
                    print(f"[PACKAGES LOGGERS CONFIGURATION] | Re-instantiated semantic_logger in {module_name} as '{logger_name}'")
                    update_count += 1
                
                # Check if 'debug_logger' is a global variable in the module
                if hasattr(module, "debug_logger") and isinstance(module.debug_logger, logging.Logger):
                    # Re-instantiate the logger with the correct naming
                    logger_name = f"{module.__name__.split('.')[0]}.debug"
                    new_logger = logging.getLogger(logger_name)
                    setattr(module, "debug_logger", new_logger)
                    print(f"[PACKAGES LOGGERS CONFIGURATION] | Re-instantiated debug_logger in {module_name} as '{logger_name}'")
                    update_count += 1

            except Exception as e:
                print(f"[PACKAGES LOGGERS CONFIGURATION] | Error processing module {module_name}: {e}")

    # Finalize
    if update_count > 0:
        print(f"[PACKAGES LOGGERS CONFIGURATION] | Updated {update_count} loggers in core package")

