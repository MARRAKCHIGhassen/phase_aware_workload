# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: U‑Net Decoders Registry
========================================================================

This module serves as the central orchestration point for U-Net decoder variants. 
It aggregates specialized implementations—such as the standard convolutional 
decoder and the phase-aware scattering decoder—providing a unified factory 
interface and specification registry.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
from typing import Dict, Final, Optional, Callable, Any

# Import custom libraries
from ._unet_decoder.standard_u_net_decoder import standard_u_net_decoder_builder
from ._unet_decoder.standard_u_net_decoder import VARIANT_SPEC as standard_u_net_decoder_SPEC

from ._unet_decoder.scattering_u_net_decoder import scattering_u_net_decoder_builder
from ._unet_decoder.scattering_u_net_decoder import VARIANT_SPEC as scattering_u_net_decoder_SPEC

from ...constants import KIND_MODEL
from ...utils._internal.core import ElementSpec, VariantSpec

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

# NOTE: Actual architectural implementations are partitioned into the 
# '_unet_decoder' sub-package to maintain a clean, modular structure.
# This file handles the registration and factory dispatching.

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- Registry of Internal Builders
# Maps variant identifiers to their respective sub-package builder functions.
_INTERNAL_BUILDERS: Final[Dict[str, Callable[..., Any]]] = {
    'standard_u_net_decoder': standard_u_net_decoder_builder,
    'scattering_u_net_decoder': scattering_u_net_decoder_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

# -- VARIANTS
VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    'standard_u_net_decoder': standard_u_net_decoder_SPEC,
    'scattering_u_net_decoder': scattering_u_net_decoder_SPEC,
}

# -- SPEC
SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_MODEL,
    id="u_net_decoder",
    label="U-Net Decoder Models",
    description=(
        "A collection of decoder architectures for supervised tasks, ranging from "
        "traditional convolutional upsampling to specialized phase-aware fusion "
        "mechanisms for scattering coefficients."
    ),
    variants=VARIANTS,
    default_variant="standard_u_net_decoder",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- UNetDecoderFactory
def UNetDecoderFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public factory for instantiating U-Net decoder variants.

    This dispatcher resolves the appropriate builder based on the variant 
    identifier and passes the provided configuration parameters.

    Parameters
    ----------
    variant_id : str
        The unique identifier for the decoder variant to build.
    **kwargs : Any
        Hyperparameters and architectural settings (e.g., base_channels, 
        J, L, skip_type) required by the specific builder.

    Returns
    -------
    Any
        The instantiated decoder module (typically an nn.Module).

    Raises
    ------
    ValueError
        If the variant_id is not found in the internal builder registry.
    """
    # ------------------------------------------------

    semantic_logger.info(f"Factory: Dispatching request for decoder variant '{variant_id}'.")
    
    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Factory resolution failed: Variant '{variant_id}' is unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in UNetDecoder registry.")
    
    debug_logger.debug(f"Invoking builder for '{variant_id}' with parameters: {list(kwargs.keys())}")
    
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = UNetDecoderFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the global ElementSpec for decoders against the project core schema.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    
    debug_logger.debug("Validating U-Net Decoder ElementSpec.")
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """
    Validates the specification of a specific decoder variant.

    Parameters
    ----------
    variant_id : str
        The identifier of the variant to validate.

    Raises
    ------
    ValueError
        If the variant_id is not registered in VARIANTS.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    
    debug_logger.debug(f"Validating VariantSpec for '{variant_id}'.")
    
    if variant_id not in VARIANTS.keys():
        semantic_logger.error(f"Validation failed: '{variant_id}' is missing from VARIANTS.")
        raise ValueError(f"Variant '{variant_id}' not found in VARIANTS registry.")
        
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """
    Retrieves the top-level element specification.

    Returns
    -------
    ElementSpec
        The decoder element specification.
    """
    # ------------------------------------------------
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """
    Retrieves the specification for a specific decoder variant.

    Parameters
    ----------
    variant_id : str
        The variant identifier.

    Returns
    -------
    Optional[VariantSpec]
        The specification if found, otherwise None.
    """
    # ------------------------------------------------
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., Any]: 
    """
    Returns the public factory for this package.

    Returns
    -------
    Callable[..., Any]
        The UNetDecoderFactory function.
    """
    # ------------------------------------------------
    return FACTORY