# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: External SOTA Models
====================================================================

This module implements the registration and orchestration layer for External 
State‑of‑the‑Art (SOTA) models. It acts as a centralized hub for managing 
re‑implementations (DnCNN, WaveletUNet, SpectralUNet) and external 
repository wrappers (SwinIR, TransUNet, Swin-Unet) used for benchmarking 
and performance evaluation.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
from typing import Dict, Final, Optional, Callable, Any

# Import custom libraries
from ._external.dn_cnn import dn_cnn_builder
from ._external.dn_cnn import VARIANT_SPEC as dn_cnn_SPEC

from ._external.swin_ir import swin_ir_builder
from ._external.swin_ir import VARIANT_SPEC as swin_ir_SPEC

from ._external.trans_u_net import trans_u_net_builder
from ._external.trans_u_net import VARIANT_SPEC as trans_u_net_SPEC

from ._external.swin_u_net import swin_u_net_builder
from ._external.swin_u_net import VARIANT_SPEC as swin_u_net_SPEC

from ._external.wavelet_u_net_external import wavelet_u_net_builder
from ._external.wavelet_u_net_external import VARIANT_SPEC as wavelet_u_net_SPEC

from ._external.dswn import dswn_builder
from ._external.dswn import VARIANT_SPEC as dswn_SPEC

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
# '_external' sub-package to maintain a clean, modular structure.
# This file handles the registration and factory dispatching.

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- Registry of Internal Builders
_INTERNAL_BUILDERS: Final[Dict[str, Callable[..., Any]]] = {
    # --- DENOISING SOTA MODELS ---
    # ** DL
    'dn_cnn': dn_cnn_builder,
    'swin_ir': swin_ir_builder,
    # ** WAVELET
    'dswn': dswn_builder,
    # --- SEGMENTATION SOTA MODELS ---
    # ** DL
    'trans_u_net': trans_u_net_builder,
    'swin_u_net': swin_u_net_builder,
    'wavelet_u_net': wavelet_u_net_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    # --- DENOISING SOTA MODELS ---
    # ** DL
    'dn_cnn': dn_cnn_SPEC,
    'swin_ir': swin_ir_SPEC,
    # ** WAVELET
    'dswn': dswn_SPEC,
    # --- SEGMENTATION SOTA MODELS ---
    # ** DL
    'trans_u_net': trans_u_net_SPEC,
    'swin_u_net': swin_u_net_SPEC,
    'wavelet_u_net': wavelet_u_net_SPEC,
}

SPEC: Final[ElementSpec] = ElementSpec(
    id="external_sota",
    kind=KIND_MODEL,
    label="External SOTA Baselines",
    description="Production implementations and wrappers for benchmarking",
    variants=VARIANTS,
    default_variant="dn_cnn"
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- SOTAFactory
def SOTAFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public factory for instantiating external SOTA model variants.

    This dispatcher resolves the appropriate builder based on the variant 
    identifier and passes the provided configuration parameters to 
    instantiate the specific model architecture.

    Parameters
    ----------
    variant_id : str
        The unique identifier for the model variant to build.
    **kwargs : Any
        Hyperparameters and architectural settings required by the 
        specific builder.

    Returns
    -------
    Any
        The instantiated model (typically an nn.Module).

    Raises
    ------
    ValueError
        If the variant_id is not found in the internal builder registry.
    """
    # ------------------------------------------------

    # 1. Dispatch Initiation
    semantic_logger.info(f"Factory: Dispatching request for external SOTA variant '{variant_id}'.")
    
    # 2. Registry Validation
    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Factory resolution failed: Variant '{variant_id}' unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in External SOTA registry.")
    
    # 3. Model Construction
    debug_logger.debug(f"Invoking builder for '{variant_id}' with parameters: {list(kwargs.keys())}")
    
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = SOTAFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the global ElementSpec for external SOTA models against core schema.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    
    debug_logger.debug("Validating External SOTA ElementSpec.")
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """
    Validates the specification of a specific SOTA variant.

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
        raise ValueError(f"Variant '{variant_id}' not found in External SOTA VARIANTS registry.")
        
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """
    Retrieves the top-level element specification.

    Returns
    -------
    ElementSpec
        The external SOTA element specification.
    """
    # ------------------------------------------------
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """
    Retrieves the specification for a specific external SOTA variant.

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
        The SOTAFactory function.
    """
    # ------------------------------------------------
    return FACTORY