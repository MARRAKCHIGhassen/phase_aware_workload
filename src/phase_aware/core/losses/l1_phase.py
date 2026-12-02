# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: L1 Phase Loss
==============================================================

This module implements a compound loss function combining the L1 (MAE) distance 
with phase-specific regularization terms: Phase Alignment (cross-scale) and 
Phase Total Variation (intra-scale smoothness). It is specifically designed 
for phase-aware signal reconstruction tasks.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging
import torch.nn as nn

from typing import Final, Optional, Callable, Any, Dict

# Import custom libraries
from ._baseline import WeightedSumLoss
from .components.phase_align_loss import PhaseAlignLoss
from .components.phase_tv_loss import PhaseTVLoss
from ...constants import KIND_LOSS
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

# Implementation relies on a weighted sum of L1Loss, PhaseAlignLoss, and PhaseTVLoss.

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- l1_phase_standard_builder
def l1_phase_standard_builder(**kwargs) -> WeightedSumLoss:
    """
    Constructs a compound objective: L1 + lambda_align * Align + lambda_tv * TV.

    This builder orchestrates the creation of the primary reconstruction loss 
    alongside phase-specific regularizers to ensure both spatial accuracy 
    and phase coherence.

    Parameters
    ----------
    **kwargs : Any
        Dynamic configuration keys including:
        - l1_reduction : str (default 'mean')
        - lambda_phase_align : float (default 0.5)
        - lambda_phase_tv : float (default 0.5)

    Returns
    -------
    WeightedSumLoss
        The aggregated loss module.
    """
    
    # ------------------------------------------------

    semantic_logger.info("Builder: Configuring L1 Reconstruction Loss with Phase Regularization.")
    
    # Extract reduction
    l1_reduction = kwargs.pop('l1_reduction', None)
    if l1_reduction is None:
        debug_logger.warning("No 'l1_reduction' provided. Defaulting to 'mean' reduction for L1.")
        l1_reduction = 'mean'
    
    lambda_phase_align = kwargs.pop('lambda_phase_align', None)
    if lambda_phase_align is None:
        debug_logger.warning("No 'lambda_phase_align' provided. Defaulting to 0.5.")
        lambda_phase_align = 0.5

    lambda_phase_tv = kwargs.pop('lambda_phase_tv', None)
    if lambda_phase_tv is None:
        debug_logger.warning("No 'lambda_phase_tv' provided. Defaulting to 0.5.")
        lambda_phase_tv = 0.5
    
    # Component Initialization
    debug_logger.debug(f"Initializing atomic components: L1(reduction={l1_reduction}), Align, and TV.")
    l1 = nn.L1Loss(
        reduction=l1_reduction,
        **kwargs
    )
    phase_align = PhaseAlignLoss(**kwargs)
    phase_tv = PhaseTVLoss(**kwargs)
    
    # Aggregation
    semantic_logger.info(f"Loss weights established: L1=1.0, Align={lambda_phase_align}, TV={lambda_phase_tv}")
    return WeightedSumLoss(
        losses=[l1, phase_align, phase_tv], 
        weights=[1.0, lambda_phase_align, lambda_phase_tv],
    )


_INTERNAL_BUILDERS = {
    'l1_phase_standard': l1_phase_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Dict[str, VariantSpec]] = {
    "l1_phase_standard": VariantSpec(
        id="l1_phase",
        name="l1_phase_standard",
        label="L1 with Phase Regularization",
        description=(
            "Standard hybrid variant combining L1 spatial reconstruction loss "
            "with cross-scale phase alignment and intra-scale phase smoothness (TV)."
        ),
        hyperparams=[]
    )
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_LOSS,
    id="l1_phase",
    label="L1 Phase Loss",
    description=(
        "Compound loss module for phase-aware adaptive scattering. It ensures "
        "accurate pixel-wise reconstruction while regularizing the phase field "
        "for structural and hierarchical consistency."
    ),
    default_variant="l1_phase_standard",
    variants=VARIANTS
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- L1PhaseFactory
def L1PhaseFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public factory dispatcher for L1-Phase loss instantiation.

    Parameters
    ----------
    variant_id : str
        The specific identifier for the variant to build (e.g., 'l1_phase_standard').
    **kwargs : Any
        Dynamic builder parameters.

    Returns
    -------
    Any
        The constructed L1-Phase loss instance.

    Raises
    ------
    ValueError
        If the variant_id is not found in the builder registry.
    """
    
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"L1-Phase Variant '{variant_id}' is not recognized.")
        raise ValueError(f"Variant '{variant_id}' not found in L1PhaseLoss registry.")
    
    debug_logger.debug(f"Dispatching L1-Phase factory for variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)


FACTORY: Final[Callable[..., Any]] = L1PhaseFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the L1-Phase ElementSpec against the core framework requirements.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """
    Validates the structural specification of a specific L1-Phase variant.

    Parameters
    ----------
    variant_id : str
        The variant key to validate.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(
            f"{variant_id} not found in registered L1_PHASE VARIANTS."
        )
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level L1-Phase element specification."""
    # ------------------------------------------------
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a chosen L1-Phase variant."""
    # ------------------------------------------------
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., Any]: 
    """Returns the public factory for the L1-Phase element."""
    # ------------------------------------------------
    return FACTORY