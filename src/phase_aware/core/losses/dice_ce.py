# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Dice‑CE Hybrid Loss
====================================================================

This module implements a hybrid loss function combining Dice Loss and 
Cross-Entropy (CE). This combination is a standard objective for semantic 
segmentation tasks, leveraging the spatial overlap optimization of Dice and 
the pixel-wise distribution alignment of Cross-Entropy.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging

import torch
import torch.nn as nn

from typing import Final, Optional, Callable, Any, Dict

# Import custom libraries
from ._baseline import WeightedSumLoss
from .components.dice_loss import DiceLoss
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

# Implementation leverages atomic DiceLoss and standard nn.CrossEntropyLoss
# aggregated via the WeightedSumLoss baseline.

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- dice_ce_standard_builder
def dice_ce_standard_builder(**kwargs) -> WeightedSumLoss:
    """
    Constructs a weighted combination of Dice and Cross-Entropy losses.

    The resulting objective is: L = lambda_ce * CE + lambda_dice * Dice.
    This hybrid approach is particularly effective for handling class 
    imbalance in medical image segmentation.

    Parameters
    ----------
    lambda_ce : float, default=0.5
        Weighting factor for the Cross-Entropy component.
    ce_class_rescale : torch.Tensor, default=torch.tensor(1.0)
        Optional rescaling weights for CE classes.
    ce_reduction : str, default='mean'
        The reduction strategy for the CE component.
    lambda_dice : float, default=0.5
        Weighting factor for the Dice component.
    dice_class_rescale : torch.Tensor, default=torch.tensor(1.0)
        Optional weights for Dice computation (reserved for class-wise Dice).
    **kwargs : Any
        Additional parameters passed to the underlying CrossEntropyLoss.

    Returns
    -------
    WeightedSumLoss
        An aggregated loss module comprising Dice and CE components.
    """
    
    # ------------------------------------------------

    semantic_logger.info("Builder: Configuring Hybrid Dice-CrossEntropy Loss.")
    
    # 1. Resolve Cross-Entropy Parameters
    lambda_ce = kwargs.pop('lambda_ce', None)
    if lambda_ce is None:
        debug_logger.debug("CE weight 'lambda_ce' not provided. Defaulting to 0.5.")
        lambda_ce = 0.5

    ce_class_rescale = kwargs.pop('ce_class_rescale', None)
    if ce_class_rescale is None:
        debug_logger.debug("Using uniform class weights for Cross-Entropy. Defaulting to None for all.")

    ce_reduction = kwargs.pop('ce_reduction', None)
    if ce_class_rescale is None:
        debug_logger.debug(f"CE weight 'ce_reduction' not provided. Defaulting {ce_reduction}")
        ce_reduction = 'mean'

    # 2. Resolve Dice Parameters
    lambda_dice = kwargs.pop('lambda_dice', 0.5)
    if lambda_dice is None:
        debug_logger.debug("Dice weight 'lambda_dice' not provided. Defaulting to 0.5.")
        lambda_dice = 0.5
    
    # 3. Component Instantiation
    debug_logger.debug("Instantiating atomic loss components (CE and Dice).")
    ce = nn.CrossEntropyLoss(
        weight=ce_class_rescale,
        reduction=ce_reduction,
        **kwargs
    )
    dice = DiceLoss(smooth=1e-5)
    
    # 4. Aggregation
    semantic_logger.info(f"Loss Balance: {lambda_ce}*CE + {lambda_dice}*Dice")
    return WeightedSumLoss(
        losses=[ce, dice], 
        weights=[lambda_ce, lambda_dice],
    )


_INTERNAL_BUILDERS = {
    'dice_ce_standard': dice_ce_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Dict[str, VariantSpec]] = {
    "dice_ce_standard": VariantSpec(
        id="dice_ce",
        name="dice_ce_standard",
        label="Standard Weighted Dice-CE",
        description=(
            "Standard hybrid objective for segmentation tasks. Combines "
            "pixel-wise cross-entropy with global Dice overlap to ensure "
            "both local accuracy and structural consistency."
        ),
        hyperparams=[]
    )
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_LOSS,
    id="dice_ce",
    label="Dice-CE Hybrid Loss",
    description=(
        "Compound loss module designed for medical image segmentation. "
        "It balances regional overlap (Dice) with per-pixel probability "
        "alignment (Cross-Entropy) to mitigate class imbalance issues."
    ),
    default_variant="dice_ce_standard",
    variants=VARIANTS
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- DiceCEFactory
def DiceCEFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public factory dispatcher for Dice-CE loss instantiation.

    Parameters
    ----------
    variant_id : str
        The specific identifier for the variant to build (e.g., 'dice_ce_standard').
    **kwargs : Any
        Dynamic builder parameters.

    Returns
    -------
    Any
        The constructed Dice-CE loss instance.

    Raises
    ------
    ValueError
        If the variant_id is not found in the builder registry.
    """
    
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Dice-CE Variant '{variant_id}' is unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in DiceCE registry.")
    
    debug_logger.debug(f"Dispatching Dice-CE factory for variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)


FACTORY: Final[Callable[..., Any]] = DiceCEFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the Dice-CE ElementSpec against the core framework standards.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """
    Validates the structural specification of a specific hybrid variant.

    Parameters
    ----------
    variant_id : str
        The variant key to validate.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(
            f"{variant_id} not found in registered Dice-CE VARIANTS."
        )
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level hybrid loss specification."""
    # ------------------------------------------------
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a chosen hybrid variant."""
    # ------------------------------------------------
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., Any]: 
    """Returns the public factory for the Dice-CE element."""
    # ------------------------------------------------
    return FACTORY