# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: L1 Loss
=========================================================

This module implements the Mean Absolute Error (L1) loss element. It calculates 
the average absolute difference between predicted and target tensors. It is 
widely used in image restoration tasks where robustness to outliers is 
preferred over the squared penalty of MSE.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging
import torch.nn as nn
from typing import Final, Optional, Callable, Any, Dict

# Import custom libraries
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

# Implementation relies on standard PyTorch nn.L1Loss

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- l1_standard_builder
def l1_standard_builder(**kwargs) -> nn.L1Loss:
    """
    Builder function that instantiates a standard PyTorch L1 (MAE) loss.

    Parameters
    ----------
    **kwargs : Any
        Dynamic keyword arguments passed during the build process, 
        including 'reduction' strategies.

    Returns
    -------
    nn.L1Loss
        An instance of the Mean Absolute Error loss module.
    """
    
    # ------------------------------------------------

    semantic_logger.info("Builder: Initializing standard L1 (MAE) Loss.")
    
    # Extract reduction
    reduction = kwargs.pop('reduction', None)
    if reduction is None:
        debug_logger.warning("No 'reduction' provided. Defaulting to 'mean' reduction.")
        reduction = 'mean'

    debug_logger.debug(f"Configuring L1 loss with reduction: {reduction}")

    return nn.L1Loss(
        reduction=reduction,
        **kwargs
    )


_INTERNAL_BUILDERS = {
    'l1_standard': l1_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Dict[str, VariantSpec]] = {
    "l1_standard": VariantSpec(
        id="l1",
        name="l1_standard",
        label="Standard Mean Absolute Error",
        description=(
            "Standard implementation of the L1 loss. Measures the average absolute "
            "pixel-wise distance between reconstruction and ground truth, "
            "providing better robustness to outliers compared to L2 loss."
        ),
        hyperparams=[]
    )
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_LOSS,
    id="l1",
    label="L1 (Mean Absolute Error) Loss",
    description=(
        "Standard L1-norm based loss for regression and reconstruction tasks. "
        "Unlike MSE, L1 loss penalizes errors linearly, which often helps in "
        "preserving sharper edges in image denoising and reconstruction."
    ),
    default_variant="l1_standard",
    variants=VARIANTS
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- L1Factory
def L1Factory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public factory dispatcher for L1 loss instantiation.

    Note: Function name retained as L1Factory per original implementation 
    content, though it handles L1 variants in this module.

    Parameters
    ----------
    variant_id : str
        The specific variant identifier to construct (e.g., 'l1_standard').
    **kwargs : Any
        Arguments passed to the specific loss builder.

    Returns
    -------
    Any
        The constructed L1 loss instance.

    Raises
    ------
    ValueError
        If the variant_id is not registered in the internal builders.
    """
    
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"L1 Variant '{variant_id}' is not recognized.")
        raise ValueError(f"Variant '{variant_id}' not found in L1Loss registry.")
    
    debug_logger.debug(f"Dispatching L1 factory for variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)


FACTORY: Final[Callable[..., Any]] = L1Factory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the L1 ElementSpec against core framework requirements.
    """
    
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """
    Validates the structural specification of a specific L1 variant.

    Parameters
    ----------
    variant_id : str
        The variant identifier key to validate.
    """
    
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(
            f"{variant_id} not found in registered L1 VARIANTS."
        )
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level L1 element specification."""
    # ------------------------------------------------
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a chosen L1 variant."""
    # ------------------------------------------------
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., Any]: 
    """Returns the public factory for the L1 element."""
    # ------------------------------------------------
    return FACTORY