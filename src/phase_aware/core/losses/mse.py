# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: MSE Loss
=========================================================

This module implements the Mean Squared Error (MSE) loss element. It serves as 
a standard regression objective, calculating the average squared difference 
between predicted and target tensors, commonly used for signal reconstruction 
and denoising tasks.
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

# Implementation relies on standard PyTorch nn.MSELoss

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- mse_standard_builder
def mse_standard_builder(**kwargs) -> nn.MSELoss:
    """
    Builder function that instantiates a standard PyTorch MSE loss.

    Parameters
    ----------
    **kwargs : Any
        Dynamic keyword arguments passed during the build process, 
        including 'reduction' strategies.

    Returns
    -------
    nn.MSELoss
        An instance of the Mean Squared Error loss module.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Initializing standard MSE Loss.")
    
    # Extract reduction
    reduction = kwargs.pop('reduction', None)
    if reduction is None:
        debug_logger.warning("No 'reduction' provided. Defaulting to 'mean' reduction.")
        reduction = 'mean'

    return nn.MSELoss(
        reduction=reduction,
        **kwargs
    )


_INTERNAL_BUILDERS = {
    'mse_standard': mse_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Dict[str, VariantSpec]] = {
    "mse_standard": VariantSpec(
        id="mse",
        name="mse_standard",
        label="Standard Mean Squared Error",
        description=(
            "Standard implementation of the L2 loss. Measures the average squared "
            "pixel-wise distance between reconstruction and ground truth."
        ),
        hyperparams=[]
    )
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_LOSS,
    id="mse",
    label="MSE (Mean Squared Error) Loss",
    description=(
        "Standard L2-norm based loss for regression and signal reconstruction. "
        "Effectively penalizes large deviations between prediction and target, "
        "making it suitable for Gaussian noise environments."
    ),
    default_variant="mse_standard",
    variants=VARIANTS
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- MSEFactory
def MSEFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public factory dispatcher for MSE loss instantiation.

    Parameters
    ----------
    variant_id : str
        The specific variant identifier to construct (e.g., 'mse_standard').
    **kwargs : Any
        Arguments passed to the specific loss builder.

    Returns
    -------
    Any
        The constructed MSE loss instance.

    Raises
    ------
    ValueError
        If the variant_id is not registered in the internal builders.
    """
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"MSE Variant '{variant_id}' is not recognized.")
        raise ValueError(f"Variant '{variant_id}' not found in MSELoss registry.")
    
    debug_logger.debug(f"Dispatching MSE factory for variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)


FACTORY: Final[Callable[..., Any]] = MSEFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the MSE ElementSpec against core framework requirements.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """
    Validates the structural specification of a specific MSE variant.

    Parameters
    ----------
    variant_id : str
        The variant identifier key to validate.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(
            f"{variant_id} not found in registered MSE VARIANTS."
        )
    validate_variant_spec(VARIANTS[variant_id])


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level MSE element specification."""
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a chosen MSE variant."""
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., Any]: 
    """Returns the public factory for the MSE element."""
    return FACTORY