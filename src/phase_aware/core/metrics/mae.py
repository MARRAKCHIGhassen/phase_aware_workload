# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: MAE Metric
===========================================================

This module implements the Mean Absolute Error (MAE) metric. It is used to 
evaluate the performance of regression models by calculating the average 
magnitude of errors between predictions and targets, without considering 
their direction.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging
import torch
import torch.nn as nn
from typing import Final, Optional, Callable, Any, Dict

from torchmetrics import Metric

# Import custom libraries
from ...constants import KIND_METRIC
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

# == MAEMetric ==
class MAEMetric(Metric):
    """
    Mean Absolute Error (MAE) metric implementation using TorchMetrics.

    Tracks the sum of absolute errors and the total number of elements 
    across batches to compute the global average error.

    Attributes
    ----------
    sum_abs_error : torch.Tensor
        Accumulated sum of absolute differences.
    total : torch.Tensor
        Total count of elements processed.
    """
    
    # ===========

    # -- __init__
    def __init__(self):
        """
        Initializes the metric state variables.
        """
        # ------------------------------------------------

        super().__init__()
        
        # 1. Register state variables (TorchMetrics handles device syncing automatically)
        self.add_state("sum_abs_error", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")
        
        debug_logger.debug("MAEMetric state initialized.")


    # -- update
    def update(self, preds: torch.Tensor, target: torch.Tensor, **kwargs):
        """
        Updates the metric state with new predictions and targets.

        Parameters
        ----------
        preds : torch.Tensor
            Predicted values from the model.
        target : torch.Tensor
            Ground truth reference values.
        """
        # ------------------------------------------------

        # 2. Accumulate state
        debug_logger.debug(f"Updating MAE state with batch of shape: {preds.shape}")
        
        abs_diff = torch.abs(preds - target)
        self.sum_abs_error += abs_diff.sum()
        self.total += abs_diff.numel()


    # -- compute
    def compute(self) -> torch.Tensor:
        """
        Computes the final Mean Absolute Error.

        Returns
        -------
        torch.Tensor
            The calculated MAE scalar.
        """
        # ------------------------------------------------

        semantic_logger.info("Computing final Mean Absolute Error (MAE).")
        
        # 3. Compute final metric
        result = self.sum_abs_error / self.total # type: ignore
        
        debug_logger.debug(f"Computed MAE: {result.item():.6f}")
        
        return result # type: ignore

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- mae_standard_builder
def mae_standard_builder(**kwargs) -> MAEMetric:
    """
    Builder function to instantiate a standard MAE metric.

    Parameters
    ----------
    **kwargs : Any
        Dynamic keyword arguments passed during the build process.

    Returns
    -------
    MAEMetric
        An instantiated MAE metric object.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Initializing standard MAE Metric.")
    return MAEMetric()


_INTERNAL_BUILDERS = {
    'mae_standard': mae_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "mae_standard": VariantSpec(
        id="mae",
        name="mae_standard",
        label="MAE (Mean Absolute Error)",
        description=(
            "Standard implementation of the Mean Absolute Error. "
            "Calculates the global average of pixel-wise absolute differences."
        ),
        hyperparams=[]
    )
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_METRIC,
    id="mae",
    label="MAE Metric",
    description=(
        "Standard regression metric for evaluating reconstruction accuracy. "
        "Provides an interpretable measure of error magnitude in the original "
        "signal domain."
    ),
    default_variant="mae_standard",
    variants=VARIANTS
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- MAEFactory
def MAEFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public factory dispatcher for MAE metric instantiation.

    Parameters
    ----------
    variant_id : str
        The specific identifier for the variant to build (e.g., 'mae_standard').
    **kwargs : Any
        Arguments passed to the underlying builder.

    Returns
    -------
    Any
        The constructed MAEMetric instance.

    Raises
    ------
    ValueError
        If the variant_id is not found in the builder registry.
    """
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"MAE Variant '{variant_id}' is unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in MAEMetric registry.")
    
    debug_logger.debug(f"Dispatching MAE factory for variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)


FACTORY: Final[Callable[..., Any]] = MAEFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the MAE ElementSpec against core framework requirements.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """
    Validates the structural specification of a specific MAE variant.

    Parameters
    ----------
    variant_id : str
        The variant identifier key to validate.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(
            f"{variant_id} not found in registered MAE VARIANTS."
        )
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level MAE element specification."""
    # ------------------------------------------------
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a chosen MAE variant."""
    # ------------------------------------------------
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., Any]: 
    """Returns the public factory for the MAE element."""
    # ------------------------------------------------
    return FACTORY