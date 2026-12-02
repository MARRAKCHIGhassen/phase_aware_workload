# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Stability Metrics
==================================================================

This module implements metrics for quantifying feature stability and invariance. 
It measures the consistency of representations between reference and perturbed 
inputs using Relative Euclidean Distance and Cosine Similarity, which is 
critical for evaluating the robustness of scattering-inspired architectures.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging

import torch
from torchmetrics import Metric, MetricCollection, MeanMetric
from typing import Dict, Final, Optional, Union, Callable, cast, Any

# Import custom libraries
from ._baseline import BaseMetric
from ..registry import KIND_METRIC
from ...utils._internal.core import ElementSpec, VariantSpec, HyperparamSpec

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

# == StabilityMetrics ==
class StabilityMetrics(BaseMetric):
    """
    Evaluator for feature-level stability and transformation invariance.

    This suite computes the geometric distance and angular similarity between 
    feature vectors extracted from original images and their perturbed 
    counterparts. 

    Note: This metric expects model outputs containing 'features_ref' and 
    'features_pert' tensors rather than standard pixel-wise predictions.

    Attributes
    ----------
    collection : MetricCollection
        Internal container for 'relative_error' and 'cosine_similarity'.
    """
    
    # ===========

    # -- __init__
    def __init__(self, **unused: Any) -> None:
        """
        Initializes the stability metric collection.

        Parameters
        ----------
        **unused : Any
            Captured arguments for compatibility with builder dispatchers.
        """
        # ------------------------------------------------

        super().__init__()
        
        semantic_logger.info("Initializing Stability and Invariance metrics suite.")

        # 1. Metric Registration
        debug_logger.debug("Registering MeanMetric components for relative error and cosine similarity.")
        self.collection: MetricCollection = MetricCollection({
            "relative_error": MeanMetric(),
            "cosine_similarity": MeanMetric(),
        })
        
        debug_logger.debug("Stability MetricCollection established.")


    # -- update
    def update(self, preds: Union[Dict[str, torch.Tensor], torch.Tensor], target: Union[dict, torch.Tensor], **kwargs: Any) -> None:
        """
        Updates stability statistics using reference and perturbed features.

        Parameters
        ----------
        preds : Union[Dict[str, torch.Tensor], torch.Tensor]
            Model output containing the 'preds' (perturbed features) key.
        target : Union[dict, torch.Tensor]
            Reference output containing the 'target' (clean features) key.
        **kwargs : Any
            Additional metadata for tensor extraction.
        """
        # ------------------------------------------------

        # 1. Extract Feature Tensors
        # In Stability Protocols, preds/target are usually feature dictionaries
        extracted_preds, extracted_target = self.get_tensors(preds, target)

        semantic_logger.info("Computing stability metrics for the current feature batch.")
        debug_logger.debug(f"Feature extraction successful. Shape: {extracted_preds.shape}")

        # 2. Relative Error (L2 Norm)
        # Measures the normalized magnitude of the displacement vector
        debug_logger.debug("Calculating normalized L2 distance (Relative Error).")
        diff_norm = torch.norm(extracted_target - extracted_preds, p=2, dim=1)
        ref_norm = torch.norm(extracted_target, p=2, dim=1)
        rel_error = diff_norm / (ref_norm + 1e-8)  # Avoid division by zero
        
        # 3. Cosine Similarity
        # Measures the alignment of the feature vectors in the latent space
        debug_logger.debug("Calculating Latent Cosine Similarity.")
        cos_sim = torch.nn.functional.cosine_similarity(extracted_target, extracted_preds, dim=1)

        # 4. State Update
        self.collection["relative_error"].update(rel_error)
        self.collection["cosine_similarity"].update(cos_sim)
        
        debug_logger.debug(f"Batch metrics updated: mean_rel_err={rel_error.mean().item():.4f}")


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- stability_metrics_standard_builder
def stability_metrics_standard_builder(**kwargs) -> StabilityMetrics:
    """
    Builder function to instantiate StabilityMetrics from configuration.

    Parameters
    ----------
    **kwargs : Any
        Dynamic parameters passed to the StabilityMetrics constructor.

    Returns
    -------
    StabilityMetrics
        The constructed stability metric suite.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Configuring standard feature stability suite.")
    
    return StabilityMetrics(**kwargs)
    

_INTERNAL_BUILDERS = {
    "stability_metrics_standard": stability_metrics_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "stability_metrics_standard": VariantSpec(
        id="stability_metrics",
        name="ststability_metrics_standardandard",
        label="Standard Stability Invariance",
        description=(
            "Evaluation suite for quantifying feature stability under perturbations. "
            "Includes Relative L2 Error and Cosine Similarity between reference "
            "and transformed feature representations."
        ),
        hyperparams=[],
        components=[]
    )
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_METRIC,
    id="stability_metrics",
    label="Stability and Invariance Metrics",
    description=(
        "Collection of metrics designed to quantify the robustness and invariance "
        "properties of learned features in Phase‑Aware Scattering‑Inspired Encoder–Decoders."
    ),
    variants=VARIANTS,
    default_variant="stability_metrics_standard",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- StabilityMetricsFactory
def StabilityMetricsFactory(
        variant_id: str,
        **kwargs
) -> BaseMetric:
    """
    Public factory dispatcher for stability metrics.

    Parameters
    ----------
    variant_id : str
        The specific identifier for the metric variant.
    **kwargs : Any
        Dynamic builder parameters.

    Returns
    -------
    BaseMetric
        The constructed stability metric instance.

    Raises
    ------
    ValueError
        If the variant_id is not recognized in the registry.
    """
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Stability Variant '{variant_id}' is unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in StabilityMetrics registry.")
        
    debug_logger.debug(f"Factory dispatching stability variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)


FACTORY: Final[Callable[..., BaseMetric]] = StabilityMetricsFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the Stability ElementSpec against package standards.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """
    Validates a specific stability variant specification.

    Parameters
    ----------
    variant_id : str
        The variant key to validate.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(
            f"{variant_id} not found in registered Stability VARIANTS."
        )
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level stability metric specification."""
    # ------------------------------------------------
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a specific stability variant."""
    # ------------------------------------------------
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., BaseMetric]: 
    """Returns the public factory dispatcher for this element."""
    # ------------------------------------------------
    return FACTORY