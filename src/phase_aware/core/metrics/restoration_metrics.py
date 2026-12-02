# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Restoration Metrics
====================================================================

This module provides metrics for evaluating image restoration performance. 
It encapsulates standard signal fidelity measures like PSNR and SSIM, with 
optional support for heavy perceptual metrics like LPIPS, ensuring 
reproducible benchmarking for denoising and super-resolution tasks.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging

import torch
from torchmetrics import Metric, MetricCollection
from torchmetrics.image import (
    PeakSignalNoiseRatio, 
    StructuralSimilarityIndexMeasure, 
    LearnedPerceptualImagePatchSimilarity
)
from typing import Dict, Final, Optional, Tuple, Union, Callable, cast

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

# == RestorationMetrics ==
class RestorationMetrics(BaseMetric):
    """
    Evaluation suite for image restoration and signal recovery.

    This class aggregates multiple metrics into a single collection, providing 
    automated tensor extraction and range-safe processing for Peak 
    Signal-to-Noise Ratio (PSNR), Structural Similarity (SSIM), and 
    Learned Perceptual Image Patch Similarity (LPIPS).

    Attributes
    ----------
    data_range : float
        The dynamic range of the input data (usually 1.0 for normalized tensors).
    collection : MetricCollection
        The internal container for the tracked metrics.
    """
    
    # ===========

    # -- __init__
    def __init__(
        self,
        data_range: float = 1.0,
        include_lpips: bool = False,
        **unused
    ) -> None:
        """
        Initializes the restoration metrics collection.

        Parameters
        ----------
        data_range : float, default=1.0
            The expected maximum value of the signal (e.g., 1.0 or 255.0).
        include_lpips : bool, default=False
            If True, initializes Learned Perceptual Image Patch Similarity. 
            Note that this requires downloading external weights (AlexNet).
        **unused : Any
            Captured arguments for compatibility with builder dispatchers.
        """
        # ------------------------------------------------

        super().__init__()

        semantic_logger.info("Initializing restoration metric collection.")
        debug_logger.debug(f"RestorationMetrics params -> data_range: {data_range}, include_lpips: {include_lpips}")

        # 1. State Configuration
        _raw_metrics = {}
        self.data_range = data_range
        
        # 2. Standard Metrics Registration
        debug_logger.debug("Registering standard signal fidelity metrics: PSNR, SSIM.")
        _raw_metrics = {
            "psnr": PeakSignalNoiseRatio(data_range=data_range),
            "ssim": StructuralSimilarityIndexMeasure(data_range=data_range)
        }
        
        # 3. Optional Perceptual Metrics
        # LPIPS is heavy (downloads AlexNet/VGG), so we make it optional
        if include_lpips:
            semantic_logger.info("Enabling perceptual LPIPS metric (AlexNet backbone).")
            # normalize=True assumes inputs are in [0,1] and scales them to [-1,1] for the model
            _raw_metrics["lpips"] = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True)
        
        self.collection = MetricCollection(cast(Dict[str, Union[Metric, MetricCollection]], _raw_metrics))
        debug_logger.debug("MetricCollection successfully instantiated.")

    
    # -- update
    def update(self, preds: Union[Dict[str, torch.Tensor], torch.Tensor], target: Union[dict, torch.Tensor], **kwargs) -> None:
        """
        Processes a batch of predictions and targets to update metric states.

        Parameters
        ----------
        preds : Union[Dict[str, torch.Tensor], torch.Tensor]
            Predicted tensors or a dictionary containing the 'preds' key.
        target : Union[dict, torch.Tensor]
            Ground truth tensors or a dictionary containing the 'target' key.
        **kwargs : Any
            Additional metadata passed to the extraction logic.
        """
        # ------------------------------------------------

        # 1. Extract Tensors
        extracted_preds, extracted_target = self.get_tensors(preds, target)
        debug_logger.debug(f"Updating restoration metrics for batch shape: {extracted_preds.shape}")

        # 2. Dynamic Clamping
        # Clamp to valid range to prevent NaN in PSNR
        debug_logger.debug(f"Clamping tensors to data_range: [0.0, {self.data_range}]")
        extracted_preds = torch.clamp(extracted_preds, 0.0, self.data_range)
        extracted_target = torch.clamp(extracted_target, 0.0, self.data_range)
        
        # 3. State Accumulation
        if self.collection:
            self.collection.update(extracted_preds, extracted_target)


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- restoration_metrics_standard_builder
def restoration_metrics_standard_builder(**kwargs) -> RestorationMetrics:
    """
    Builder function to instantiate RestorationMetrics from configuration.

    Parameters
    ----------
    **kwargs : Any
        Dynamic parameters including:
        - data_range : float (default 1.0)
        - include_lpips : bool (default False)

    Returns
    -------
    RestorationMetrics
        An instantiated restoration metric object.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Configuring standard restoration metrics suite.")

    # 3. Resolve Phase Regularization Parameters
    data_range = kwargs.pop('data_range', None)
    if data_range is None:
        debug_logger.warning("No 'data_range' provided. Defaulting to 1.0.")
        data_range = 1.0

    include_lpips = kwargs.pop('include_lpips', None)
    if include_lpips is None:
        debug_logger.warning("No 'include_lpips' provided. Defaulting to no LPIPS.")
        include_lpips = False
    
    # 5. Final Aggregation
    semantic_logger.info(f"Fidelity Suite: PSNR/SSIM (LPIPS={'On' if include_lpips else 'Off'})")
    debug_logger.debug(f"Builder configuration finalized -> data_range={data_range}")

    return RestorationMetrics(
        data_range=data_range,
        include_lpips=include_lpips,
        **kwargs
    )


_INTERNAL_BUILDERS = {
    "restoration_metrics_standard": restoration_metrics_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "restoration_metrics_standard": VariantSpec(
        id="restoration_metrics",
        name="restoration_metrics_standard",
        label="Standard Image Restoration suite",
        description=(
            "Standard evaluation variant comprising Peak Signal-to-Noise Ratio (PSNR) "
            "and Structural Similarity (SSIM). Used for assessing signal-level "
            "and structural-level reconstruction quality."
        ),
        hyperparams=[],
        components=[] 
    ),
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_METRIC,
    id="restoration_metrics",
    label="Image Restoration Metrics",
    description=(
        "Specialized metrics for denoising, super-resolution, and signal restoration. "
        "Provides pixel-wise fidelity (PSNR), structural alignment (SSIM), and "
        "optional perceptual consistency (LPIPS)."
    ),
    variants=VARIANTS,
    default_variant="restoration_metrics_standard",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- RestorationMetricsFactory
def RestorationMetricsFactory(
        variant_id: str,
        **kwargs
) -> BaseMetric:
    """
    Public factory dispatcher for restoration metrics.

    Parameters
    ----------
    variant_id : str
        The unique identifier for the metric variant to build.
    **kwargs : Any
        Dynamic parameters for the metric constructor.

    Returns
    -------
    BaseMetric
        The constructed restoration metric instance.

    Raises
    ------
    ValueError
        If the variant_id is not found in the registry.
    """
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Restoration Variant '{variant_id}' is unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in RestorationMetrics registry.")
    
    debug_logger.debug(f"Factory dispatching variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)


FACTORY: Final[Callable[..., BaseMetric]] = RestorationMetricsFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the Restoration ElementSpec against package standards.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """
    Validates a specific restoration variant's integrity.

    Parameters
    ----------
    variant_id : str
        The variant key to validate.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(
            f"{variant_id} not found in registered Restoration VARIANTS."
        )
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level restoration metric specification."""
    # ------------------------------------------------
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a specific metric variant."""
    # ------------------------------------------------
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., BaseMetric]: 
    """Returns the public factory dispatcher for this element."""
    # ------------------------------------------------
    return FACTORY