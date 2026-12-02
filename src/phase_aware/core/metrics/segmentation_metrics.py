# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Segmentation Metrics
=====================================================================

This module implements a flexible suite of metrics for semantic segmentation. 
It supports binary, multiclass, and multilabel tasks, providing configurable 
averaging strategies and overlap-based measures such as Dice and IoU, as well 
as distance-based measures like Hausdorff Distance.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging

import torch

from torchmetrics import Metric, MetricCollection
from torchmetrics.classification import JaccardIndex, Precision, Recall
from torchmetrics.segmentation import HausdorffDistance
from typing import Dict, Final, List, Literal, Optional, Union, Callable, cast

# Import custom libraries
from ._baseline import BaseMetric
from ..registry import KIND_METRIC
from ...utils._internal.core import ElementSpec, VariantSpec

from .components.dice import Dice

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

# == SegmentationMetrics ==
class SegmentationMetrics(BaseMetric):
    """
    Highly flexible evaluator for semantic segmentation performance.

    This class encapsulates multiple TorchMetrics, allowing for dynamic 
    configuration of tasks (binary, multiclass, multilabel), averaging 
    methods, and specific metrics like Dice Score, IoU (Jaccard Index), 
    Precision, and Recall.

    Attributes
    ----------
    collection : MetricCollection
        The internal container for the registered metrics.
    """
    
    # ===========

    # -- __init__
    def __init__(
        self,
        task: str,
        num_classes: int,
        metrics_list: List[str],
        averages_list: List[str],
        threshold: float = 0.5,
        ignore_index: Optional[int] = None,
        data_range: float = 1.0,
        **unused
    ) -> None:
        """
        Initializes the segmentation metrics collection.

        Parameters
        ----------
        task : str
            The type of segmentation task: 'binary', 'multiclass', or 'multilabel'.
        num_classes : int
            Number of classes (including background).
        metrics_list : List[str]
            List of metric names to include (e.g., ['dice', 'iou']).
        averages_list : List[str]
            List of averaging strategies for multiclass/multilabel tasks.
        threshold : float, default=0.5
            Probability threshold for binarization.
        ignore_index : Optional[int], default=None
            Class index to ignore in metric calculations.
        **unused : Any
            Additional arguments for compatibility.
        """
        # ------------------------------------------------

        super().__init__()
        
        semantic_logger.info(f"Initializing segmentation metrics for {task} task.")
        debug_logger.debug(f"Params -> classes: {num_classes}, metrics: {metrics_list}, averages: {averages_list}")
        self.num_classes = num_classes
        self.threshold = threshold
        self.ignore_index = ignore_index
        self.data_range = data_range
        _raw_metrics = {}
        task_lit = cast(Literal["binary", "multiclass", "multilabel"], task)

        # -- _get_metric_instance
        def _get_metric_instance(name: str, avg: Optional[str] = None, **kwargs) -> Metric:
            """Internal helper to instantiate specific metric classes."""
            # ------------------------------------------------
            # For binary, average is typically ignored/handled internally by torchmetrics (uses threshold)
            # For multiclass, average is mandatory
            avg_arg = cast(Literal["macro", "micro", "weighted", "none"], avg) if task != "binary" else None 
            
            if name == "dice":
                return Dice(
                    task=task_lit,
                    num_classes=num_classes,
                    threshold=threshold,
                    ignore_index=ignore_index,
                    average=avg_arg,
                )
            elif name == "iou":
                return JaccardIndex(
                    task=task_lit,
                    num_classes=num_classes,
                    threshold=threshold,
                    average=avg_arg,
                    ignore_index=ignore_index,
                )
            elif name == "precision":
                return Precision(
                    task=task_lit,
                    num_classes=num_classes,
                    threshold=threshold,
                    average=avg_arg,
                    ignore_index=ignore_index,
                )
            elif name == "recall":
                return Recall(
                    task=task_lit,
                    num_classes=num_classes,
                    threshold=threshold,
                    average=avg_arg,
                    ignore_index=ignore_index,
                )
            elif name == "hausdorff":
                # TorchMetrics HausdorffDistance uses segmentation API.
                # For semantic segmentation, `input_format="index"` matches your logits->argmax usage.
                return HausdorffDistance(
                    num_classes=num_classes,
                    include_background=(ignore_index is None),
                    input_format="index",
                )
            else:
                raise ValueError(f"Unknown metric: {name}")
        
        # 1. Build Collection
        for m_name in metrics_list:
            debug_logger.debug(f"Registering metric: {m_name}")
            if m_name == "hausdorff":
                # Hausdorff usually doesn't have "micro/macro" in the same way, 
                # we add it once as 'hausdorff'.
                _raw_metrics["hausdorff"] = _get_metric_instance("hausdorff", None)
                continue

            if task == "binary":
                # Binary doesn't use the averaging list (it produces one scalar)
                _raw_metrics[m_name] = _get_metric_instance(m_name, None)
            else:
                # Multiclass/Multilabel iterate over requested averages
                for avg in averages_list:
                    suffix = f"_{avg}" if avg != "none" else ""
                    key = f"{m_name}{suffix}"
                    _raw_metrics[key] = _get_metric_instance(m_name, avg)
        
        self.collection = MetricCollection(cast(Dict[str, Union[Metric, MetricCollection]], _raw_metrics))
        debug_logger.debug("Segmentation MetricCollection established.")

    def update(self, preds: torch.Tensor, target: torch.Tensor, **kwargs) -> None:
        # 1) Extract tensors if dicts (BaseMetric already has get_tensors if you need it)
        preds, target = self.get_tensors(preds, target)

        # 2) Shape normalization for preds
        if preds.dim() == 4:
            # Case: logits [B, C, H, W]
            if preds.size(1) == self.num_classes:
                # multiclass / binary with 2 channels -> indices [B, H, W]
                preds = preds.argmax(dim=1)
            elif preds.size(1) == 1:
                # single-channel logits -> threshold to binary indices [B, H, W]
                if preds.is_floating_point():
                    preds = (torch.sigmoid(preds) >= 0.5).long()
                preds = preds.squeeze(1)

        # logits [B, C, H, W] -> indices [B, H, W]
        if preds.dim() == 4 and preds.size(1) == self.collection["iou"].num_classes: # type: ignore
            preds = preds.argmax(dim=1)

        if target.dim() == 4 and target.size(1) == 1:
            target = target.squeeze(1)

        if preds.is_floating_point():
            preds = torch.clamp(preds, 0.0, self.data_range)
        if target.is_floating_point():
            target = torch.clamp(target, 0.0, self.data_range)
        
        if self.collection:
            self.collection.update(preds, target)

    # # -- update
    # def update(self, preds: Union[Dict[str, torch.Tensor], torch.Tensor], target: Union[dict, torch.Tensor], **kwargs) -> None:
    #     """
    #     Updates the internal state with new predictions and targets.

    #     Parameters
    #     ----------
    #     preds : Union[Dict[str, torch.Tensor], torch.Tensor]
    #         Predicted tensors or output dictionary.
    #     target : Union[dict, torch.Tensor]
    #         Ground truth tensors or target dictionary.
    #     **kwargs : Any
    #         Additional metadata for extraction.
    #     """
    #     # ------------------------------------------------

    #     # 1. Extract Tensors
    #     extracted_preds, extracted_target = self.get_tensors(preds, target)
        
    #     # 2. Shape Alignment & Type Conversion
        
    #     # CASE A: Multiclass/Dual-Channel Output [Batch, 2, H, W]
    #     if extracted_preds.dim() == 4 and extracted_preds.shape[1] == 2:
    #         # Collapse to indices (0=BG, 1=Lesion)
    #         extracted_preds = torch.argmax(extracted_preds, dim=1)
            
    #     # CASE B: Binary/Single-Channel Output [Batch, 1, H, W]
    #     elif extracted_preds.dim() == 4 and extracted_preds.shape[1] == 1:
    #         # Sigmoid + Threshold to get 0/1 indices
    #         if extracted_preds.is_floating_point():
    #             extracted_preds = (torch.sigmoid(extracted_preds) > self.threshold).float()
    #         # Squeeze to [Batch, H, W]
    #         extracted_preds = extracted_preds.squeeze(1)
            
    #     # CASE C: Already Spatial [Batch, H, W]
    #     else:
    #         # Assume it's already indices. Do nothing.
    #         pass

    #     # 3. Target Alignment
    #     # If target is [B, 1, H, W], squeeze to [B, H, W]
    #     if extracted_target.dim() == 4 and extracted_target.shape[1] == 1:
    #         extracted_target = extracted_target.squeeze(1)

    #     # 4. Debugging & Safety
    #     # Check for the "Rank 1" bug
    #     if extracted_preds.ndim == 1:
    #          raise RuntimeError("CRITICAL ERROR: Predictions were flattened to Rank 1 inside SegmentationMetrics! Check for '.view(-1)' lines.")

    #     debug_logger.debug(f"Metrics Update -> Preds: {extracted_preds.shape}, Target: {extracted_target.shape}")
        
    #     # 5. Update Collection
    #     # Passes [B, H, W] (Rank 3) to Hausdorff and Dice.
    #     if self.collection:
    #         self.collection.update(extracted_preds, extracted_target)

        # # Extract normalized tensors
        # extracted_preds, extracted_target = self.get_tensors(preds, target)
        # debug_logger.debug(f"Updating segmentation metrics. Input shape: {extracted_preds.shape}")

        # # 2. Shape Alignment Logic
        # # If Preds are [B, 2, H, W] (Multiclass/Binary encoded as 2 channels)
        # # and Target is [B, H, W] (Indices), we must ARGMAX the preds.
        # if extracted_preds.dim() == 4 and extracted_preds.shape[1] == 2:
        #     # Convert [B, 2, H, W] -> [B, H, W] (Indices 0 or 1)
        #     # This makes shapes match for Hausdorff and Dice
        #     extracted_preds = torch.argmax(extracted_preds, dim=1)
        
        # # CASE B: Model outputs [Batch, 1, H, W] (Sigmoid Logits)
        # # (This handles the case if you ever switch back to 1-channel models)
        # elif extracted_preds.dim() == 4 and extracted_preds.shape[1] == 1:
        #     # We don't flatten, but we might need to threshold later. 
        #     # Ideally, Hausdorff prefers indices, so we threshold here to be safe.
        #     extracted_preds = (torch.sigmoid(extracted_preds) > self.threshold).float().squeeze(1)

        # # CASE C: Target is [Batch, 1, H, W]
        # # Squeeze to match preds -> [Batch, H, W]
        # if extracted_target.dim() == 4 and extracted_target.shape[1] == 1:
        #     extracted_target = extracted_target.squeeze(1)
        
        # # Ensure target is squeezed if it comes as [B, 1, H, W]
        # if extracted_target.dim() == 4 and extracted_target.shape[1] == 1:
        #     extracted_target = extracted_target.squeeze(1)
        
        # debug_logger.debug(f"Metrics Update -> Preds: {extracted_preds.shape}, Target: {extracted_target.shape}")

        # # Clamping to valid range
        # # 3. Conditional Clamping (Prevent Data Corruption)
        # # Only clamp if data is continuous float (probabilities).
        # # Do NOT clamp if data is integer indices (result of argmax).
        # if extracted_preds.is_floating_point():
        #     extracted_preds = torch.clamp(extracted_preds, 0.0, self.data_range)
        # if extracted_target.is_floating_point():
        #     extracted_target = torch.clamp(extracted_target, 0.0, self.data_range)
        
        # # 4. Update Collection
        # if self.collection:
        #     self.collection.update(extracted_preds, extracted_target)

        # # 1. Extract Tensors
        # extracted_preds, extracted_target = self.get_tensors(preds, target)
        
        # # 2. Shape Alignment Logic (CRITICAL FIX)
        # # If Preds are [B, 2, H, W] (Multiclass/Binary encoded as 2 channels)
        # # and Target is [B, H, W] (Indices), we must ARGMAX the preds.
        # if extracted_preds.dim() == 4 and extracted_preds.shape[1] == 2:
        #     # Convert [B, 2, H, W] -> [B, H, W] (Indices 0 or 1)
        #     # This makes shapes match for Hausdorff and Dice
        #     extracted_preds = torch.argmax(extracted_preds, dim=1)
        
        

        # debug_logger.debug(f"Metrics Update -> Preds: {extracted_preds.shape}, Target: {extracted_target.shape}")

        # # 3. Clamping (Only if floats; Indices don't need clamping)
        # if extracted_preds.is_floating_point():
        #     extracted_preds = torch.clamp(extracted_preds, 0.0, self.data_range)
        # # Targets are usually indices (Long), clamping not needed or strictly 0/1
        
        # # 4. Update Collection
        # if self.collection:
        #     self.collection.update(extracted_preds, extracted_target)

    # def to_index_format(self, pred_logits: torch.Tensor,
    #                     target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    #     """
    #     Standardize shapes for all metrics.

    #     pred_logits:
    #     - [B, 2, H, W] (logits or probs)
    #     - or [B, H, W] (already indices)
    #     target:
    #     - [B, H, W] (class indices)
    #     - or [B, 1, H, W] (binary mask)

    #     Returns:
    #     preds_idx, target_idx: [B, H, W] with {0,1}.
    #     """
    #     # Predictions
    #     if pred_logits.dim() == 4 and pred_logits.size(1) >= 2:
    #         # logits -> class indices
    #         preds_idx = pred_logits.argmax(dim=1)  # [B, H, W]
    #     elif pred_logits.dim() == 3:
    #         preds_idx = pred_logits
    #     else:
    #         raise ValueError(f"Unsupported pred_logits shape: {tuple(pred_logits.shape)}")

    #     # Targets
    #     if target.dim() == 4 and target.size(1) == 1:
    #         target_idx = target.squeeze(1).long()
    #     elif target.dim() == 3:
    #         target_idx = target.long()
    #     else:
    #         raise ValueError(f"Unsupported target shape: {tuple(target.shape)}")

    #     return preds_idx, target_idx

    # def dice_score_from_index(self, preds_idx: torch.Tensor,
    #                         target_idx: torch.Tensor,
    #                         eps: float = 1e-6) -> torch.Tensor:
    #     """
    #     preds_idx, target_idx: [B, H, W] with {0,1}.
    #     Returns:
    #         scalar tensor: mean Dice over batch (foreground class = 1).
    #     """
    #     if preds_idx.shape != target_idx.shape:
    #         raise ValueError(f"Shape mismatch: preds {preds_idx.shape}, target {target_idx.shape}")

    #     # Foreground masks
    #     preds_fg = (preds_idx == 1).float()
    #     target_fg = (target_idx == 1).float()

    #     # Flatten per sample: [B, H*W]
    #     preds_flat = preds_fg.view(preds_fg.size(0), -1)
    #     target_flat = target_fg.view(target_fg.size(0), -1)

    #     intersection = (preds_flat * target_flat).sum(dim=1)
    #     union = preds_flat.sum(dim=1) + target_flat.sum(dim=1)

    #     dice_per_sample = (2.0 * intersection + eps) / (union + eps)
    #     return dice_per_sample.mean()


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- segmentation_metrics_standard_builder
def segmentation_metrics_standard_builder(**kwargs) -> SegmentationMetrics:
    """
    Builder function to instantiate SegmentationMetrics from project config.

    Parameters
    ----------
    **kwargs : Any
        Dynamic parameters including 'seg_task', 'seg_num_classes', etc.

    Returns
    -------
    SegmentationMetrics
        The constructed segmentation metric suite.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Configuring standard segmentation metrics suite.")
    
    # Resolve Task Parameters
    seg_task = kwargs.pop('seg_task', None)
    if seg_task is None:
        debug_logger.warning("No 'seg_task' provided. Defaulting to 'binary'.")
        seg_task = "binary"

    seg_num_classes = kwargs.pop('seg_num_classes', None)
    if seg_num_classes is None:
        debug_logger.warning("No 'seg_num_classes' provided. Defaulting to 1.")
        seg_num_classes = 1
    
    # Resolve Metric Selection
    seg_metrics = kwargs.pop('seg_metrics', None)
    if seg_metrics is None:
        debug_logger.warning("No 'seg_metrics' provided. Defaulting to dice and iou.")
        seg_metrics = "dice,iou"
    seg_metrics = [s.strip() for s in seg_metrics.split(",") if s.strip()]

    # Resolve Averaging Selection
    seg_averages = kwargs.pop('seg_averages', None)
    if seg_averages is None:
        debug_logger.warning("No 'seg_averages' provided. Defaulting to micro and macro.")
        seg_averages = "micro,macro"
    seg_averages = [s.strip() for s in seg_averages.split(",") if s.strip()]

    # Resolve Threshold and Index Parameters
    seg_threshold = kwargs.pop('seg_threshold', None)
    if seg_threshold is None:
        debug_logger.warning("No 'seg_threshold' provided. Defaulting to 0.5.")
        seg_threshold = 0.5

    seg_ignore_index = kwargs.pop('seg_ignore_index', None)
    if seg_ignore_index is None or seg_ignore_index == -1:
        debug_logger.warning("No 'seg_ignore_index' provided. Defaulting to None.")
        seg_ignore_index = None

    seg_data_range = kwargs.pop('seg_data_range', None)
    if seg_data_range is None:
        debug_logger.warning("No 'seg_data_range' provided. Defaulting to None.")
        seg_data_range = 1.0

    semantic_logger.info(f"Segmentation Suite: {seg_task} task with {len(seg_metrics)} metrics.")

    return SegmentationMetrics(
        task=seg_task,
        num_classes=seg_num_classes,
        metrics_list=seg_metrics,
        averages_list=seg_averages,
        threshold=seg_threshold,
        ignore_index=seg_ignore_index,
        data_range=seg_data_range,
        **kwargs
    )
    

_INTERNAL_BUILDERS = {
    "segmentation_metrics_standard": segmentation_metrics_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "segmentation_metrics_standard": VariantSpec(
        id="segmentation_metrics",
        name="segmentation_metrics_standard",
        label="Standard Segmentation Suite",
        description=(
            "Flexible evaluation variant providing Dice, IoU, Precision, and Recall. "
            "Supports binary, multiclass, and multilabel configurations with "
            "custom averaging."
        ),
        hyperparams=[],
        components=[] 
    ),
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_METRIC,
    id="segmentation_metrics",
    label="Segmentation Metrics",
    description=(
        "Suite of performance metrics for semantic segmentation tasks. Evaluates "
        "spatial alignment and classification accuracy across regions of interest."
    ),
    variants=VARIANTS,
    default_variant="segmentation_metrics_standard",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- SegmentationMetricsFactory
def SegmentationMetricsFactory(
        variant_id: str,
        **kwargs
) -> torch.nn.Module:
    """
    Public factory dispatcher for segmentation metrics.

    Parameters
    ----------
    variant_id : str
        The specific identifier for the metric variant.
    **kwargs : Any
        Dynamic parameters for the builder.

    Returns
    -------
    BaseMetric
        The constructed metric instance.

    Raises
    ------
    ValueError
        If the variant_id is not recognized.
    """
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Segmentation Variant '{variant_id}' is unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in SegmentationMetrics registry.")
        
    debug_logger.debug(f"Factory dispatching variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)


FACTORY: Final[Callable[..., torch.nn.Module]] = SegmentationMetricsFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """Validates the Segmentation ElementSpec against core standards."""
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """
    Validates a specific segmentation variant specification.

    Parameters
    ----------
    variant_id : str
        The variant key to validate.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(
            f"{variant_id} not found in registered Segmentation VARIANTS."
        )
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level segmentation metric specification."""
    # ------------------------------------------------
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a specific metric variant."""
    # ------------------------------------------------
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., torch.nn.Module]: 
    """Returns the public factory dispatcher for this element."""
    # ------------------------------------------------
    return FACTORY