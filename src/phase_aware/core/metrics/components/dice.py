# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Throughput Metric
==================================================================

This module implements a performance profiling metric used to measure 
system throughput and latency. It tracks the number of samples processed 
over time to provide insights into model efficiency and hardware utilization.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging

import torch
from torchmetrics import Metric
from typing import Final, Callable, Literal, Optional

# Import custom libraries
from ....utils._internal.core import ComponentSpec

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

# == Dice ==
class Dice(Metric):
    """
    Metric to calculate processing throughput and latency.

    Tracks the total number of samples and the cumulative time taken 
    to process batches.

    Attributes
    ----------
    total_samples : torch.Tensor
        Accumulated count of samples processed.
    total_time : torch.Tensor
        Accumulated duration in seconds.
    batch_count : torch.Tensor
        Accumulated count of processed batches.
    """
    
    full_state_update: bool = False
    
    # ===========

    # -- __init__
    def __init__(
        self,
        task: Literal["binary", "multiclass", "multilabel"],
        num_classes: int,
        threshold: float = 0.5,
        ignore_index: Optional[int] = None,
        average: Optional[Literal["macro", "micro", "weighted", "none"]] = None,
    ) -> None:
        """
        Initializes the throughput metric states.
        """
        # ------------------------------------------------

        super().__init__()
        self.task = task
        self.num_classes = num_classes
        self.threshold = threshold
        self.ignore_index = ignore_index
        self.average = average
        
        self.add_state("dice_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_batches", default=torch.tensor(0), dist_reduce_fx="sum")

    def _binary_dice(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # preds, target: [B, H, W] with {0,1}
        preds_fg = preds == 1
        target_fg = target == 1

        preds_flat = preds_fg.view(preds_fg.size(0), -1)
        target_flat = target_fg.view(target_fg.size(0), -1)

        intersection = (preds_flat & target_flat).sum(dim=1).float()
        union = preds_flat.sum(dim=1).float() + target_flat.sum(dim=1).float()

        dice_per_sample = (2.0 * intersection + 1e-6) / (union + 1e-6)
        return dice_per_sample.mean()
    
    def _multiclass_dice(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # preds, target: [B, H, W] with class indices 0..C-1
        C = self.num_classes
        ignore = self.ignore_index

        dices = []
        for c in range(C):
            if ignore is not None and c == ignore:
                continue

            preds_c = preds == c
            target_c = target == c

            preds_flat = preds_c.view(preds_c.size(0), -1)
            target_flat = target_c.view(target_c.size(0), -1)

            intersection = (preds_flat & target_flat).sum(dim=1).float()
            union = preds_flat.sum(dim=1).float() + target_flat.sum(dim=1).float()

            dice_c = (2.0 * intersection + 1e-6) / (union + 1e-6)  # [B]
            dices.append(dice_c.mean())  # scalar per class

        if not dices:
            return torch.tensor(0.0, device=preds.device)

        dices = torch.stack(dices)  # [C_eff]

        if self.average == "macro" or self.average is None:
            return dices.mean()
        elif self.average == "none":
            # Return mean over batch but keep per-class; here we just aggregate as macro.
            return dices
        else:
            # For brevity, micro/weighted are not expanded;
            # if needed you can weight by support.
            return dices.mean()
    
    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:  # type: ignore[override]
        if self.task == "binary":
            if preds.dim() == 4 and preds.size(1) == 1:
                preds = preds.squeeze(1)
            if preds.dtype.is_floating_point:
                preds = (torch.sigmoid(preds) >= self.threshold).long()
            if target.dim() == 4 and target.size(1) == 1:
                target = target.squeeze(1)
            target = target.long()
            dice_val = self._binary_dice(preds, target)
        elif self.task == "multiclass":
            if preds.dim() == 4:
                preds = preds.argmax(dim=1)
            if target.dim() == 4 and target.size(1) == 1:
                target = target.squeeze(1)
            preds = preds.long()
            target = target.long()
            dice_val = self._multiclass_dice(preds, target)
        else:
            raise NotImplementedError("Multilabel Dice not implemented in this snippet")

        self.dice_sum = self.dice_sum + dice_val.detach()
        self.num_batches = self.num_batches + 1

    def compute(self) -> torch.Tensor:  # type: ignore[override]
        if self.num_batches == 0:
            return torch.tensor(0.0, device=self.dice_sum.device)
        return self.dice_sum / self.num_batches
    
    # def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
    #     """
    #     Compute batch-wise Dice.

    #     Binary:
    #       preds: [B, 1, H, W] or [B, H, W] logits/probs
    #       target: [B, 1, H, W] or [B, H, W] indices {0,1}

    #     Multiclass:
    #       preds: [B, C, H, W] logits/probs or [B, H, W] indices
    #       target: [B, H, W] or [B, 1, H, W] indices
    #     """
    #     if self.task == "binary":
    #         # preds: [B, 1, H, W] or [B, H, W] probs/logits
    #         if preds.dim() == 4 and preds.size(1) == 1:
    #             preds = preds.squeeze(1)
    #         if preds.dtype.is_floating_point:
    #             preds = (torch.sigmoid(preds) >= self.threshold).long()
    #         # target: [B, 1, H, W] or [B, H, W]
    #         if target.dim() == 4 and target.size(1) == 1:
    #             target = target.squeeze(1)
    #         target = target.long()

    #         dice_val = self._binary_dice(preds, target)

    #     elif self.task == "multiclass":
    #         # preds: [B, C, H, W] or [B, H, W]
    #         if preds.dim() == 4:
    #             preds = preds.argmax(dim=1)
    #         # target: [B, H, W]
    #         if target.dim() == 4 and target.size(1) == 1:
    #             target = target.squeeze(1)
    #         preds = preds.long()
    #         target = target.long()

    #         dice_val = self._multiclass_dice(preds, target)

    #     else:
    #         raise NotImplementedError("Multilabel Dice not implemented in this snippet")

    #     self.dice_sum += dice_val.detach()
    #     self.num_batches += 1

    # def compute(self) -> torch.Tensor:
    #     if self.num_batches == 0:
    #         return torch.tensor(0.0, device=self.dice_sum.device)
    #     return self.dice_sum / self.num_batches

    # # -- update
    # def update(self, preds: torch.Tensor, target: torch.Tensor):
    #     """
    #     Updates the metric states with new timing data.

    #     Parameters
    #     ----------
    #     batch_size : int
    #         The number of samples in the current batch.
    #     duration_seconds : float
    #         The time taken to process the batch.
    #     """
    #     # ------------------------------------------------

    #     if preds.dim() == 4 and preds.size(1) == 1:
    #         preds = preds.squeeze(1)
    #     if target.dim() == 4 and target.size(1) == 1:
    #         target = target.squeeze(1)

    #     preds = preds.float()
    #     target = target.float()

    #     # Flatten per sample: [B, H*W]
    #     pred_flat = preds.view(preds.size(0), -1)
    #     target_flat = target.view(target.size(0), -1)

    #     intersection = (pred_flat * target_flat).sum(dim=1)
    #     union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

    #     dice_per_sample = (2.0 * intersection + 1e-6) / (union + 1e-6)
    #     return dice_per_sample.mean()

    #     # # CASE 1: Multiclass/2-Channel Output (Background, Lesion)
    #     # # Shape: [Batch, 2, H, W]
    #     # if preds.dim() == 4 and preds.shape[1] == 2:
    #     #     # Convert [B, 2, H, W] -> [B, H, W] using Argmax
    #     #     # Class 0 = Bg, Class 1 = Lesion
    #     #     preds = torch.argmax(preds, dim=1)
            
    #     #     # Ensure shape matches target
    #     #     # If target is [B, 1, H, W], squeeze to [B, H, W]
    #     #     if target.dim() == 4 and target.shape[1] == 1:
    #     #         target = target.squeeze(1)

    #     # # CASE 2: Binary/Single-Channel Output (Logits)
    #     # # Shape: [Batch, 1, H, W]
    #     # elif preds.is_floating_point():
    #     #     preds = (torch.sigmoid(preds) > self.threshold).float()

    #     # # ------------------------------------------------
    #     # # FLATTENING & ACCUMULATION
    #     # # ------------------------------------------------
        
    #     # # Flatten to vectors [N]
    #     # preds = preds.view(-1)
    #     # target = target.view(-1)

    #     # # Ensure types match (e.g. Long vs Float)
    #     # if preds.dtype != target.dtype:
    #     #     target = target.to(preds.dtype)

    #     # self.intersection += (preds * target).sum()
    #     # self.union += preds.sum() + target.sum()

    # # -- compute
    # def compute(self):
    #     """
    #     Calculates final throughput and latency statistics.

    #     Returns
    #     -------
    #     Dict[str, torch.Tensor]
    #         A dictionary containing:
    #         - 'throughput': Samples per second.
    #         - 'latency_ms': Average time per batch in milliseconds.
    #     """
    #     # ------------------------------------------------

    #     return 2 * self.intersection / (self.union + 1e-6)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="dice",
    label="Dice Metric",
    kind="metric",
    description=(
        "Measures processing efficiency by calculating samples per second and "
        "average batch latency. Essential for benchmarking model speed during inference."
    ),
    tags=["profiling", "performance", "metric", "throughput", "latency"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., Metric]] = Dice

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the Throughput Metric ComponentSpec against package standards.
    """
    # ------------------------------------------------
    from ....utils._internal.core import validate_component_spec
    validate_component_spec(SPEC)


# -- get_spec
def get_spec() -> ComponentSpec: 
    """Returns the static specification for the throughput metric."""
    # ------------------------------------------------
    return SPEC


# -- get_factory
def get_factory() -> Callable[..., Metric]: 
    """Returns the factory constructor for instantiation."""
    # ------------------------------------------------
    return FACTORY