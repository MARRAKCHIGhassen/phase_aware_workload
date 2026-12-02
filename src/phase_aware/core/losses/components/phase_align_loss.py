# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Phase Align Loss
==================================================================

This module implements cross-scale phase alignment regularization. It ensures
consistency between phase maps at different scales by downsampling fine-scale
phases and calculating the angular distance to coarser-scale phase maps.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging
import torch
import torch.nn as nn
from typing import Final, Callable, Any

# Import custom libraries
from ....utils._internal.core import ComponentSpec
from ....utils._internal.core import complex_pool_phase, angular_distance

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

# == PhaseAlignLoss ==
class PhaseAlignLoss(nn.Module):
    """
    Regularization layer for cross-scale phase alignment.

    This loss penalizes phase inconsistencies between adjacent scales of a
    multiresolution phase representation. It utilizes complex pooling to
    preserve phase integrity during downsampling.
    """

    # ===========

    # -- __init__
    def __init__(self, **unused: object):
        """
        Initializes the phase alignment loss module.

        Parameters
        ----------
        **unused : object
            Captured arguments for compatibility with generic factory builders.
        """
        # ------------------------------------------------

        super().__init__()
        debug_logger.debug(f"PhaseAlignLoss initialized")

    # -- forward
    def forward(self, prediction: Any, target: Any, **kwargs: Any) -> torch.Tensor:
        """
        Calculates the cross-scale phase alignment objective.

        Parameters
        ----------
        prediction : Any
            The model output, expected to be a dictionary containing 'phase_maps'.
        target : Any
            The ground truth (unused in this regularization objective).
        **kwargs : Any
            Additional metadata for the computation.

        Returns
        -------
        torch.Tensor
            Scalar loss representing the mean angular distance across scales.
        """
        # ------------------------------------------------

        # 1. Structural Validation
        if not isinstance(prediction, dict):
            debug_logger.debug("Prediction is not a dictionary; skipping alignment loss.")
            return torch.tensor(0.0, device=prediction.device)

        phase_maps = prediction.get('phase_maps')

        # 2. Logic Check
        if not phase_maps or len(phase_maps) < 2:
            debug_logger.debug("Insufficient phase maps for cross-scale alignment.")
            return torch.tensor(0.0, device=next(iter(prediction.values())).device)

        debug_logger.debug(f"Calculating phase alignment loss across {len(phase_maps)} scales.")
        loss_align = torch.tensor(0.0, device=phase_maps[0].device)

        # 3. Scale Interaction Loop
        for i in range(len(phase_maps) - 1):
            phi_fine = phase_maps[i]
            phi_coarse = phase_maps[i+1]

            debug_logger.debug(f"Aligning scale {i} (shape {phi_fine.shape}) to scale {i+1} (shape {phi_coarse.shape})")

            # Downsample fine phase in complex domain
            phi_fine_down = complex_pool_phase(phi_fine)

            # Spatial alignment for boundary handling
            h = min(phi_fine_down.shape[-2], phi_coarse.shape[-2])
            w = min(phi_fine_down.shape[-1], phi_coarse.shape[-1])

            # Accumulate angular distance
            dist = angular_distance(phi_fine_down[..., :h, :w], phi_coarse[..., :h, :w]).mean()
            loss_align += dist

        debug_logger.debug(f"Total alignment loss: {loss_align.item():.6f}")
        return loss_align

    # -- __repr__
    def __repr__(self) -> str:
        """
        Returns a string representation of the module state.

        Returns
        -------
        str
            State summary.
        """
        # ------------------------------------------------
        return (
            f"{self.__class__.__name__}("
        )

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="phase_align_loss",
    label="Cross-Scale Phase Alignment",
    kind="loss",
    description=(
        "Enforces phase consistency across different hierarchical levels. "
        "It penalizes the angular distance between coarse phases and complex-pooled "
        "fine phases, facilitating multiresolution phase coherence."
    ),
    tags=["loss", "regularization", "phase", "coherence", "multiscale"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., Any]] = PhaseAlignLoss

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """Validates the PhaseAlignLoss ComponentSpec against the package core."""
    # ------------------------------------------------
    from ....utils._internal.core import validate_component_spec
    validate_component_spec(SPEC)


# -- get_spec
def get_spec() -> ComponentSpec:
    """Returns the static specification for the phase alignment loss."""
    # ------------------------------------------------
    return SPEC


# -- get_factory
def get_factory() -> Callable[..., Any]:
    """Returns the factory constructor for instantiation."""
    # ------------------------------------------------
    return FACTORY