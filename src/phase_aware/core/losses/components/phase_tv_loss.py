# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Phase TV Loss
==============================================================

This module implements Total Variation (TV) regularization for phase maps.
It enforces intra-scale spatial smoothness by penalizing angular differences
between adjacent pixels in both horizontal and vertical directions.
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
from ....utils._internal.core import angular_distance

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

# == PhaseTVLoss ==
class PhaseTVLoss(nn.Module):
    """
    Intra-scale phase smoothness regularization.

    This objective applies Total Variation (TV) to the phase domain, utilizing
    angular distance to respect the circular nature of phase values.
    """

    # ===========

    # -- __init__
    def __init__(self, **unused: object):
        """
        Initializes the Phase TV loss module.

        Parameters
        ----------
        **unused : object
            Captured arguments for compatibility with generic factory builders.
        """
        # ------------------------------------------------

        super().__init__()
        debug_logger.debug(f"PhaseTVLoss initialized")

    # -- forward
    def forward(self, prediction: Any, target: Any, **kwargs: Any) -> torch.Tensor:
        """
        Calculates the phase Total Variation objective.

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
            Scalar loss representing the accumulated spatial roughness.
        """
        # ------------------------------------------------

        # 1. Structural Validation
        if not isinstance(prediction, dict):
            debug_logger.debug("Prediction is not a dictionary; skipping TV loss.")
            return torch.tensor(0.0, device=prediction.device)

        phase_maps = prediction.get('phase_maps')

        # 2. Logic Check
        if not phase_maps:
            debug_logger.debug("No phase maps found in prediction.")
            return torch.tensor(0.0, device=next(iter(prediction.values())).device)

        debug_logger.debug(f"Applying phase Total Variation to {len(phase_maps)} maps.")
        loss_tv = torch.tensor(0.0, device=phase_maps[0].device)

        # 3. Spatial Gradient Loop
        for phi in phase_maps:
            debug_logger.debug(f"Processing TV for phase map of shape {phi.shape}")

            # Calculate angular gradients
            dx = angular_distance(phi[..., :, 1:], phi[..., :, :-1])
            dy = angular_distance(phi[..., 1:, :], phi[..., :-1, :])

            # Accumulate mean roughness
            loss_tv += (dx.mean() + dy.mean())

        debug_logger.debug(f"Total Phase TV loss: {loss_tv.item():.6f}")
        return loss_tv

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
    id="phase_tv_loss",
    label="Phase Total Variation Smoothness",
    kind="loss",
    description=(
        "Enforces intra-scale spatial smoothness on phase maps. It uses the "
        "angular distance between adjacent pixels to calculate a Total Variation "
        "objective that respects the periodicity of the phase domain."
    ),
    tags=["loss", "regularization", "phase", "smoothness", "tv"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., Any]] = PhaseTVLoss

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """Validates the PhaseTVLoss ComponentSpec against the package core."""
    # ------------------------------------------------
    from ....utils._internal.core import validate_component_spec
    validate_component_spec(SPEC)


# -- get_spec
def get_spec() -> ComponentSpec:
    """Returns the static specification for the phase TV loss component."""
    # ------------------------------------------------
    return SPEC


# -- get_factory
def get_factory() -> Callable[..., Any]:
    """Returns the factory constructor for instantiation."""
    # ------------------------------------------------
    return FACTORY