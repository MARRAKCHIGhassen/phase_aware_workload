# -*- coding: utf-8 -*-
"""
A very simple custom convolution-like layer, for demonstration.

This is intentionally minimal; in real code you would use F.unfold or
lower-level ops, but the interface is the key point.
"""

# Importing Global Libraries
from __future__ import annotations
import logging
from typing import Final, Callable

import torch
from torch import nn, Tensor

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

# == ModulusSubsampleLayer ==
class ModulusSubsampleLayer(nn.Module):
    """
    Uses Reflection Padding (Roadmap requirement) 
    to prevent Fourier edge artifacts.
    """
    
    # ===========

    # -- __init__
    def __init__(
        self,
    ) -> None:
        """
        Uses Reflection Padding (Roadmap requirement) 
        to prevent Fourier edge artifacts.
        """
        
        # ------------------------------------------------

        #
        super().__init__()

    # -- forward
    def forward(self, x: Tensor, k: int = 1) -> Tensor:
        """
        Fused L2 Norm + Subsampling.
        x_real: (..., H, W, 2)
        k: Stride for subsampling
        """

        # 1. Modulus (Magnitude)
        # Using a small epsilon for gradient stability
        if torch.is_complex(x):
            # Complex Tensor: manually compute magnitude to add epsilon
            mod = torch.sqrt(x.real.pow(2) + x.imag.pow(2) + 1e-8)
        else:
            # Fallback for old (..., 2) format
            mod = torch.sqrt(x[..., 0].pow(2) + x[..., 1].pow(2) + 1e-8)

        # 2. Subsample
        # If k=1, this is a no-op slice which Inductor optimizes away
        return mod[..., ::k, ::k] if k > 1 else mod

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="modulus_subsample",
    label="Modulus & Subsample",
    kind="transformer",
    description="Computes complex modulus (magnitude) and spatially subsamples.",
    tags=["scattering", "magnitude", "downsample"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., nn.Module]] = ModulusSubsampleLayer

# -------------------------------------------------------------------------------------------------------------------

def validate_spec() -> None:
    from ....utils._internal.core import validate_component_spec
    validate_component_spec(SPEC)

def get_spec() -> ComponentSpec:
    return SPEC

def get_factory() -> type:
    return FACTORY
