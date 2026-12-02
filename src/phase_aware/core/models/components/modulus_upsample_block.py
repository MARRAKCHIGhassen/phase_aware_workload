# -*- coding: utf-8 -*-
"""
Phase-aware DT-CWT upsample block.

Extends the previous DTCWTUpsampleBlock by:
  - Accepting complex skip coefficients C_ℓ^{pre} = (a_ℓ, b_ℓ) from the
    scattering-inspired encoder.
  - Computing magnitude A_ℓ and phase Φ_ℓ.
  - Building a gating mask G_ℓ = sigmoid(Conv(ReLU(Conv(concat(A_ℓ, Φ_ℓ))))).
  - Modulating Ũ_ℓ (iDT-CWT output) with G_ℓ.
  - Concatenating [Ũ_ℓ ⊙ G_ℓ, A_ℓ, Φ_ℓ] and passing through a ConvBlock.

All other aspects (DT-CWT coeff handling, shapes) follow the previous
DTCWTUpsampleBlock design.

References:
- Dual-Tree CWT properties and complex phase interpretation:
  Selesnick, "The Dual-Tree Complex Wavelet Transform."
  https://eeweb.engineering.nyu.edu/iselesni/pubs/CWT_Tutorial.pdf
- Complex tensors in PyTorch:
  https://pytorch.org/docs/stable/complex_numbers.html
"""

# Importing Global Libraries
from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Any, Dict, Final, Callable, Optional

# Import custom libraries
from .double_conv_2d_layer import DoubleConv2DLayer

from ....constants import INTERPOLATION_BILINIAR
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

# == ModulusUpsampleBlock ==
class ModulusUpsampleBlock(nn.Module):
    """
    Standard U-Net decoder block using modulus-only scattering skips.

    Inputs:
      - U_in:  (B, base_channels, Hc, Wc)
      - Z_j:   (B, C_in, L, Hj, Wj)  # post-modulus scattering at scale j

    Operation:
      1. Bilinear upsample U_in to Hj x Wj.
      2. Flatten Z_j over orientations: (B, C_in*L, Hj, Wj).
      3. Concatenate [U_up, Z_flat].
      4. Conv block -> U_j.
    """
    
    # ===========

    # -- __init__
    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        L: int,
        kernel_size: int = 3,
        padding: int = 1,
        bias: bool = False,
        inplace: bool = True,
        interpolation: str = INTERPOLATION_BILINIAR, # "bilinear" or "nearest"
        align_corners: bool = False,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.base_channels = base_channels
        
        self.L = L
        self.skip_channels = self.in_channels * self.L

        self.kernel_size = kernel_size
        self.padding = padding
        self.bias = bias
        self.inplace = inplace

        self.interpolation = interpolation
        self.align_corners = align_corners
        if self.interpolation == 'nearest':
            self.align_corners = None

        # Fusion conv: combines [U_gated, A_mag, Phi] -> U_j
        fuse_in_channels = self.base_channels + self.skip_channels
        self.fuse_conv = DoubleConv2DLayer(
            in_channels=fuse_in_channels,
            hidden_channels=self.base_channels,
            out_channels=self.base_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
            inplace=inplace,
        )

    # -- forward
    def forward(
        self,
        bottleneck_in: torch.Tensor,  # (B, C_in, Hc, Wc)
        U_j: torch.Tensor,   # (B, C_lp, H_l, W_l)
    ) -> torch.Tensor:
        """
        Args:
            U_in: feature from coarser scale, shape (B, base_channels, Hc, Wc).
            C_j: complex (or polar) scattering at scale j,
                 shape (B, C_in, L, Hj, Wj, 2) with last dim = (real, imag) OR (A, Phi).

        Returns:
            U_j: decoded feature at this scale, shape (B, base_channels, Hj, Wj).
        """

        # 1. Upsample to match post-modulues spatial size
        # Z_j: (B, C_in, L, Hj, Wj)
        B, C_in, L, Hj, Wj = U_j.shape
        interpolation_kwargs: Dict[str, Any] = {"mode": self.interpolation}
        if self.interpolation in ["bilinear", "bicubic", "linear", "trilinear"]:
            interpolation_kwargs["align_corners"] = self.align_corners
        bottleneck_up = F.interpolate(bottleneck_in, size=(Hj, Wj), **interpolation_kwargs)
        # bottleneck_up = F.interpolate(bottleneck_in, size=(Hj, Wj), mode=self.interpolation, align_corners=self.align_corners)

        # Reshape to flatten orientations into channels
        # U_j_flat = U_j.view(B, C_in * L, Hj, Wj)
        U_j_flat = U_j.reshape(B, C_in * self.L, Hj, Wj)

        # Fusion with modulus
        fusion_in = torch.cat([bottleneck_up, U_j_flat], dim=1)
        block_out = self.fuse_conv(fusion_in)
        return block_out

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="modulus_upsample_block", # Fix this duplicate
    label="Modulus Upsample Block",
    kind="preprocessing",
    description="Converts Image (Numpy/PIL) to Float Tensor [0,1] and moves dimensions to (C,H,W).",
    tags=["preprocessing", "conversion", "tensor"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., nn.Module]] = ModulusUpsampleBlock

# -------------------------------------------------------------------------------------------------------------------

def validate_spec() -> None:
    from ....utils._internal.core import validate_component_spec
    validate_component_spec(SPEC)

def get_spec() -> ComponentSpec:
    return SPEC

def get_factory() -> type:
    return FACTORY
