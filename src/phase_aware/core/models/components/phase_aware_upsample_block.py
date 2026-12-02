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
from .no_second_relu_double_conv_2d_layer import NoSecondReLuDoubleConv2DLayer
from .no_second_relu_double_conv_2d_layer_sigmoid import NoSecondReLuDoubleConv2DLayer_SIGMOID
from .no_second_relu_double_conv_2d_layer_leaky import NoSecondReLuDoubleConv2DLayer_LEAKY
from .double_conv_2d_layer import DoubleConv2DLayer

from ....constants import INTERPOLATION_BILINIAR
from ....constants import SKIP_STANDARD, SKIP_MODULUS, SKIP_COMPLEX_RAW, SKIP_COMPLEX_MAG_PHASE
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

# == PhaseAwareUpsampleBlock ==
class PhaseAwareUpsampleBlock(nn.Module):
    """
    DT-CWT upsampling with phase-aware gating.

    Inputs at level ℓ:
      - U_coarse: U_{ℓ+1} decoder feature (B, C_in, Hc, Wc), real.
      - A_enc:   A_ℓ^{enc} DT-CWT low-pass (B, C_lp, Hℓ, Wℓ).
      - D_enc:   D_ℓ^{enc} DT-CWT high-pass (B, C_hp, 6, Hℓ, Wℓ, 2).
      - a_l, b_l: pre-modulus complex scattering coefficients
                  (B, C_wav, Hℓ, Wℓ), real tensors.

    Outputs:
      - U_l: decoded feature at level ℓ (B, out_channels, Hℓ, Wℓ).

    Parameters
    ----------
    in_channels : int
        Channels of U_{ℓ+1}.
    wav_channels : int
        Channels of a_ℓ and b_ℓ (C_wav).
    out_channels : int
        Channels of U_ℓ after fusion ConvBlock.
    dtcwt_channels : int
        Channels used for decoder-predicted high-pass corrections
        (per orientation and complex part).
    gate_hidden_channels : int
        Hidden channels in gating conv net (C_mid in theory).
    biort, qshift : str
        Filter sets for DTCWTInverse; must match encoder.
    eps : float
        Numerical epsilon for magnitude.
    """
    
    # ===========

    # -- __init__
    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        L: int,
        skip_type: str = SKIP_COMPLEX_RAW,
        gate_hidden_channels: int = 32,
        kernel_size: int = 3,
        padding: int = 1,
        bias: bool = False,
        inplace: bool = True,
        eps: float = 1e-6,
        interpolation: str = INTERPOLATION_BILINIAR, # "bilinear" or "nearest"
        align_corners: bool = False,
        activation: Optional[str] = None,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.gate_hidden_channels = gate_hidden_channels
        self.base_channels = base_channels
        
        self.L = L
        self.wave_channels = self.in_channels * self.L

        self.kernel_size = kernel_size
        self.padding = padding
        self.bias = bias
        self.inplace = inplace

        self.eps = eps
        self.interpolation = interpolation
        self.align_corners = align_corners

        
        # Setting up [A_mag, Phi] management
        if skip_type == SKIP_STANDARD or skip_type == SKIP_MODULUS:
            semantic_logger.error(
                f"PhaseAwareUpsampleBlock is dedicated to complex skips. use either {SKIP_COMPLEX_RAW} or {SKIP_COMPLEX_MAG_PHASE}"
            )
            debug_logger.error(
                f"PhaseAwareUpsampleBlock is dedicated to complex skips. use either {SKIP_COMPLEX_RAW} or {SKIP_COMPLEX_MAG_PHASE}"
            )
            raise ValueError(
                f"PhaseAwareUpsampleBlock is dedicated to complex skips. use either {SKIP_COMPLEX_RAW} or {SKIP_COMPLEX_MAG_PHASE}"
            )
        if skip_type == SKIP_COMPLEX_RAW:
            semantic_logger.error(
                "PhaseAwareUpsampleBlock transform to mag and phase couple set up."
            )
            debug_logger.error(
                "PhaseAwareUpsampleBlock transform to mag and phase couple set up."
            )
            self.to_mag_phase_fn = self.transform_to_mag_phase_couple
        elif skip_type == SKIP_COMPLEX_MAG_PHASE:
            self.to_mag_phase_fn = self.pass_through_mag_phase
        else:
            semantic_logger.error(
                f"Unknown skip_type: {skip_type}"
            )
            debug_logger.error(
                f"Unknown skip_type: {skip_type}"
            )
            raise ValueError(f"Unknown skip_type: {skip_type}")
        
        # Gating network: takes [A_mag, Phi] -> gate G with base_channels channels
        if activation == 'relu':
            self.gate_net = NoSecondReLuDoubleConv2DLayer(
                in_channels=2 * self.wave_channels,
                hidden_channels=self.gate_hidden_channels,
                out_channels=self.base_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=bias,
                inplace=inplace,
            )
        elif activation == 'sigmoid':
            self.gate_net = NoSecondReLuDoubleConv2DLayer_SIGMOID(
                in_channels=2 * self.wave_channels,
                hidden_channels=self.gate_hidden_channels,
                out_channels=self.base_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=bias,
                inplace=inplace,
            )
        elif activation == 'leaky':
            self.gate_net = NoSecondReLuDoubleConv2DLayer_LEAKY(
                in_channels=2 * self.wave_channels,
                hidden_channels=self.gate_hidden_channels,
                out_channels=self.base_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=bias,
                inplace=inplace,
            )
        else:
            self.gate_net = NoSecondReLuDoubleConv2DLayer(
                in_channels=2 * self.wave_channels,
                hidden_channels=self.gate_hidden_channels,
                out_channels=self.base_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=bias,
                inplace=inplace,
            )

        # Fusion conv: combines [U_gated, A_mag, Phi] -> U_j
        fuse_in_channels = self.base_channels + 2 * self.wave_channels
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
        W_j: torch.Tensor,   # (B, C_lp, H_l, W_l)
    ) -> torch.Tensor:
        """
        Args:
            U_in: feature from coarser scale, shape (B, base_channels, Hc, Wc).
            C_j: complex (or polar) scattering at scale j,
                 shape (B, C_in, L, Hj, Wj, 2) with last dim = (real, imag) OR (A, Phi).

        Returns:
            U_j: decoded feature at this scale, shape (B, base_channels, Hj, Wj).
        """

        # 1. Upsample to match scattering spatial size
        B, C_in, L, Hj, Wj, two = W_j.shape
        interpolation_kwargs: Dict[str, Any] = {"mode": self.interpolation}
        if self.interpolation in ["bilinear", "bicubic", "linear", "trilinear"]:
            interpolation_kwargs["align_corners"] = self.align_corners
        bottleneck_up = F.interpolate(bottleneck_in, size=(Hj, Wj), **interpolation_kwargs)
        # bottleneck_up = F.interpolate(bottleneck_in, size=(Hj, Wj), mode=self.interpolation, align_corners=self.align_corners)

        # 2. Split real/imag or (A, Phi) from last dim
        #    Here we treat C_j[...,0] as "real" and C_j[...,1] as "imag".
        w_magnitude = W_j[..., 0]  # (B, C_in, L, Hj, Wj)
        w_phase = W_j[..., 1]  # (B, C_in, L, Hj, Wj)

        # Reshape to flatten orientations into channels
        w_magnitude_flat = w_magnitude.reshape(B, C_in * L, Hj, Wj)
        w_phase_flat = w_phase.reshape(B, C_in * L, Hj, Wj)

        # 3. Magnitude and phase (works whether a,b are true real/imag or already (A,Phi))
        A_mag, Phi = self.to_mag_phase_fn(w_magnitude_flat, w_phase_flat)

        # 4. Phase‑aware gating
        gate_in = torch.cat([A_mag, Phi], dim=1)  # (B, 2*C_in*L, Hj, Wj)
        G = torch.sigmoid(self.gate_net(gate_in)) # (B, base_channels, Hj, Wj)
        bottlneck_gated = bottleneck_up * G

        # 5. Fusion with magnitude and phase
        fusion_in = torch.cat([bottlneck_gated, A_mag, Phi], dim=1)
        block_out = self.fuse_conv(fusion_in)
        return block_out

    # -- transform_to_mag_phase_couple
    def transform_to_mag_phase_couple(self, a_flat: torch.Tensor, b_flat: torch.Tensor):
        A_mag = torch.sqrt(a_flat * a_flat + b_flat * b_flat + self.eps)
        Phi   = torch.atan2(b_flat, a_flat)
        return A_mag, Phi
    
    # -- pass_through_mag_phase
    def pass_through_mag_phase(self, a_flat: torch.Tensor, b_flat: torch.Tensor):
        return a_flat, b_flat

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="phase_aware_upsample_block",
    label="Through Put Metric",
    kind="preprocessing",
    description="Converts Image (Numpy/PIL) to Float Tensor [0,1] and moves dimensions to (C,H,W).",
    tags=["preprocessing", "conversion", "tensor"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., nn.Module]] = PhaseAwareUpsampleBlock

# -------------------------------------------------------------------------------------------------------------------

def validate_spec() -> None:
    from ....utils._internal.core import validate_component_spec
    validate_component_spec(SPEC)

def get_spec() -> ComponentSpec:
    return SPEC

def get_factory() -> type:
    return FACTORY
