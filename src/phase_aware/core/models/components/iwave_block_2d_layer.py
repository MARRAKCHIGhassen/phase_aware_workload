# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Inverse Wavelet Blocks
=======================================================================

This module implements the Inverse Wave-Block (iWaveBlock) designed for 
up-sampling operations within a multiresolution encoder-decoder architecture. 
It integrates Inverse Dual-Tree Complex Wavelet Transforms (iDTCWT) with 
skip-connection fusion and convolutional refinement.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
from typing import Final, Callable, List, Any

import torch
from torch import nn

from pytorch_wavelets import DTCWTInverse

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

# == iWaveBlock ==
class iWaveBlock(nn.Module):
    """
    Inverse Wave-Block for spatial up-sampling and feature fusion.

    This block implements the reconstruction logic typically found in the 
    decoder path of wavelet-inspired architectures. It utilizes the 
    Inverse Dual-Tree Complex Wavelet Transform to synthesize high-resolution 
    features from low-frequency approximations and high-frequency details 
    (skips), followed by a fusion step with encoder feature maps.

    Architecture (Ref: Phase-Aware Scattering Roadmap):
    1. Rearrangement of input feature maps into approximation (xl) components.
    2. iDTCWT-based reconstruction using matching wavelet filter banks.
    3. Concatenation of the reconstructed signal with encoder feature skips.
    4. Dimensionality reduction and refinement via Conv-BN-ReLU.

    Parameters
    ----------
    in_channels : int
        The number of input channels from the preceding decoder layer.
    out_channels : int
        The number of output channels after convolutional refinement.
    """

    # ===========

    # -- __init__
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int
    ):
        """
        Initializes the iWaveBlock with iDTCWT and refinement layers.
        """
        # ------------------------------------------------
        super().__init__()
        self.in_ch = in_channels      # must match encoder xl channels (e.g. 512)
        self.out_ch = out_channels    # e.g. 256

        # 1. State Assignment and Logging
        semantic_logger.info(f"Initializing iWaveBlock: {in_channels} -> {out_channels}")
        debug_logger.debug(f"Params: in_ch={in_channels}, out_ch={out_channels}")

        # 2. iDTCWT Reconstruction Engine
        # Initializing with standard Dual-Tree filter banks (near_sym_b and qshift_b)
        # Note: DTCWTInverse must be available in the local or parent namespace.
        self.idtcwt = DTCWTInverse(
            biort='near_sym_b',
            qshift='qshift_b'
        )

        # 3. Refinement and Fusion Stage
        # Concatenation with skip connection doubles the expected input channels
        self.post_conv = nn.Sequential(
            nn.Conv2d(2 * in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    # -- forward
    def forward(
        self, 
        x: torch.Tensor, 
        xh_skip: List[torch.Tensor], 
        x_skip: torch.Tensor
    ) -> torch.Tensor:
        """
        Executes the inverse Wave-Block forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Low-resolution feature map from the decoder of shape (B, C, H, W).
        xh_skip : List[torch.Tensor]
            High-frequency coefficient skip connections from the encoder.
        x_skip : torch.Tensor
            Spatial feature map skip connection from the encoder of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Upsampled and refined feature map of shape (B, out_channels, 2H, 2W).
        """
        # ------------------------------------------------
        B, C, H, W = x.shape
        debug_logger.debug(f"iWaveBlock Forward: input={x.shape}, skip={x_skip.shape}")

        # Low/high from decoder and encoder
        xl = x
        xh = xh_skip   # list of length J; for J=1, len=1

        print("iWaveBlock low/high:", xl.shape, xh[0].shape)

        # ----- 1) Align spatial sizes between low and high -----
        # xh[0]: (B, C_h, 6, H_h, W_h, 2)
        H_min = min(xl.size(2), xh[0].size(3))
        W_min = min(xl.size(3), xh[0].size(4))
        xl = xl[:, :, :H_min, :W_min]
        xh = [xh_lvl[:, :, :, :H_min, :W_min, :] for xh_lvl in xh]

        # ----- 2) Align channels between low and high -----
        C_min = min(xl.size(1), xh[0].size(1))
        xl = xl[:, :C_min]
        xh = [xh_lvl[:, :C_min] for xh_lvl in xh]

        # ----- 3) Inverse DTCWT -----
        x_recon = self.idtcwt((xl, xh))
        debug_logger.debug(f"iDTCWT reconstruction complete. Result shape: {x_recon.shape}")

        # ----- 4) Align and fuse encoder spatial skip -----
        # Crop x_skip to match x_recon
        x_skip_crop = x_skip[:, :x_recon.size(1), :x_recon.size(2), :x_recon.size(3)]
        x_concat = torch.cat([x_recon, x_skip_crop], dim=1)

        # ----- 5) Convolutional refinement -----
        x_out = self.post_conv(x_concat)
        return x_out


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="iwave_block_2d_layer",
    label="Inverse Wavelet Block (2D)",
    kind="layer",
    description=(
        "Advanced reconstruction block utilizing Inverse Dual-Tree Complex "
        "Wavelet Transforms (iDTCWT). Performs up-sampling by merging low-freq "
        "approximations with high-freq skips and encoder spatial features."
    ),
    tags=["wavelet", "upsampling", "dtcwt", "decoder", "fusion"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., nn.Module]] = iWaveBlock

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    # ------------------------------------------------
    """
    Validates the ComponentSpec for the iWaveBlock layer.
    """
    # ------------------------------------------------
    from ....utils._internal.core import validate_component_spec
    semantic_logger.info("Validating iWaveBlock ComponentSpec...")
    validate_component_spec(SPEC)


# -- get_spec
def get_spec() -> ComponentSpec:
    # ------------------------------------------------
    """
    Returns the specification for this component.
    """
    # ------------------------------------------------
    return SPEC


# -- get_factory
def get_factory() -> Any:
    # ------------------------------------------------
    """
    Returns the factory (class constructor) for the iWaveBlock.
    """
    # ------------------------------------------------
    return FACTORY