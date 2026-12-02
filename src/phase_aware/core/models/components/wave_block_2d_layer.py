# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Wavelet Analysis Blocks
========================================================================

This module provides the Wave-Block (WaveBlock) implementation designed for 
efficient down-sampling within a multiresolution analysis framework. It 
leverages the Dual-Tree Complex Wavelet Transform (DTCWT) to preserve phase 
information and directional features while reducing spatial dimensions.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
from typing import Final, Callable, Tuple, List, Any

from pytorch_wavelets import DTCWTForward
import torch
from torch import nn

try:
    from einops import rearrange, repeat
except ImportError:
    raise ImportError(
        "Spectral U-Net requires: pip install pytorch-wavelets einops"
    )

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

# == WaveBlock ==
class WaveBlock(nn.Module):
    """
    Wave-Block for signal decomposition and spatial down-sampling.

    This block implements the analysis logic for the encoder path of 
    wavelet-inspired architectures. It utilizes the Dual-Tree Complex Wavelet 
    Transform (DTCWT) to decompose the input signal into directional 
    subbands, followed by a pixel-rearrangement strategy and convolutional 
    refinement to produce down-sampled feature maps.

    Architecture (Ref: Phase-Aware Scattering Roadmap):
    1. DTCWT decomposition yielding approximation (xl) and directional detail 
       (xh) coefficients.
    2. Rearrangement of xl via pixel shuffle to align spatial resolution.
    3. Concatenation of rearranged low-frequency and high-frequency components.
    4. Dimensionality reduction and refinement via Conv-BN-ReLU.

    Parameters
    ----------
    in_channels : int
        The number of input feature channels.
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
        # ------------------------------------------------
        """
        Initializes the WaveBlock with DTCWT and refinement layers.
        """
        # ------------------------------------------------
        super().__init__()

        # 1. State Assignment and Logging
        semantic_logger.info(f"Initializing WaveBlock: {in_channels} -> {out_channels}")
        debug_logger.debug(f"Params: in_ch={in_channels}, out_ch={out_channels}")

        # 2. DTCWT Decomposition Engine
        # Configured for a single level (J=1) using near-symmetric biorthogonal 
        # and q-shift filter banks.
        self.dtcwt = DTCWTForward(
            J=1,
            biort='near_sym_b',
            qshift='qshift_b'
        )

        # 3. Refinement and Dimensionality Reduction
        # Input to conv is 16 * in_channels (4 from xl shuffle + 12 from xh orientations).
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 16, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    # -- forward
    def forward(
        self, 
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # ------------------------------------------------
        """
        Executes the Wave-Block forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map of shape (B, C, H, W).

        Returns
        -------
        x_out : torch.Tensor
            The down-sampled and refined feature map of shape (B, out_channels, H/2, W/2).
        xh_list : List[torch.Tensor]
            The high-frequency coefficients (complex) preserved for skip 
            connections in the decoder.
        """
        # ------------------------------------------------
        B, C, H, W = x.shape
        debug_logger.debug(f"WaveBlock Forward: Processing input of shape {x.shape}")

        # 1. DTCWT decomposition
        # xl is (B, C, H/2, W/2); xh_list contains directional details.
        xl, xh_list = self.dtcwt(x)
        xh = xh_list[0] 
        debug_logger.debug(f"DTCWT decomposition complete. xl: {xl.shape}, xh: {xh.shape}")

        # 2. Rearrange xl (Low-frequency) using pixel shuffle logic
        # Redistributes spatial information into the channel dimension.
        xl_rearranged = repeat(xl, 'b c h w -> b (c p1 p2) h w', p1=2, p2=2)  # (B, 4C, H/2, W/2)

        # 3. Rearrange xh (High-frequency)
        # Flattens 6 orientations and real/imaginary components into channels.
        xh_rearranged = rearrange(xh, 'b c ori h w ri -> b (c ori ri) h w')  # (B, 12C, H/2, W/2)

        H_min = min(xl_rearranged.size(2), xh_rearranged.size(2))
        W_min = min(xl_rearranged.size(3), xh_rearranged.size(3))
        xl_rearranged = xl_rearranged[:, :, :H_min, :W_min]
        xh_rearranged = xh_rearranged[:, :, :H_min, :W_min]

        # 4. Feature Fusion via Concatenation
        # Resulting tensor has 16C channels.
        x_concat = torch.cat([xl_rearranged, xh_rearranged], dim=1)
        debug_logger.debug(f"Concatenated subbands shape: {x_concat.shape}")

        # 5. Convolutional refinement
        x_out = self.conv(x_concat)
        
        return x_out, xh_list


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="wave_block_2d_layer",
    label="Wavelet Analysis Block (2D)",
    kind="layer",
    description=(
        "Advanced analysis block utilizing Dual-Tree Complex Wavelet "
        "Transforms (DTCWT). Performs down-sampling while preserving directional "
        "phase information through subband concatenation and pixel-shuffle rearrangement."
    ),
    tags=["wavelet", "downsampling", "dtcwt", "encoder", "directional"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., nn.Module]] = WaveBlock

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    # ------------------------------------------------
    """
    Validates the ComponentSpec for the WaveBlock layer.
    """
    # ------------------------------------------------
    from ....utils._internal.core import validate_component_spec
    semantic_logger.info("Validating WaveBlock ComponentSpec...")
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
    Returns the factory (class constructor) for the WaveBlock.
    """
    # ------------------------------------------------
    return FACTORY