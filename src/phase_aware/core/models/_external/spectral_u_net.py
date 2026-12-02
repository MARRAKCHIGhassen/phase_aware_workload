# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Spectral U-Net
============================================================

This module provides the implementation of the Spectral U-Net (M9). 
The architecture utilizes Dual-Tree Complex Wavelet Transforms (DTCWT) 
within specialized WaveBlocks and iWaveBlocks to perform multiresolution 
analysis and synthesis while preserving phase and directional information.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import torch
import torch.nn as nn
from typing import Final, Dict, List
import torch.nn.functional as F



# Import custom libraries
from ..components.wave_block_2d_layer import WaveBlock
from ..components.iwave_block_2d_layer import iWaveBlock
from ..components.double_conv_2d_layer import DoubleConv2DLayer
from ....utils._internal.core import VariantSpec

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

# == SpectralUNet ==
class SpectralUNet(nn.Module):
    """
    Spectral U-Net (M9) - Full Implementation.

    Based on the architecture proposed by Peng et al. (2024), this model 
    incorporates DTCWT-based down-sampling and iDTCWT-based up-sampling. 
    It maintains complex-valued high-frequency skip connections to preserve 
    directional signal details throughout the encoding and decoding stages.

    Parameters
    ----------
    in_channels : int, default=1
        Input image channels (e.g., 1 for grayscale, 3 for RGB).
    out_channels : int, default=1
        Output channels for prediction or segmentation maps.
    base_channels : int, default=32
        The number of feature channels in the initial entry stage.
    depth : int, default=4
        The number of multiresolution encoding/decoding levels.
    **unused : Any
        Additional keyword arguments captured for compatibility.
    """

    # ===========

    # -- __init__
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        **unused
    ):
        """
        Initializes the Spectral U-Net architecture and its sub-components.
        """
        # ------------------------------------------------
        super().__init__()
        assert depth >= 1, "SpectralUNet: depth must be >= 1"

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.depth = depth

        # 1. State Assignment and Logging
        semantic_logger.info(f"Initializing Spectral U-Net (M9): depth={depth}, base_ch={base_channels}")
        debug_logger.debug(f"Parameters: in_ch={in_channels}, out_ch={out_channels}, unused_args={list(unused.keys())}")

        # --- Stem ---
        # (B, Cin, H, W) -> (B, C0, H, W)
        self.stem = DoubleConv2DLayer(
            in_channels=in_channels,
            hidden_channels=base_channels,   
            out_channels=base_channels,
        )
        
        # --- Encoder: WaveBlock2DLayer list ---
        encoders = []
        ch = base_channels
        # after stem: C0 = base_channels
        for _ in range(depth):
            # WaveBlock2DLayer is assumed to do: C_in -> 2*C_in and /2 spatial size
            enc = WaveBlock(
                in_channels=ch,
                out_channels=2 * ch,
            )
            encoders.append(enc)
            ch = 2 * ch  # each encoder doubles channels

        self.encoders = nn.ModuleList(encoders)
        bottleneck_channels = ch  # C_depth

        # --- Bottleneck ---
        # keep channel count fixed at the bottom for simplicity
        self.bottleneck = DoubleConv2DLayer(
            in_channels=bottleneck_channels,
            hidden_channels=bottleneck_channels,
            out_channels=bottleneck_channels,
        )

        # --- Decoder: IWaveBlock2DLayer list ---
        # We go depth times back up:
        # at the bottom we have C_depth, then after each iWaveBlock2DLayer we halve channels.
        decoders = []
        ch = bottleneck_channels
        for _ in range(depth):
            # IWaveBlock2DLayer is assumed to do inverse DTCWT:
            #   in:   x  with channels = ch
            #   skip: high-frequency bands from encoder with channels = ch / 2
            #   out:  channels = ch / 2
            assert ch % 2 == 0, \
                f"SpectralUNet: decoder in_channels {ch} must be even to halve channels."
            dec = iWaveBlock(
                in_channels=ch,
                out_channels=ch // 2,
                # If your IWaveBlock2DLayer takes extra arguments (e.g. wavelet params),
                # add them here; shapes remain the same. [file:37]
            )
            decoders.append(dec)
            ch = ch // 2  # halve after each decoder

        self.decoders = nn.ModuleList(decoders)
        assert ch == base_channels, (
            f"SpectralUNet: final decoder channels {ch} "
            f"do not match base_channels {base_channels}."
        )

        # --- Final conv head ---
        self.out_conv = nn.Conv2d(
            in_channels=base_channels,
            out_channels=out_channels,
            kernel_size=1,
        )

    @staticmethod
    def _check_spatial_compatibility(x: torch.Tensor, depth: int):
        """
        Verify that H and W are divisible by 2^depth, as required by repeated
        DTCWT downsampling with J=1 per level. [web:27][conversation_history:5]
        """
        if x.dim() != 4:
            raise ValueError(
                f"SpectralUNet expects input of shape (B, C, H, W), got {tuple(x.shape)}"
            )
        _, _, H, W = x.shape
        factor = 2 ** depth
        if (H % factor) != 0 or (W % factor) != 0:
            raise ValueError(
                f"SpectralUNet: input spatial size (H={H}, W={W}) must be divisible "
                f"by 2^{depth}={factor} to run {depth} DTCWT levels."
            )
        
    # -- forward
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Executes the Spectral U-Net forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input signal of shape (B, C, H, W).

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing the 'pred' key with the output tensor.
        """
        # ------------------------------------------------
        """
        x: (B, in_channels, H, W), with H,W divisible by 2^depth. [conversation_history:5]
        """

        # --- compatibility check ---
        self._check_spatial_compatibility(x, self.depth)

        # --- stem ---
        x = self.stem(x)  # (B, base_channels, H, W)

        # --- encoder path ---
        # Store high-frequency DTCWT coefficients for each level as skips.
        # Each WaveBlock2DLayer should return (y, yh) where:
        #   y  : lowpass features for next level, (B, 2*C, H/2, W/2)
        #   yh : list or tensor of highpass bands for this level. [file:38][web:27]
        spatial_skips = []   # x_skip for iWaveBlock
        wavelet_skips = []   # xh_skip for iWaveBlock
        for enc in self.encoders:
            spatial_skips.append(x)   # encoder feature BEFORE WaveBlock2DLayer
            x, yh = enc(x)
            wavelet_skips.append(yh)

        # x now has shape (B, C_depth, H/2^depth, W/2^depth)
        x = self.bottleneck(x)  # keep same channels

        # --- decoder path ---
        # Reverse the skip list to match deepest level first.
        spatial_skips = spatial_skips[::-1]
        wavelet_skips = wavelet_skips[::-1]

        for dec, yh, x_skip in zip(self.decoders, wavelet_skips, spatial_skips):
            # IWaveBlock2DLayer is responsible for:
            #   - mapping x to the correct wavelet lowpass channels
            #   - calling DTCWTInverse((low, yh))
            #   - then applying post-conv to produce out_channels = ch/2. [file:37][conversation_history:5]
            x = dec(x, yh, x_skip)

        # x should now have shape (B, base_channels, H, W)
        logits = self.out_conv(x)  # (B, out_channels, H, W)
        return logits
    
    # # -- _initialize_weights
    # def _initialize_weights(self):
    #     """
    #     Initializes weights using Kaiming normal distribution for convolutions.
    #     """
    #     # ------------------------------------------------
    #     debug_logger.debug("Executing Spectral U-Net weight initialization...")
    #     for m in self.modules():
    #         if isinstance(m, nn.Conv2d):
    #             nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    #             if m.bias is not None:
    #                 nn.init.constant_(m.bias, 0)
    #         elif isinstance(m, nn.BatchNorm2d):
    #             nn.init.constant_(m.weight, 1)
    #             nn.init.constant_(m.bias, 0)
        
# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- spectral_u_net_builder
def spectral_u_net_builder(**kwargs) -> SpectralUNet:
    """
    Orchestrates the construction of a SpectralUNet instance.

    Parameters
    ----------
    **kwargs : Any
        Dynamic configuration parameters including in_channels, out_channels, 
        base_channels, and depth.

    Returns
    -------
    SpectralUNet
        The constructed Spectral U-Net model instance.
    """
    # ------------------------------------------------
    semantic_logger.info("Builder: Resolving Spectral U-Net (M9) parameters...")
    debug_logger.debug(f"Raw builder kwargs: {list(kwargs.keys())}")

    # Parameter resolution with fallbacks
    in_channels = kwargs.pop('in_channels', 1)
    if in_channels is None:
        debug_logger.warning("No in_channels provided. Falling back to default: 1.")
        in_channels = 1

    out_channels = kwargs.pop('out_channels', 1)
    if out_channels is None:
        debug_logger.warning("No out_channels provided. Falling back to default: 1.")
        out_channels = 1

    base_channels = kwargs.pop('base_channels', 64)
    if base_channels is None:
        debug_logger.warning("No base_channels provided. Falling back to default: 64.")
        base_channels = 64

    depth = kwargs.pop('depth', 4)
    if depth is None:
        debug_logger.warning("No depth provided. Falling back to default: 4.")
        depth = 4
    
    debug_logger.debug(f"Resolved builder config -> depth={depth}, base_ch={base_channels}")

    model = SpectralUNet(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=base_channels,
        depth=depth,
        **kwargs
    )
    
    semantic_logger.info("Spectral U-Net (M9) built successfully.")
    return model

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANT_SPEC: Final[VariantSpec] = VariantSpec(
    id="external_sota",
    name="spectral_u_net",
    label="Spectral U-Net (M9)",
    description=(
        "Spectral-based U-Net utilizing Dual-Tree Complex Wavelet Transforms "
        "(DTCWT) for directional signal analysis and reconstruction. Preserves "
        "phase information via specialized skip connections."
    ),
    hyperparams=[],
    components=[]
)