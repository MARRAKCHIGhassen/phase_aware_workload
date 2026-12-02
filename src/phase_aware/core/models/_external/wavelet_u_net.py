# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Wavelet U-Net
============================================================

This module provides the implementation of the Wavelet U-Net (M10). 
The architecture integrates Discrete Wavelet Transforms (DWT) for 
multiresolution down-sampling and Inverse Discrete Wavelet Transforms (IDWT) 
for spatial reconstruction, preserving high-frequency details via wavelet-domain 
skip connections.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import torch
import torch.nn as nn
from typing import Final, Callable, Dict, Any, List

# Import custom libraries
from ..components.dwt_2d_layer import DWT2d
from ..components.idwt_2d_layer import IDWT2d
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

# == WaveletUNet ==
class WaveletUNet(nn.Module):
    """
    Full implementation of the Wavelet U-Net (M10) architecture.

    Based on the multiresolution analysis approach (Agnes et al., 2024), this 
    model replaces traditional pooling with DWT and transposed convolutions with 
    IDWT. It processes the low-frequency approximation subbands through 
    convolutional layers while passing high-frequency detail subbands (LH, HL, HH) 
    directly across the network via skip connections.

    Parameters
    ----------
    in_channels : int, default=1
        The number of input channels (e.g., 1 for grayscale, 3 for RGB).
    out_channels : int, default=1
        The number of output channels for the prediction map.
    base_channels : int, default=64
        The number of feature channels in the first level of the network.
    depth : int, default=4
        The number of multiresolution levels (down-sampling/up-sampling steps).
    wavelet : str, default='haar'
        The wavelet family used for decomposition and reconstruction.
    """

    # ===========

    # -- __init__
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        depth: int = 4,
        wavelet: str = 'haar',
        **unused
    ):
        """
        Initializes the Wavelet U-Net architecture and its sub-components.
        """
        # ------------------------------------------------
        super().__init__()
        
        # 1. Internal State and Logging
        semantic_logger.info(f"Initializing Wavelet U-Net (M10): depth={depth}, wavelet={wavelet}")
        debug_logger.debug(f"Params: in_ch={in_channels}, out_ch={out_channels}, base_ch={base_channels}")
        
        self.depth = depth
        
        # 2. Multiresolution Components
        # Shared DWT/IDWT operators for subband processing
        self.dwt = DWT2d(wavelet=wavelet)
        self.idwt = IDWT2d(wavelet=wavelet)
        
        # 3. Network Stages
        # A. Entry Stage: Initial feature extraction
        self.entry = DoubleConv2DLayer(in_channels, base_channels, base_channels)
        
        # B. Encoder Path: Level-specific LL processing
        self.encoders = nn.ModuleList()
        ch = base_channels
        for i in range(depth):
            debug_logger.debug(f"Encoder Level {i}: {ch} -> {ch * 2}")
            self.encoders.append(DoubleConv2DLayer(ch, ch * 2, ch * 2))
            ch *= 2
        
        # C. Bottleneck: Processing at the coarsest resolution
        debug_logger.debug(f"Bottleneck channels: {ch}")
        self.bottleneck = DoubleConv2DLayer(ch, ch, ch)

        # 1×1 projection to match IDWT channels (1024 → 512)
        self.proj_top = nn.Conv2d(ch, ch // 2, kernel_size=1, bias=False)
        
        self.ll_projs = nn.ModuleList()
        # ch_ll = base_channels * (2 ** depth)  # e.g. 64*16 = 1024 when depth=4

        for i in range(depth):
            input_ch = base_channels * (2 ** (i + 1))  # e.g., 1024 for i=3 (Depth 4)
            output_ch = base_channels * (2 ** i)       # e.g., 512
            self.ll_projs.append(nn.Conv2d(input_ch, output_ch, kernel_size=1, bias=False))

        # D. Decoder Path: Level-specific reconstruction processing
        self.decoders = nn.ModuleList()

        self.decoders.append(DoubleConv2DLayer(ch // 2, ch // 2, ch // 2))
        ch = ch // 2

        for i in range(depth):
            debug_logger.debug(f"Decoder Level {i}: {ch} -> {ch // 2}")
            self.decoders.append(DoubleConv2DLayer(ch, ch // 2, ch // 2))
            ch = ch // 2
        
        # E. Output Stage: 1x1 Convolution for final mapping
        self.output = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        
        # 4. Weight Initialization
        self._initialize_weights()

    # -- _initialize_weights
    def _initialize_weights(self):
        """
        Applies Kaiming normalization to convolutional layers and initializes batch norms.
        """
        # ------------------------------------------------
        debug_logger.debug("Applying weight initialization (Kaiming Normal)...")
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    # -- forward
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Executes the full forward pass of the Wavelet U-Net.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W).

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing the 'pred' key with the output tensor.
        """
        # ------------------------------------------------
        debug_logger.debug(f"Wavelet U-Net Forward: Input shape {x.shape}")

        # 1. Entry Convolution
        x = self.entry(x)
        
        # 2. Encoder Path
        # Stores high-frequency detail subbands for decoder reconstruction
        high_freq_skips = []
        
        for i in range(self.depth):
            # Decompose into LL and (LH, HL, HH)
            ll, high_freqs = self.dwt(x)
            high_freq_skips.append(high_freqs)
            # Process LL approximation subband
            x = self.encoders[i](ll)
            debug_logger.debug(f"Encoder level {i} completed. Shape: {x.shape}")
        
        # 3. Coarsest Level Processing (Bottleneck)
        x = self.bottleneck(x)
        
        # 4. Decoder Path
        # Iterates backwards through skips to reconstruct spatial resolution
        for i in range(self.depth - 1, -1, -1):
            high_freqs = high_freq_skips[i]
            # x has channels C_i+1 (after bottleneck/decoders)
            # if i == self.depth - 1:
            #     # project 1024 → 512 at top level
            #     x = self.proj_top(x)
            proj = self.ll_projs[i]
            x = proj(x)
            # Synthesize spatial resolution from processed approximation and original details
            x = self.idwt(x, high_freqs)
            x = self.decoders[self.depth - 1 - i](x)
            debug_logger.debug(f"Decoder level {self.depth - 1 - i} completed. Shape: {x.shape}")
        
        # 5. Output Mapping
        out = self.output(x)
        
        return {'pred': out}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- wavelet_u_net_builder
def wavelet_u_net_builder(**kwargs) -> Callable[..., torch.Tensor]:
    """
    Orchestrates the construction of a WaveletUNet by resolving configuration keys.

    Parameters
    ----------
    **kwargs : Any
        Dynamic parameters including in_channels, out_channels, base_channels, 
        depth, and wavelet family.

    Returns
    -------
    WaveletUNet
        An instantiated Wavelet U-Net model.
    """
    # ------------------------------------------------
    semantic_logger.info("Builder: Resolving Wavelet U-Net parameters...")
    debug_logger.debug(f"Raw builder kwargs: {list(kwargs.keys())}")

    # Parameter Resolution with Defaults
    in_channels = kwargs.pop('in_channels', None)
    if in_channels is None:
        debug_logger.warning(f"No passed in_channels parameter value. Switching to default 1.")
        semantic_logger.warning(f"No passed in_channels parameter value. Switching to default 1.")
        in_channels = 1

    out_channels = kwargs.pop('out_channels', None)
    if out_channels is None:
        debug_logger.warning(f"No passed out_channels parameter value. Switching to default 1.")
        semantic_logger.warning(f"No passed out_channels parameter value. Switching to default 1.")
        out_channels = 1

    base_channels = kwargs.pop('base_channels', None)
    if base_channels is None:
        debug_logger.warning(f"No passed base_channels parameter value. Switching to default 64.")
        semantic_logger.warning(f"No passed base_channels parameter value. Switching to default 64.")
        base_channels = 64

    depth = kwargs.pop('depth', None)
    if depth is None:
        debug_logger.warning(f"No passed depth parameter value. Switching to default 4.")
        semantic_logger.warning(f"No passed depth parameter value. Switching to default 4.")
        depth = 4

    wavelet = kwargs.pop('wavelet', None)
    if wavelet is None:
        debug_logger.warning(f"No passed wavelet parameter value. Switching to default 'haar'.")
        semantic_logger.warning(f"No passed wavelet parameter value. Switching to default 'haar'.")
        wavelet = 'haar'
    
    model = WaveletUNet(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=base_channels,
        depth=depth,
        wavelet=wavelet,
        **kwargs
    )
    
    semantic_logger.info("Wavelet U-Net (M10) built successfully")
    
    return model

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANT_SPEC: Final[VariantSpec] = VariantSpec(
    id="external_sota",
    name="wavelet_u_net",
    label="Wavelet U-Net (M10)",
    description=(
        "Standard Wavelet-based U-Net architecture utilizing DWT/IDWT "
        "for multiresolution decomposition and reconstruction. Processes "
        "low-frequency approximations while bypassing detail subbands."
    ),
    hyperparams=[],
    components=[]
)