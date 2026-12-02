# -*- coding: utf-8 -*-
"""
DTCWT U-Net Decoder.
Supports M4 (Real), M5 (Mag), M6 (Phase).
"""

# Importing Global Libraries
from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Final, Callable

# Import custom libraries
from ..components.double_conv_2d_layer import DoubleConv2DLayer

from ....constants import INTERPOLATION_BILINIAR
from ....utils._internal.core import VariantSpec, HyperparamSpec, ComponentSpec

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

# == StandardUNetDecoder ==
class StandardUNetDecoder(nn.Module):
    """
    Monolithic (Loop-Based) Scattering Transform.
    
    Processing:
        Iterates over scales (j1, j2) sequentially.
        Pros: Lower peak memory usage (never materializes full 6D tensors).
        Cons: Slower wall-clock time due to lack of kernel fusion/parallelism.
    """
    
    def __init__(
        self,
        in_channels: int = 1, # Grayscale default
        out_channels: int = 1,
        base_channels: int = 64,
        depth: int = 4,
        upsample_stride: int = 2,
        upsample_padding: int = 1,
        upsample_bias: bool = False,
        conv_padding: int = 2,
        conv_bias: bool = False,
        conv_inplace: bool = True,
        interpolation: str = INTERPOLATION_BILINIAR, # "bilinear" or "nearest"
        align_corners: bool = False,
        fuse_kernel_size: int = 1,
        fuse_padding: int = 0,
        fuse_bias: bool = False,
        **unused
    ) -> None:
        super().__init__()
        self.depth = depth

        self.upsample_stride = upsample_stride
        self.upsample_padding = upsample_padding
        self.upsample_bias = upsample_bias

        self.conv_padding = conv_padding
        self.conv_bias = conv_bias
        self.conv_inplace = conv_inplace

        self.interpolation = interpolation
        self.align_corners = align_corners

        self.fuse_kernel_size = fuse_kernel_size
        self.fuse_padding = fuse_padding
        self.fuse_bias = fuse_bias

        self.decoder_ups = nn.ModuleList()
        self.decoder_convs = nn.ModuleList()
        
        feat_ch = in_channels
        for _ in range(depth):
            # Up-conv: reduces channels by 2
            self.decoder_ups.append(
                nn.ConvTranspose2d(
                    feat_ch,
                    feat_ch // 2,
                    kernel_size=2,
                    stride=upsample_stride,
                    padding=upsample_padding,
                    bias=upsample_bias,
                )
            )
            
            # Double Conv: takes cat(skip, up) -> feat_ch // 2
            # Skip has (feat_ch // 2) channels
            # Up has (feat_ch // 2) channels
            # Concat = feat_ch
            # Output = feat_ch // 2
            self.decoder_convs.append(
                DoubleConv2DLayer(
                    feat_ch,
                    feat_ch // 2,
                    feat_ch // 2,
                    padding=conv_padding,
                    bias=conv_bias,
                    inplace=conv_inplace,
                )
            )
            feat_ch //= 2

        self.final = nn.Conv2d(
            base_channels,
            out_channels,
            kernel_size=fuse_kernel_size,
            padding=fuse_padding,
            bias=fuse_bias
        )

    # -- forward
    def forward(self, x, skips):
        """
        """
        # We iterate backwards from bottlenecks
        for i in range(self.depth):
            # 1. Upsample
            x = self.decoder_ups[i](x)
            
            # 2. Get corresponding skip (LIFO)
            skip = skips[-(i+1)]
            
            # 3. Resize if needed (for odd dimensions)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)
                
            # 4. Concat
            x = torch.cat([skip, x], dim=1)
            
            # 5. Conv
            x = self.decoder_convs[i](x)
            
        return self.final(x)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- standard_u_net_decoder_builder
def standard_u_net_decoder_builder(**kwargs) -> Callable[..., torch.Tensor]:
    """
    Standard builder for VectorizedScattering.
    Maps config dictionaries to class arguments.
    """
    # 1. Extract Core Hyperparameters
    # We use .get() with defaults or explicit checks to ensure safety
    # 1. Extract 'params' which contains the model parameters (injected by builders.py)
    params = kwargs.get('params')
    if params is None:
        raise ValueError("AdamOptimizer requires 'params' (model parameters) to be passed during build.")

    in_channels = kwargs.pop('in_channels', None)
    if in_channels is None:
        debug_logger.error("No passed in_channels parameter value.")
        semantic_logger.error("No passed in_channels parameter value.")
        raise ValueError("No passed in_channels parameter value.")
    
    base_channels = kwargs.pop('base_channels', None)
    if base_channels is None:
        debug_logger.error("No passed base_channels parameter value.")
        semantic_logger.error("No passed base_channels parameter value.")
        raise ValueError("No passed base_channels parameter value.")

    out_channels = kwargs.pop('out_channels', None)
    if out_channels is None:
        debug_logger.warning(f"No passed out_channels parameter value. Switching to default '6'.")
        semantic_logger.warning(f"No passed out_channels parameter value. Switching to default '6'.")
        out_channels = 6

    depth = kwargs.pop('depth', None)
    if depth is None:
        debug_logger.warning(f"No passed depth parameter value. Switching to default '4'.")
        semantic_logger.warning(f"No passed depth parameter value. Switching to default '4'.")
        depth = 4

    upsample_stride = kwargs.pop('upsample_stride', None)
    if upsample_stride is None:
        debug_logger.warning(f"No passed upsample_stride parameter value. Switching to default '2'.")
        semantic_logger.warning(f"No passed upsample_stride parameter value. Switching to default '2.")
        upsample_stride = 2

    upsample_padding = kwargs.pop('upsample_padding', None)
    if upsample_padding is None:
        debug_logger.warning(f"No passed upsample_padding parameter value. Switching to default '1'.")
        semantic_logger.warning(f"No passed upsample_padding parameter value. Switching to default '1'.")
        upsample_padding = 1

    upsample_bias = kwargs.pop('upsample_bias', None)
    if upsample_bias is None:
        debug_logger.warning(f"No passed upsample_bias parameter value. Switching to default 'False'.")
        semantic_logger.warning(f"No passed upsample_bias parameter value. Switching to default 'False'.")
        upsample_bias = False

    conv_padding = kwargs.pop('conv_padding', None)
    if conv_padding is None:
        debug_logger.warning(f"No passed conv_padding parameter value. Switching to default '2'.")
        semantic_logger.warning(f"No passed conv_padding parameter value. Switching to default '2.")
        conv_padding = 2

    conv_bias = kwargs.pop('conv_bias', None)
    if conv_bias is None:
        debug_logger.warning(f"No passed conv_bias parameter value. Switching to default 'False'.")
        semantic_logger.warning(f"No passed conv_bias parameter value. Switching to default 'False'.")
        conv_bias = False

    conv_inplace = kwargs.pop('conv_inplace', None)
    if conv_inplace is None:
        debug_logger.warning(f"No passed conv_inplace parameter value. Switching to default 'False'.")
        semantic_logger.warning(f"No passed conv_inplace parameter value. Switching to default 'False'.")
        conv_inplace = False

    interpolation = kwargs.pop('interpolation', None)
    if interpolation is None:
        debug_logger.warning(f"No passed interpolation parameter value. Switching to default 'INTERPOLATION_BILINIAR'.")
        semantic_logger.warning(f"No passed interpolation parameter value. Switching to default 'INTERPOLATION_BILINIAR'.")
        interpolation = INTERPOLATION_BILINIAR

    align_corners = kwargs.pop('align_corners', None)
    if align_corners is None:
        debug_logger.warning(f"No passed align_corners parameter value. Switching to default 'False'.")
        semantic_logger.warning(f"No passed align_corners parameter value. Switching to default 'False'.")
        align_corners = False
    
    fuse_kernel_size = kwargs.pop('fuse_kernel_size', None)
    if fuse_kernel_size is None:
        debug_logger.warning(f"No passed fuse_kernel_size parameter value. Switching to default '1'.")
        semantic_logger.warning(f"No passed fuse_kernel_size parameter value. Switching to default '1.")
        fuse_kernel_size = 1

    fuse_padding = kwargs.pop('fuse_padding', None)
    if fuse_padding is None:
        debug_logger.warning(f"No passed fuse_padding parameter value. Switching to default '0'.")
        semantic_logger.warning(f"No passed fuse_padding parameter value. Switching to default '0'.")
        fuse_padding = 0

    fuse_bias = kwargs.pop('fuse_bias', None)
    if fuse_bias is None:
        debug_logger.warning(f"No passed fuse_bias parameter value. Switching to default 'False'.")
        semantic_logger.warning(f"No passed fuse_bias parameter value. Switching to default 'False'.")
        fuse_bias = False

    return StandardUNetDecoder(
        in_channels=in_channels,
        base_channels=base_channels,
        out_channels=out_channels,
        depth=depth,
        upsample_stride=upsample_stride,
        upsample_padding=upsample_padding,
        upsample_bias=upsample_bias,
        conv_padding=conv_padding,
        conv_bias=conv_bias,
        conv_inplace=conv_inplace,
        interpolation=interpolation,
        align_corners=align_corners,
        fuse_kernel_size=fuse_kernel_size,
        fuse_padding=fuse_padding,
        fuse_bias=fuse_bias,
        **kwargs
    )

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANT_SPEC: Final[VariantSpec] = VariantSpec(
    id="u_net_decoder",
    name="standard_u_net_decoder",
    label="Standard Decoder",
    description="Standard configuration for M4/M5/M6 decoders.",
    hyperparams=[],
    components=[]
)

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="standard_u_net_decoder",
    label="Morlet Grid Bank",
    kind="generator",
    description="Generates a stack of Morlet wavelets (K, M, N) in Fourier domain.",
    tags=["wavelets", "fourier", "filterbank"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., nn.Module]] = StandardUNetDecoder

# -------------------------------------------------------------------------------------------------------------------

def validate_spec() -> None:
    from ....utils._internal.core import validate_component_spec
    validate_component_spec(SPEC)

def get_spec() -> ComponentSpec:
    return SPEC

def get_factory() -> type:
    return FACTORY
