# -*- coding: utf-8 -*-
"""
A very simple custom convolution-like layer, for demonstration.

This is intentionally minimal; in real code you would use F.unfold or
lower-level ops, but the interface is the key point.
"""

# Importing Global Libraries
from __future__ import annotations

import logging

from torch import nn

from typing import Final, Callable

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

# == NoSecondReLuDoubleConv2DLayer_LEAKY ==
class NoSecondReLuDoubleConv2DLayer_LEAKY(nn.Module):
    """
    Uses Reflection Padding (Roadmap requirement) 
    to prevent Fourier edge artifacts.
    """
    
    # ===========

    # -- __init__
    def __init__(
            self,
            in_channels: int,
            hidden_channels: int,
            out_channels: int,
            kernel_size: int = 3,
            padding: int = 1,
            bias: bool = False,
            inplace: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.bias = bias
        self.inplace = inplace
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=kernel_size, padding=padding, bias=bias, padding_mode='reflect'),
            nn.BatchNorm2d(hidden_channels),
            nn.LeakyReLU(inplace=inplace),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=bias, padding_mode='reflect'),
            # No BN/ReLU here; treat as linear correction in coeff space
        )

    # -- forward
    def forward(self, x):
        return self.double_conv(x)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="no_second_relu_double_conv_2d_leaky",
    label="Double Conv Block WITHOUT RELU",
    kind="layer",
    description="Standard Conv-BN-ReLU-Conv-BN-ReLU block.",
    tags=["cnn", "block", "unet"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., nn.Module]] = NoSecondReLuDoubleConv2DLayer_LEAKY

# -------------------------------------------------------------------------------------------------------------------

def validate_spec() -> None:
    from ....utils._internal.core import validate_component_spec
    validate_component_spec(SPEC)

def get_spec() -> ComponentSpec:
    return SPEC

def get_factory() -> type:
    return FACTORY

