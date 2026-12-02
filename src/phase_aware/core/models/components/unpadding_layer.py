# -*- coding: utf-8 -*-
"""
A very simple custom convolution-like layer, for demonstration.

This is intentionally minimal; in real code you would use F.unfold or
lower-level ops, but the interface is the key point.
"""

# Importing Global Libraries
from __future__ import annotations
import logging
from typing import Final, Union, Tuple, Callable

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

# == UnpaddingLayer ==
class UnpaddingLayer(nn.Module):
    """
    Uses Reflection Padding (Roadmap requirement) 
    to prevent Fourier edge artifacts.
    """
    
    # ===========

    # -- __init__
    def __init__(
        self,
        padding: int | list[int] = 4,
        total_subsampling: int = 1,
    ) -> None:
        """
        Uses Reflection Padding (Roadmap requirement) 
        to prevent Fourier edge artifacts.
        """
        
        # ------------------------------------------------

        #
        super().__init__()

        self.total_subsampling = total_subsampling
        
        # Normalize to [left, top, right, bottom]
        if isinstance(padding, int):
            self.pads = [padding] * 4
        elif len(padding) == 2:
            # Assumed (H, W) input -> (left, right, top, bottom)
            # Correction: TF.pad usually takes (left, top, right, bottom). 
            # If input is [pad_h, pad_w], map to [w, h, w, h]
            self.pads = [padding[1], padding[0], padding[1], padding[0]]
        elif len(padding) == 4:
            self.pads = padding
        else:
            raise ValueError(f"Unexpected padding values. Either 1, 2, or 4 values are accepted")
        

    # -- forward
    def forward(self, x: Tensor) -> Tensor:
        """
        Apply reflection padding.
        
        Args:
            x: Tensor of shape (C,H,W).
            
        Returns:
            Padded tensor of shape (C, H+2*padding, W+2*padding).
        """
        # Calculate current padding at this scale
        current_pads = [p // self.total_subsampling for p in self.pads]
        
        # Unpack: (left, top, right, bottom)
        l, t, r, b = current_pads
        
        # Handle H dimension (Top/Bottom)
        h_start = t
        h_end = -b if b > 0 else None # Python slice x[:-0] is empty, x[:None] is full
        
        # Handle W dimension (Left/Right)
        w_start = l
        w_end = -r if r > 0 else None
        
        return x[..., h_start:h_end, w_start:w_end]

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="unpadding",
    label="Unpadding Transform",
    kind="postprocessing",
    description="Removes padding from an image, accounting for subsampling factors.",
    tags=["cropping", "restoration"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., nn.Module]] = UnpaddingLayer

# -------------------------------------------------------------------------------------------------------------------

def validate_spec() -> None:
    from ....utils._internal.core import validate_component_spec
    validate_component_spec(SPEC)

def get_spec() -> ComponentSpec:
    return SPEC

def get_factory() -> type:
    return FACTORY
