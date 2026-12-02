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
import torchvision.transforms.functional as TF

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

# == PaddingLayer ==
class PaddingLayer(nn.Module):
    """
    Uses Reflection Padding (Roadmap requirement) 
    to prevent Fourier edge artifacts.
    """
    
    # ===========

    # -- __init__
    def __init__(
        self,
        padding: int | list[int] = 4,
        mode: str = "reflect",
    ) -> None:
        """
        Uses Reflection Padding (Roadmap requirement) 
        to prevent Fourier edge artifacts.
        """
        
        # ------------------------------------------------

        #
        super().__init__()

        self.mode = mode
        
        # Normalize to [left, top, right, bottom]
        if isinstance(padding, int):
            self.pads = [padding] * 4
        elif len(padding) == 2:
            self.pads = [padding[1], padding[0], padding[1], padding[0]]
        elif len(padding) == 4:
            self.pads = padding
        else:
            raise ValueError(f"Unexpected padding values. Either 1, 2, or 4 values are accepted")
        

    # -- forward
    def forward(
            self,
            *tensors: Tensor,
            **kwargs,
    ) -> Union[Tensor, Tuple[Tensor, ...]]:
        """
        Apply reflection padding.
        
        Args:
            x: Tensor of shape (C,H,W).
            
        Returns:
            Padded tensor of shape (C, H+2*padding, W+2*padding).
        """
        results = []
        for _, x in enumerate(tensors):
            results.append(TF.pad(x, self.pads, padding_mode=self.mode))
        return results[0] if len(results) == 1 else tuple(results)

    # -- __repr__
    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"size (left, top, right, bottom) ={self.pads}, "
            f"mode='{self.mode}')"
        )

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="padding",
    label="Padding Transform",
    kind="augmentation",
    description="Reflect-initializated padding of an image by N pixels on all sides.",
    tags=["augmentation", "preprocessing", "image", "cifar10", "bsd"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., nn.Module]] = PaddingLayer

# -------------------------------------------------------------------------------------------------------------------

def validate_spec() -> None:
    from ....utils._internal.core import validate_component_spec
    validate_component_spec(SPEC)

def get_spec() -> ComponentSpec:
    return SPEC

def get_factory() -> type:
    return FACTORY
