# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Wavelet Analysis Layers
========================================================================

This module provides specialized 2D Discrete Wavelet Transform (DWT) layers. 
These implementations focus on signal decomposition into multiresolution 
subbands (LL, LH, HL, HH) using separable filtering techniques and 
boundary-aware padding.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import pywt
from typing import Final, Callable, Tuple, Any

import torch
from torch import nn
import torch.nn.functional as F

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

# == DWT2d ==
class DWT2d(nn.Module):
    """
    Two-dimensional Discrete Wavelet Transform (DWT) Layer.

    Decomposes an input signal into four subbands: approximation (LL), 
    horizontal detail (LH), vertical detail (HL), and diagonal detail (HH). 
    The implementation utilizes separable 1D convolutions for computational 
    efficiency and supports various wavelet families via PyWavelets filters.

    Parameters
    ----------
    wavelet : str, default='haar'
        The name of the wavelet family used for decomposition (e.g., 'haar', 
        'db2', 'bior1.1').
    mode : str, default='periodization'
        The signal extension mode used to handle boundary conditions 
        during filtering operations.
    """

    # ===========

    # -- __init__
    def __init__(
        self, 
        wavelet: str = 'haar', 
        mode: str = 'periodization'
    ):
        """
        Initializes the DWT2d layer by preparing decomposition filters.
        """
        # ------------------------------------------------
        super().__init__()

        # 1. State Assignment
        semantic_logger.info(f"Initializing DWT2d with wavelet family: {wavelet}")
        debug_logger.debug(f"Configuration: wavelet={wavelet}, mode={mode}")
        
        self.wavelet = wavelet
        self.mode = mode
        
        # 2. Filter Extraction
        # Fetching decomposition filters and reversing them for standard convolution logic
        w = pywt.Wavelet(wavelet) # type: ignore
        dec_lo = torch.tensor(w.dec_lo[::-1], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        dec_hi = torch.tensor(w.dec_hi[::-1], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        
        # Registering filters as buffers to ensure they move with the model (GPU/CPU)
        self.register_buffer('dec_lo', dec_lo)
        self.register_buffer('dec_hi', dec_hi)
        
        # Determining overlap requirements for boundary padding
        self.pad_sizes = len(w.dec_lo) // 2
        debug_logger.debug(f"Decomposition filters registered. Kernel overlap pad size: {self.pad_sizes}")

    # -- forward
    def forward(
        self, 
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Decomposes the input tensor into multiresolution wavelet subbands.

        The process involves padding to ensure even dimensions, followed by 
        separable row filtering and column filtering with downsampling.

        Parameters
        ----------
        x : torch.Tensor
            Input spatial signal of shape (B, C, H, W).

        Returns
        -------
        Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
            A nested tuple (LL, (LH, HL, HH)) where:
            - LL: Approximation component of shape (B, C, H/2, W/2).
            - LH: Horizontal detail component of shape (B, C, H/2, W/2).
            - HL: Vertical detail component of shape (B, C, H/2, W/2).
            - HH: Diagonal detail component of shape (B, C, H/2, W/2).
        """
        # ------------------------------------------------
        B, C, H, W = x.shape
        debug_logger.debug(f"Executing DWT forward pass for input shape: {x.shape}")
        
        # 1. Dimension Normalization
        # Ensuring dimensions are multiples of 2 for symmetric downsampling
        if H % 2 != 0:
            debug_logger.debug("Height is odd; applying reflection padding to ensure symmetry.")
            x = F.pad(x, (0, 0, 0, 1), mode='reflect')
            H += 1
        if W % 2 != 0:
            debug_logger.debug("Width is odd; applying reflection padding to ensure symmetry.")
            x = F.pad(x, (0, 1, 0, 0), mode='reflect')
            W += 1
        
        # 2. Horizontal Decomposition
        # Apply row-wise filters and downsample width
        x_lo, x_hi = self._filter_rows(x)
        
        # 3. Vertical Decomposition
        # Apply column-wise filters and downsample height for each sub-result
        ll = self._filter_cols_and_downsample(x_lo, self.dec_lo)
        lh = self._filter_cols_and_downsample(x_lo, self.dec_hi)
        hl = self._filter_cols_and_downsample(x_hi, self.dec_lo)
        hh = self._filter_cols_and_downsample(x_hi, self.dec_hi)

        print("ll", ll.shape, "lh", lh.shape, "hl", hl.shape, "hh", hh.shape)
        
        return ll, (lh, hl, hh)
    
    # -- _filter_rows
    def _filter_rows(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Applies horizontal filtering and stride-2 downsampling.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W).

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            A tuple (Low, High) containing row-filtered outputs.
        """
        # ------------------------------------------------
        B, C, H, W = x.shape
        
        # Circular padding for periodic signal extension
        x_pad = F.pad(x, (self.pad_sizes, self.pad_sizes, 0, 0), mode='circular')
        
        # Flattening for group convolution across all channels and rows
        x_flat = x_pad.view(B * C * H, 1, -1)
        
        # # Replicating filters for each parallel group
        # filt_lo = self.dec_lo.repeat(B * C * H, 1, 1)
        # filt_hi = self.dec_hi.repeat(B * C * H, 1, 1)
        
        # out_lo = F.conv1d(x_flat, self.dec_lo, stride=2, groups=B * C * H)
        # out_hi = F.conv1d(x_flat, self.dec_lo, stride=2, groups=B * C * H)

        out_lo = F.conv1d(x_flat, self.dec_lo, stride=2)
        out_hi = F.conv1d(x_flat, self.dec_lo, stride=2)
        
        # Restoring spatial organization
        out_lo = out_lo.view(B, C, H, -1)
        out_hi = out_hi.view(B, C, H, -1)
        
        return out_lo, out_hi
    
    # -- _filter_cols_and_downsample
    def _filter_cols_and_downsample(self, x: torch.Tensor, filt: torch.Tensor) -> torch.Tensor:
        """
        Applies vertical filtering and stride-2 downsampling.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor (likely row-filtered) of shape (B, C, H, W).
        filt : torch.Tensor
            The decomposition filter to apply on the columns.

        Returns
        -------
        torch.Tensor
            The fully decomposed and downsampled subband.
        """
        # ------------------------------------------------
        B, C, H, W = x.shape
        
        # Transposing to treat columns as rows for efficient 1D convolution
        x_t = x.permute(0, 1, 3, 2)
        x_t_pad = F.pad(x_t, (self.pad_sizes, self.pad_sizes, 0, 0), mode='circular')
        
        # Parallelizing filtering across all batch elements, channels, and columns
        x_t_flat = x_t_pad.reshape(B * C * W, 1, -1)
        # filt_2d = filt.repeat(B * C * W, 1, 1)
        
        # out_t = F.conv1d(x_t_flat, filt_2d, stride=2, groups=B * C * W)
        out_t = F.conv1d(x_t_flat, filt, stride=2)
        out_t = out_t.view(B, C, W, -1)
        
        # Restoring original orientation (H and W are now halved)
        out = out_t.permute(0, 1, 3, 2)
        
        return out


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="dwt_2d_layer",
    label="2D Discrete Wavelet Transform",
    kind="layer",
    description=(
        "Discrete Wavelet Transform (DWT) layer for multiresolution signal "
        "analysis. Decomposes inputs into approximation and detail subbands "
        "using configurable wavelet filters."
    ),
    tags=["wavelet", "decomposition", "analysis", "multiresolution"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., nn.Module]] = DWT2d

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    # ------------------------------------------------
    """
    Validates the ComponentSpec for the DWT2d layer.
    """
    # ------------------------------------------------
    from ....utils._internal.core import validate_component_spec
    semantic_logger.info("Validating DWT2d ComponentSpec...")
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
    Returns the factory (class constructor) for the DWT2d layer.
    """
    # ------------------------------------------------
    return FACTORY