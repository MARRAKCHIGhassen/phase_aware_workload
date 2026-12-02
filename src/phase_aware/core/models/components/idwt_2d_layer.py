# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Wavelet Reconstruction Layers
=============================================================================

This module provides specialized 2D Inverse Discrete Wavelet Transform (IDWT) 
layers. These implementations focus on signal reconstruction using specific 
wavelet families while maintaining boundary integrity through advanced 
padding strategies.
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

# == IDWT2d ==
class IDWT2d(nn.Module):
    """
    Two-dimensional Inverse Discrete Wavelet Transform (IDWT) Layer.

    This layer performs spatial reconstruction of signals from decomposed 
    wavelet coefficients. It utilizes reflection/circular padding to mitigate 
    boundary artifacts and ensures the output dimensions are correctly 
    upsampled following the multiresolution analysis framework.

    Parameters
    ----------
    wavelet : str, default='haar'
        The name of the wavelet family to be used for reconstruction 
        (e.g., 'haar', 'db2', 'bior1.1').
    mode : str, default='periodization'
        The signal extension mode used during filtering operations to 
        handle boundary conditions.
    """

    # ===========

    # -- __init__
    def __init__(
        self, 
        wavelet: str = 'haar', 
        mode: str = 'periodization'
    ):
        """
        Initializes the IDWT2d layer by fetching wavelet filters.
        """
        # ------------------------------------------------
        super().__init__()

        # 1. Parameter Assignment
        semantic_logger.info(f"Initializing IDWT2d with wavelet: {wavelet}")
        debug_logger.debug(f"Parameters: wavelet={wavelet}, mode={mode}")
        
        self.wavelet = wavelet
        self.mode = mode
        
        # 2. Filter Extraction
        # Fetching reconstruction filters from PyWavelets and converting to Tensors
        w = pywt.Wavelet(wavelet)  # type: ignore
        rec_lo = torch.tensor(w.rec_lo, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        rec_hi = torch.tensor(w.rec_hi, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        
        # Registering buffers for device persistence
        self.register_buffer('rec_lo', rec_lo)
        self.register_buffer('rec_hi', rec_hi)
        
        # Calculate padding required for filter overlap
        self.pad_sizes = len(w.rec_lo) // 2
        debug_logger.debug(f"Registered reconstruction filters. Pad size: {self.pad_sizes}")

    # -- forward
    def forward(
        self, 
        ll: torch.Tensor, 
        high_freqs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """
        Executes the reconstruction pipeline for the wavelet coefficients.

        This method performs upsampling followed by row and column filtering 
        to synthesize the spatial resolution of the original signal.

        Parameters
        ----------
        ll : torch.Tensor
            Low-pass approximation coefficients of shape (B, C, H, W).
        high_freqs : Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A tuple containing (LH, HL, HH) high-frequency detail 
            coefficients, each of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            The reconstructed spatial signal of shape (B, C, 2H, 2W).
        """
        # ------------------------------------------------
        
        lh, hl, hh = high_freqs
        debug_logger.debug(f"Executing IDWT forward pass for tensors of shape {ll.shape}")
        print("IDWT2d bands:", ll.shape, lh.shape, hl.shape, hh.shape)

        # ----- 1) Align channels and spatial size -----
        # Channels: use min across bands
        C_min = min(ll.size(1), lh.size(1), hl.size(1), hh.size(1))
        ll = ll[:, :C_min]
        lh = lh[:, :C_min]
        hl = hl[:, :C_min]
        hh = hh[:, :C_min]

        # Spatial: use min H, W across bands
        H_min = min(ll.size(2), lh.size(2), hl.size(2), hh.size(2))
        W_min = min(ll.size(3), lh.size(3), hl.size(3), hh.size(3))
        ll = ll[:, :, :H_min, :W_min]
        lh = lh[:, :, :H_min, :W_min]
        hl = hl[:, :, :H_min, :W_min]
        hh = hh[:, :, :H_min, :W_min]

        # ----- 2) Zero-insertion upsampling -----
        ll_up = self._upsample(ll)
        lh_up = self._upsample(lh)
        hl_up = self._upsample(hl)
        hh_up = self._upsample(hh)

        # ----- 3) Horizontal reconstruction (rows) -----
        ll_rows = self._filter_rows(ll_up, self.rec_lo)
        lh_rows = self._filter_rows(lh_up, self.rec_hi)
        W_min2 = min(ll_rows.size(-1), lh_rows.size(-1))
        ll_rows = ll_rows[..., :W_min2]
        lh_rows = lh_rows[..., :W_min2]
        lo_rows = ll_rows + lh_rows

        hl_rows = self._filter_rows(hl_up, self.rec_lo)
        hh_rows = self._filter_rows(hh_up, self.rec_hi)
        W_min3 = min(hl_rows.size(-1), hh_rows.size(-1))
        hl_rows = hl_rows[..., :W_min3]
        hh_rows = hh_rows[..., :W_min3]
        hi_rows = hl_rows + hh_rows

        # ----- 4) Vertical reconstruction (cols) -----
        lo = self._filter_cols(lo_rows, self.rec_lo)
        hi = self._filter_cols(hi_rows, self.rec_hi)
        H_min2 = min(lo.size(-1), hi.size(-1))
        lo = lo[..., :H_min2]
        hi = hi[..., :H_min2]

        out = lo + hi
        return out

    # -- _upsample
    def _upsample(self, x: torch.Tensor) -> torch.Tensor:
        """
        Upsamples the input tensor by inserting zeros between samples.

        Parameters
        ----------
        x : torch.Tensor
            Input coefficient tensor of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Zero-padded upsampled tensor of shape (B, C, 2H, 2W).
        """
        # ------------------------------------------------
        B, C, H, W = x.shape
        out = torch.zeros(B, C, 2 * H, 2 * W, device=x.device, dtype=x.dtype)
        out[:, :, ::2, ::2] = x
        return out
    
    # -- _filter_rows
    def _filter_rows(self, x: torch.Tensor, filt: torch.Tensor) -> torch.Tensor:
        """
        Applies horizontal 1D convolution across the rows.

        Parameters
        ----------
        x : torch.Tensor
            The upsampled input tensor.
        filt : torch.Tensor
            The reconstruction filter tensor.

        Returns
        -------
        torch.Tensor
            Row-filtered output.
        """
        # ------------------------------------------------
        B, C, H, W = x.shape
        x_pad = F.pad(x, (self.pad_sizes, self.pad_sizes, 0, 0), mode='circular')
        
        # Reshape for group convolution
        x_flat = x_pad.view(B, C * H, -1)   # [B, C*H, L]
        filt_2d = filt.repeat(C * H, 1, 1)  # [C*H, 1, K]
        
        out = F.conv1d(x_flat, filt_2d, groups=C * H)
        return out.view(B, C, H, -1)
    
    # -- _filter_cols
    def _filter_cols(self, x: torch.Tensor, filt: torch.Tensor) -> torch.Tensor:
        """
        Applies vertical 1D convolution across the columns.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor after row filtering.
        filt : torch.Tensor
            The reconstruction filter tensor.

        Returns
        -------
        torch.Tensor
            Column-filtered (fully reconstructed) output.
        """
        # ------------------------------------------------
        # Transpose to use efficient row-wise operations on columns
        x_t = x.permute(0, 1, 3, 2)
        x_t_pad = F.pad(x_t, (self.pad_sizes, self.pad_sizes, 0, 0), mode='circular')
        
        B, C, W, H = x_t_pad.shape
        x_t_flat = x_t_pad.view(B, C * W, -1)
        filt_2d = filt.repeat(C * W, 1, 1)
        
        out_t = F.conv1d(x_t_flat, filt_2d, groups=C * W)
        out_t = out_t.view(B, C, W, -1)
        
        # Restore original spatial orientation
        return out_t.permute(0, 1, 3, 2)


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="idwt_2d_layer",
    label="2D Inverse Wavelet Transform",
    kind="layer",
    description=(
        "Standard Inverse Discrete Wavelet Transform (IDWT) block using "
        "reconstruction filters for signal synthesis. Supports various "
        "wavelet families and prevents edge artifacts via circular padding."
    ),
    tags=["wavelet", "reconstruction", "synthesis"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., nn.Module]] = IDWT2d

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    # ------------------------------------------------
    """
    Validates the ComponentSpec for the IDWT2d layer.
    """
    # ------------------------------------------------
    from ....utils._internal.core import validate_component_spec
    semantic_logger.info("Validating IDWT2d ComponentSpec...")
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
    Returns the factory (class constructor) for the IDWT2d layer.
    """
    # ------------------------------------------------
    return FACTORY