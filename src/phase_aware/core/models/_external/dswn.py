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
from ._external_model_wrapper import ExternalModelWrapper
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

# == DSWNWrapper ==
class DSWNWrapper(nn.Module):
    """
    """

    # ===========

    # -- __init__
    def __init__(
        self,
        opt,
        **unused
    ):
        """
        Initializes the Spectral U-Net architecture and its sub-components.
        """
        # ------------------------------------------------
        super().__init__()
        
        self.model = ExternalModelWrapper(
            repo_name='dswn',
            import_path='network',
            class_name='DSWN',
            opt=opt,
        )
    
    # -- forward
    def forward(self, x: torch.Tensor):
        """"""

        # Adaptation for bsd
        x_rgb = x.repeat(1, 3, 1, 1)

        # apply
        out_rgb = self.model(x_rgb)['pred']

        return out_rgb[:, 0:1, :, :] 

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- dswn_builder
def dswn_builder(**kwargs):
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
    # in_channels = kwargs.pop('in_channels', 1)
    # if in_channels is None:
    #     debug_logger.warning("No in_channels provided. Falling back to default: 1.")
    #     in_channels = 1

    # out_channels = kwargs.pop('out_channels', 1)
    # if out_channels is None:
    #     debug_logger.warning("No out_channels provided. Falling back to default: 1.")
    #     out_channels = 1

    # base_channels = kwargs.pop('base_channels', 64)
    # if base_channels is None:
    #     debug_logger.warning("No base_channels provided. Falling back to default: 64.")
    #     base_channels = 64

    # depth = kwargs.pop('depth', 4)
    # if depth is None:
    #     debug_logger.warning("No depth provided. Falling back to default: 4.")
    #     depth = 4
    
    def get_dswn_config():
        """
        Reconstructs the standard Swin-Unet configuration.
        Structure based on Swin-Unet/configs/swin_tiny_patch4_window7_224_lite.yaml
        """
        import ml_collections
        config = ml_collections.ConfigDict()
        
        # Root keys usually required by SwinUnet init
        config = ml_collections.ConfigDict()
        config.pad = "reflect"
        config.norm = "none"

        return config

    config = get_dswn_config()
    
    # debug_logger.debug(f"Resolved builder config -> depth={depth}, base_ch={base_channels}")

    model = DSWNWrapper(
        opt=config,
        **kwargs
    )
    
    semantic_logger.info("DSWN built successfully.")
    return model

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANT_SPEC: Final[VariantSpec] = VariantSpec(
    id="external_sota",
    name="dswn",
    label="Spectral U-Net (M9)",
    description=(
        "Spectral-based U-Net utilizing Dual-Tree Complex Wavelet Transforms "
        "(DTCWT) for directional signal analysis and reconstruction. Preserves "
        "phase information via specialized skip connections."
    ),
    hyperparams=[],
    components=[]
)