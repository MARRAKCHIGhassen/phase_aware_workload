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

    conv_depths = kwargs.pop('conv_depths', None)
    if conv_depths is None:
        debug_logger.warning(f"No passed conv_depths parameter value. Switching to default (64, 128, 256, 512, 1024).")
        semantic_logger.warning(f"No passed conv_depths parameter value. Switching to default (64, 128, 256, 512, 1024).")
        conv_depths = (64, 128, 256, 512, 1024)
    
    return ExternalModelWrapper(
        repo_name='wavelet_u_net',
        import_path='unet.unet',
        class_name='UNet2D',
        in_channels=in_channels,
        out_channels=out_channels,
        conv_depths=conv_depths,
    )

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