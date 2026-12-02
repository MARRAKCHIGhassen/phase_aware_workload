# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: SwinIR Wrapper
============================================================

This module provides the integration for SwinIR, a state-of-the-art model 
for image restoration based on the Swin Transformer.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import torch
from typing import Final, Callable, Dict, Any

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

# NOTE: The core architecture is managed through the ExternalModelWrapper.

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- swin_ir_builder
def swin_ir_builder(**kwargs) -> ExternalModelWrapper:
    """
    Constructs a SwinIR wrapper targeting the external implementation.

    Configures the Swin Transformer parameters for various restoration tasks, 
    with a default focus on image denoising.

    Parameters
    ----------
    **kwargs : Any
        Dynamic parameters including in_channels, img_size, and SwinIR-specific 
        hyperparameters like window_size or embed_dim.

    Returns
    -------
    ExternalModelWrapper
        The instantiated wrapper for the remote SwinIR model.
    """
    # ------------------------------------------------
    semantic_logger.info("Builder: Initializing SwinIR (External) wrapper...")

    # 1. Parameter Extraction with defaults
    in_channels = kwargs.pop('in_channels', None)
    if in_channels is None:
        debug_logger.warning(f"No passed in_channels parameter value. Switching to default 1.")
        semantic_logger.warning(f"No passed in_channels parameter value. Switching to default 1.")
        in_channels = 1

    img_size = kwargs.pop('img_size', None)
    if img_size is None:
        debug_logger.warning(f"No passed img_size parameter value. Switching to default 128.")
        semantic_logger.warning(f"No passed img_size parameter value. Switching to default 128.")
        img_size = 128

    # 2. Standard Configuration for SwinIR-M (Denoising)
    config = {
        'upscale': 1,
        'in_chans': in_channels,
        'img_size': img_size,
        'window_size': 8,
        'img_range': 1.0,
        'depths': [6, 6, 6, 6, 6, 6],
        'embed_dim': 180,
        'num_heads': [6, 6, 6, 6, 6, 6],
        'mlp_ratio': 2,
        'upsampler': '',
        'resi_connection': '1conv'
    }

    # 3. Update with dynamic overrides
    config.update(kwargs)
    debug_logger.debug(f"Resolved SwinIR config: upscale={config['upscale']}, embed_dim={config['embed_dim']}")

    return ExternalModelWrapper(
        repo_name='swin_ir',
        import_path='models.network_swinir',
        class_name='SwinIR',
        **config
    )

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANT_SPEC: Final[VariantSpec] = VariantSpec(
    id="external_sota",
    name="swin_ir",
    label="SwinIR",
    description="Swin Transformer for various image restoration tasks",
    hyperparams=[],
    components=[]
)
