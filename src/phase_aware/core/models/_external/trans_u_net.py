# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: TransUNet Wrapper
==================================================================

This module provides the integration for TransUNet, a hybrid model that 
combines CNN encoders with Transformer-based bottlenecks to capture 
long-range dependencies.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import torch
from typing import Final, Callable, Any, Dict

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

# -- trans_u_net_builder
def trans_u_net_builder(**kwargs) -> ExternalModelWrapper:
    """
    Constructs a TransUNet wrapper targeting the external implementation.

    Initializes the model with ViT parameters and image resolution settings 
    required by the TransUNet repository.

    Parameters
    ----------
    **kwargs : Any
        Dynamic parameters including img_size, out_channels, and config objects.

    Returns
    -------
    ExternalModelWrapper
        The instantiated wrapper for the remote TransUNet model.
    """
    # ------------------------------------------------
    semantic_logger.info("Builder: Initializing TransUNet (External) wrapper...")

    # 1. Extract
    out_channels = kwargs.pop('out_channels', None)
    if out_channels is None:
        debug_logger.warning("No passed vis parameter value. Switching to default 1.")
        semantic_logger.warning("No passed vis parameter value. Switching to default 1.")
        out_channels = 2

    img_size = kwargs.pop('img_size', None)
    if img_size is None:
        debug_logger.warning("No passed vis parameter value. Switching to default 256.")
        semantic_logger.warning("No passed vis parameter value. Switching to default 256.")
        img_size = 256

    def get_r50_b16_config(img_size=256, n_classes=2):
        """
        Reconstructs the 'R50-ViT-B_16' configuration using ml_collections.
        Mirrors the logic found in the external repo's vit_seg_configs.py.
        """
        import ml_collections
        config = ml_collections.ConfigDict()
        
        # -- 1. Base ViT-B/16 Settings (The "get_b16_config" part) --
        config.patches = ml_collections.ConfigDict({'size': (16, 16)})
        config.hidden_size = 768
        config.transformer = ml_collections.ConfigDict()
        config.transformer.mlp_dim = 3072
        config.transformer.num_heads = 12
        config.transformer.num_layers = 12
        config.transformer.attention_dropout_rate = 0.0
        config.transformer.dropout_rate = 0.1
        config.patch_size = 16

        # -- 2. ResNet50 Hybrid Settings --
        config.patches.grid = (int(img_size / 16), int(img_size / 16))
        config.resnet = ml_collections.ConfigDict()
        config.resnet.num_layers = (3, 4, 9)
        config.resnet.width_factor = 1

        # -- 3. Decoder & Skip Settings --
        config.classifier = 'seg'
        # Set to None to prevent crash on startup; load weights manually later if needed
        config.pretrained_path = None 
        config.decoder_channels = (256, 128, 64, 16)
        config.skip_channels = [512, 256, 64, 16]
        config.n_skip = 3
        config.activation = 'softmax'

        config.vit_name = 'R50-ViT-B_16'
        
        # Placeholder (Builder will overwrite this)
        config.n_classes = n_classes

        return config
    
    config = get_r50_b16_config(img_size=img_size, n_classes=out_channels)
    
    return ExternalModelWrapper(
        repo_name='TransUNet',
        import_path='networks.vit_seg_modeling',
        class_name='VisionTransformer',
        config=config,
        num_classes=out_channels,
        img_size=img_size,
    )

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANT_SPEC: Final[VariantSpec] = VariantSpec(
    id="external_sota",
    name="trans_u_net",
    label="TransUNet",
    description="Hybrid CNN-Transformer architecture for image segmentation and restoration",
    hyperparams=[],
    components=[]
)
