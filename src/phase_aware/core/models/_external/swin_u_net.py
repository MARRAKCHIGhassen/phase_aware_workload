# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Swin U-Net Wrapper
==================================================================

This module provides a specialized wrapper for the Swin-Unet architecture. 
It leverages the ExternalModelWrapper to interface with external repositories, 
specifically the Swin Transformer-based U-Net for medical image segmentation 
or denoising tasks.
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

# NOTE: Actual architectural implementations are partitioned into the 
# '_unet_decoder' sub-package to maintain a clean, modular structure.
# This file handles the registration and factory dispatching.

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- swin_u_net_builder
def swin_u_net_builder(**kwargs) -> ExternalModelWrapper:
    """
    Orchestrates the construction of a Swin-Unet wrapper by resolving configuration.

    This builder initializes an ExternalModelWrapper targeting the Swin-Unet 
    repository. It handles the dynamic resolution of image dimensions, 
    output channels, and visualization flags.

    Parameters
    ----------
    **kwargs : Any
        Dynamic parameters including:
        - img_size (int): Input image resolution.
        - out_channels (int): Number of output classes or channels.
        - zero_head (bool): Whether to initialize the head weights to zero.
        - vis (bool): Flag to enable visualization of attention maps.

    Returns
    -------
    ExternalModelWrapper
        An instantiated wrapper for the remote Swin-Unet model.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Resolving Swin-Unet (External) parameters...")
    debug_logger.debug(f"Raw builder kwargs: {list(kwargs.keys())}")

    # 1. Image Size Resolution
    img_size = kwargs.pop('img_size', None)
    if img_size is None:
        debug_logger.warning("No passed img_size parameter value. Switching to default 256.")
        semantic_logger.warning("No passed img_size parameter value. Switching to default 256.")
        img_size = 256

    # 2. Output Channels Resolution
    out_channels = kwargs.pop('out_channels', None)
    if out_channels is None:
        debug_logger.warning("No passed out_channels parameter value. Switching to default 1.")
        semantic_logger.warning("No passed out_channels parameter value. Switching to default 1.")
        out_channels = 1

    # 3. Head Initialization Resolution
    zero_head = kwargs.pop('zero_head', None)
    if zero_head is None:
        debug_logger.warning("No passed zero_head parameter value. Switching to default True.")
        semantic_logger.warning("No passed zero_head parameter value. Switching to default True.")
        zero_head = True

    # 4. Visualization Flag Resolution
    vis = kwargs.pop('vis', None)
    if vis is None:
        debug_logger.warning("No passed vis parameter value. Switching to default False.")
        semantic_logger.warning("No passed vis parameter value. Switching to default False.")
        vis = False
    
    debug_logger.debug(f"Resolved external config -> img_size={img_size}, out_ch={out_channels}, vis={vis}")

    def get_swin_unet_config(img_size=224, in_channels=3, out_channels=1):
        """
        Reconstructs the standard Swin-Unet configuration.
        Structure based on Swin-Unet/configs/swin_tiny_patch4_window7_224_lite.yaml
        """
        import ml_collections
        config = ml_collections.ConfigDict()
        
        # Root keys usually required by SwinUnet init
        config.DATA = ml_collections.ConfigDict()
        config.DATA.IMG_SIZE = img_size
        
        config.MODEL = ml_collections.ConfigDict()
        config.MODEL.NUM_CLASSES = out_channels
        config.MODEL.DROP_RATE = 0.0
        config.MODEL.DROP_PATH_RATE = 0.1
        
        # Swin Transformer Specifics
        config.MODEL.SWIN = ml_collections.ConfigDict()
        config.MODEL.SWIN.PATCH_SIZE = 4
        config.MODEL.SWIN.IN_CHANS = 3 # Backbone pretrained on RGB
        config.MODEL.SWIN.EMBED_DIM = 96
        config.MODEL.SWIN.DEPTHS = [2, 2, 6, 2]
        config.MODEL.SWIN.NUM_HEADS = [3, 6, 12, 24]
        config.MODEL.SWIN.WINDOW_SIZE = 8
        config.MODEL.SWIN.MLP_RATIO = 4.0
        config.MODEL.SWIN.QKV_BIAS = True
        config.MODEL.SWIN.QK_SCALE = None
        config.MODEL.SWIN.APE = False      # Absolute Pos Embedding
        config.MODEL.SWIN.PATCH_NORM = True
        config.MODEL.SWIN.FINAL_UPSAMPLE = "expand_first"

        # The model requires this key to decide on gradient checkpointing
        config.TRAIN = ml_collections.ConfigDict()
        config.TRAIN.USE_CHECKPOINT = False

        return config

    config = get_swin_unet_config(img_size=img_size)

    # 5. Model Dispatching
    return ExternalModelWrapper(
        repo_name='',
        import_path='swin_unet.networks.vision_transformer',
        class_name='SwinUnet',
        config=config,
        img_size=img_size,
        num_classes=out_channels,
        zero_head=zero_head,
        vis=vis
    )

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANT_SPEC: Final[VariantSpec] = VariantSpec(
    id="external_sota",
    name="swin_u_net",
    label="Swin-Unet",
    description="Pure Swin Transformer U-Net implementation requiring external repository access.",
    hyperparams=[],
    components=[]
)