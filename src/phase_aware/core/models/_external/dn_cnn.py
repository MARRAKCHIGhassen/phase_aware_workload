# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: DnCNN Model
============================================================

This module provides the implementation of the Denoising Convolutional Neural 
Network (DnCNN). The architecture is designed for residual learning, where 
the network predicts the noise residual to be subtracted from the noisy 
input to recover the clean image.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import torch
import torch.nn as nn
from typing import Final, Callable, Dict, Any

# Import custom libraries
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

# == DnCNN ==
class DnCNN(nn.Module):
    """
    Denoising Convolutional Neural Network (DnCNN) implementation.

    As proposed by Zhang et al. (2017), this architecture utilizes residual 
    learning to predict Gaussian noise. It consists of a sequence of 
    convolutional layers with batch normalization and ReLU activation, 
    terminating in a single convolutional layer without an activation function 
    to output the residual map.

    Parameters
    ----------
    in_channels : int, default=1
        Number of channels in the input image.
    out_channels : int, default=1
        Number of channels in the output residual.
    depth : int, default=17
        Total number of convolutional layers in the network.
    n_channels : int, default=64
        Number of feature channels in the hidden layers.
    bias : bool, default=False
        Whether to enable bias in the convolutional layers.
    """

    # ===========

    # -- __init__
    def __init__(
        self, 
        in_channels: int = 1, 
        out_channels: int = 1, 
        depth: int = 17, 
        n_channels: int = 64, 
        bias: bool = False
    ):
        """
        Initializes the DnCNN architecture with the specified depth and width.
        """
        # ------------------------------------------------
        super().__init__()
        
        semantic_logger.info(f"Initializing DnCNN: depth={depth}, n_channels={n_channels}")
        debug_logger.debug(f"Params: in_ch={in_channels}, out_ch={out_channels}, bias={bias}")

        layers = []
        
        # 1. Entry Layer: Conv + ReLU
        layers.append(nn.Conv2d(in_channels, n_channels, kernel_size=3, padding=1, bias=bias))
        layers.append(nn.ReLU(inplace=True))
        
        # 2. Hidden Layers: (Conv + BN + ReLU) x (depth - 2)
        for i in range(depth - 2):
            layers.append(nn.Conv2d(n_channels, n_channels, kernel_size=3, padding=1, bias=bias))
            layers.append(nn.BatchNorm2d(n_channels))
            layers.append(nn.ReLU(inplace=True))
        
        # 3. Output Layer: Conv
        layers.append(nn.Conv2d(n_channels, out_channels, kernel_size=3, padding=1, bias=bias))
        
        self.dncnn = nn.Sequential(*layers)
        
        # 4. Parameter Initialization
        self._initialize_weights()
    
    # -- _initialize_weights
    def _initialize_weights(self):
        """
        Applies orthogonal initialization to weights as per the original paper.
        """
        # ------------------------------------------------
        debug_logger.debug("Executing DnCNN orthogonal initialization...")
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    # -- forward
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Executes the forward pass and computes the clean image via subtraction.

        Parameters
        ----------
        x : torch.Tensor
            Noisy input tensor of shape (B, C, H, W).

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing:
            - 'pred': The recovered clean image (x - residual).
            - 'residual': The predicted noise residual.
        """
        # ------------------------------------------------
        debug_logger.debug(f"DnCNN Forward pass: input shape {x.shape}")
        
        residual = self.dncnn(x)
        clean = x - residual
        
        return {
            'pred': clean,
            'residual': residual
        }

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- dn_cnn_builder
def dn_cnn_builder(**kwargs) -> DnCNN:
    """
    Orchestrates the construction of a DnCNN instance by resolving parameters.

    Parameters
    ----------
    **kwargs : Any
        Parameters including in_channels, out_channels, depth, n_channels, and bias.

    Returns
    -------
    DnCNN
        The instantiated DnCNN model.
    """
    # ------------------------------------------------
    semantic_logger.info("Builder: Resolving DnCNN parameters...")

    in_channels = kwargs.pop('in_channels', None)
    if in_channels is None:
        debug_logger.warning(f"No passed in_channels parameter value. Switching to default '1'.")
        semantic_logger.warning(f"No passed in_channels parameter value. Switching to default '1'.")
        in_channels = 1

    out_channels = kwargs.pop('out_channels', None)
    if out_channels is None:
        debug_logger.warning(f"No passed out_channels parameter value. Switching to default '1'.")
        semantic_logger.warning(f"No passed out_channels parameter value. Switching to default '1'.")
        out_channels = 1
    
    depth = kwargs.pop('depth', None)
    if depth is None:
        debug_logger.warning(f"No passed depth parameter value. Switching to default '17'.")
        semantic_logger.warning(f"No passed depth parameter value. Switching to default '17.")
        depth = 17

    n_channels = kwargs.pop('n_channels', None)
    if n_channels is None:
        debug_logger.warning(f"No passed n_channels parameter value. Switching to default '64'.")
        semantic_logger.warning(f"No passed n_channels parameter value. Switching to default '64'.")
        n_channels = 64

    bias = kwargs.pop('bias', None)
    if bias is None:
        debug_logger.warning(f"No passed bias parameter value. Switching to default 'False'.")
        semantic_logger.warning(f"No passed bias parameter value. Switching to default 'False'.")
        bias = False

    debug_logger.debug(f"Resolved builder config -> depth={depth}, channels={n_channels}")

    return DnCNN(
        in_channels=in_channels,
        out_channels=out_channels,
        depth=depth,
        n_channels=n_channels,
        bias=bias,
    )

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANT_SPEC: Final[VariantSpec] = VariantSpec(
    id="external_sota",
    name="dn_cnn",
    label="DnCNN",
    description="Standard Residual Denoising CNN (Zhang et al., 2017)",
    hyperparams=[],
    components=[],
)