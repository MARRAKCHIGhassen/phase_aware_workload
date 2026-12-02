# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Standard U-Net
==============================================================

This module implements the classic U-Net architecture (Ronneberger et al., 2015).
It is designed as a symmetric encoder-decoder with skip connections, utilizing
DoubleConv2D blocks for feature extraction and MaxPool2D/ConvTranspose2d 
for spatial resolution changes.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Final, Optional, Callable, Any, List

# Import custom libraries
from .components.double_conv_2d_layer import DoubleConv2DLayer
from ...constants import KIND_MODEL
from ...utils._internal.core import ElementSpec, VariantSpec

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

# == UNet ==
class UNet(nn.Module):
    """
    Standard U-Net architecture for image-to-image translation tasks.

    This implementation follows the contract:
    1. Encoder: Successive application of pooling and Double Convolution blocks.
    2. Bottleneck: The deepest feature representation.
    3. Decoder: Upsampling followed by concatenation with skip connections 
       and Double Convolution blocks.

    Attributes
    ----------
    depth : int
        The number of downsampling/upsampling levels in the network.
    encoder_convs : nn.ModuleList
        List of DoubleConv2D layers for the contracting path.
    pool : nn.MaxPool2d
        Standard 2x2 max-pooling operation.
    decoder_ups : nn.ModuleList
        List of ConvTranspose2d layers for increasing spatial resolution.
    decoder_convs : nn.ModuleList
        List of DoubleConv2D layers for processing concatenated features.
    outc : nn.Conv2d
        Final 1x1 convolution layer to project features to output channels.
    """

    # ===========

    # -- __init__
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        depth: int = 4,
        **unused
    ) -> None:
        """
        Initializes the U-Net architecture with configurable depth and width.

        Parameters
        ----------
        in_channels : int, optional
            Number of input image channels, by default 1.
        out_channels : int, optional
            Number of target output channels, by default 1.
        base_channels : int, optional
            Number of filters in the first layer, doubling at each level, by default 64.
        depth : int, optional
            Number of downsampling operations, by default 4.
        **unused : Any
            Additional keyword arguments ignored during initialization.
        """
        # ------------------------------------------------

        super().__init__()
        
        self.depth = depth
        semantic_logger.info(f"Building Standard U-Net (depth={depth}, base_channels={base_channels})")
        debug_logger.debug(f"Initializing U-Net structure: in={in_channels}, out={out_channels}")

        # 1. Base Components
        self.pool = nn.MaxPool2d(2)
        self.encoder_convs = nn.ModuleList()
        
        # 2. Encoder (Down Path) Construction
        debug_logger.debug("Constructing Encoder Path...")
        # Input layer (Level 0)
        self.encoder_convs.append(DoubleConv2DLayer(in_channels, base_channels, base_channels))
        
        feat_ch = base_channels
        for i in range(depth):
            # Successive Downsampling blocks
            debug_logger.debug(f"Encoder Level {i+1}: channels {feat_ch} -> {feat_ch * 2}")
            self.encoder_convs.append(DoubleConv2DLayer(feat_ch, feat_ch * 2, feat_ch * 2))
            feat_ch *= 2
            
        # 3. Decoder (Up Path) Construction
        debug_logger.debug("Constructing Decoder Path...")
        self.decoder_ups = nn.ModuleList()
        self.decoder_convs = nn.ModuleList()
        
        for j in range(depth):
            debug_logger.debug(f"Decoder Level {depth - j}: channels {feat_ch} -> {feat_ch // 2}")
            # Upsampling operation (reduces channel depth)
            self.decoder_ups.append(nn.ConvTranspose2d(feat_ch, feat_ch // 2, kernel_size=2, stride=2))
            
            # Post-concatenation convolution
            # Concatenation brings: (feat_ch // 2 from up) + (feat_ch // 2 from skip) = feat_ch
            self.decoder_convs.append(DoubleConv2DLayer(feat_ch, feat_ch // 2, feat_ch // 2))
            feat_ch //= 2
            
        # 4. Final Output Projection
        self.outc = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        debug_logger.debug("U-Net initialization complete.")

    # -- forward
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Executes the U-Net forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape (B, C_in, H, W).

        Returns
        -------
        torch.Tensor
            Output prediction tensor of shape (B, C_out, H, W).
        """
        # ------------------------------------------------

        # -- Encoding Path --
        debug_logger.debug(f"Forward pass started. Input shape: {x.shape}")
        skips: List[torch.Tensor] = []
        
        # First block: extract features before pooling
        x = self.encoder_convs[0](x)
        skips.append(x)
        debug_logger.debug(f"L0 Encoder features extracted. Shape: {x.shape}")
        
        # Iterative pooling and encoding
        for i in range(1, self.depth + 1):
            x = self.pool(x)
            x = self.encoder_convs[i](x)
            # Store features for skip connections (except the deepest bottleneck)
            if i < self.depth:
                skips.append(x)
                debug_logger.debug(f"L{i} skip connection stored. Shape: {x.shape}")

        # x is now at the bottleneck
        debug_logger.debug(f"Bottleneck reached. Shape: {x.shape}")
                
        # -- Decoding Path --
        for i in range(self.depth):
            # 1. Upsample
            x = self.decoder_ups[i](x)
            
            # 2. Retrieve skip features using LIFO (Last-In, First-Out)
            skip = skips[-(i+1)]
            
            # 3. Dynamic Resizing for spatial consistency
            if x.shape != skip.shape:
                debug_logger.debug(f"Interpolating decoder x from {x.shape[2:]} to {skip.shape[2:]}")
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)
                
            # 4. Feature Concatenation along channel dimension
            x = torch.cat([skip, x], dim=1)
            
            # 5. Feature Refinement via Double Convolution
            x = self.decoder_convs[i](x)
            debug_logger.debug(f"Decoder level {i} completed. Shape: {x.shape}")
            
        # 6. Final mapping to out_channels
        return self.outc(x)


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- unet_standard_builder
def unet_standard_builder(**kwargs) -> UNet:
    """
    Constructs a UNet instance by resolving keyword arguments and handling defaults.

    Parameters
    ----------
    **kwargs : Any
        Parameters passed to the builder, including 'in_channels', 'out_channels', 
        'base_channels', and 'depth'.

    Returns
    -------
    UNet
        An instantiated U-Net model.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Resolving U-Net parameters.")

    # Channel resolution logic
    in_channels = kwargs.pop('in_channels', None)
    if in_channels is None:
        debug_logger.warning("Parameter 'in_channels' missing. Falling back to default: 1")
        in_channels = 1
    
    out_channels = kwargs.pop('out_channels', None)
    if out_channels is None:
        debug_logger.warning("Parameter 'out_channels' missing. Falling back to default: 1")
        out_channels = 1
    
    # Architecture width and depth resolution
    base_channels = kwargs.pop('base_channels', None)
    if base_channels is None:
        debug_logger.warning("Parameter 'base_channels' missing. Falling back to default: 64")
        base_channels = 64

    depth = kwargs.pop('depth', None)
    if depth is None:
        debug_logger.warning("Parameter 'depth' missing. Falling back to default: 4")
        depth = 4
    
    debug_logger.debug(f"Final resolved config: in={in_channels}, out={out_channels}, depth={depth}")
    
    return UNet(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=base_channels,
        depth=depth,
        **kwargs
    )

_INTERNAL_BUILDERS = {
    'u_net_standard': unet_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "u_net_standard": VariantSpec(
        id="u_net",
        name="u_net_standard",
        label="Standard U-Net",
        description="Default symmetric U-Net configuration with standard skip connections.",
        hyperparams=[],
        components=[],
    ),
}

SPEC: Final[ElementSpec] = ElementSpec(
    id="u_net",
    label="Standard U-Net",
    kind=KIND_MODEL,
    description="Implementation of the standard U-Net architecture (Ronneberger et al. 2015).",
    variants=VARIANTS,
    default_variant="u_net_standard",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- UNetFactory
def UNetFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Dispatches model construction requests to specific internal builders.

    Parameters
    ----------
    variant_id : str
        The identifier for the requested model variant (e.g., 'standard').
    **kwargs : Any
        Dynamic keyword arguments passed to the builder.

    Returns
    -------
    Any
        The constructed model instance.

    Raises
    ------
    ValueError
        If the provided variant_id is not registered.
    """
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"U-Net Factory failed: Variant '{variant_id}' not found.")
        raise ValueError(f"Variant '{variant_id}' not found in UNet builders.")
    
    debug_logger.debug(f"Factory dispatching to builder for variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = UNetFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the ElementSpec against project core standards.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    debug_logger.debug("Validating U-Net ElementSpec.")
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(variant_id: str) -> None:
    """
    Validates a specific variant specification.

    Parameters
    ----------
    variant_id : str
        The ID of the variant to validate.

    Raises
    ------
    ValueError
        If the variant_id is not found in the registry.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    
    debug_logger.debug(f"Validating U-Net VariantSpec: {variant_id}")
    if variant_id not in VARIANTS.keys():
        semantic_logger.error(f"Validation failed: variant {variant_id} is missing from VARIANTS.")
        raise ValueError(f"Variant '{variant_id}' not found in U-Net specification keys.")
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level element specification."""
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a specific variant."""
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., Any]: 
    """Returns the global factory for this module."""
    return FACTORY