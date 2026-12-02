# -*- coding: utf-8 -*-
"""
DTCWT U-Net Decoder.
Supports M4 (Real), M5 (Mag), M6 (Phase).
"""

# Importing Global Libraries
from __future__ import annotations

import logging

import torch
import torch.nn as nn

from typing import Final, Callable, Dict, Optional

# Import custom libraries
from ..components.modulus_upsample_block import ModulusUpsampleBlock
from ..components.phase_aware_upsample_block import PhaseAwareUpsampleBlock

from ..components.modulus_upsample_block import SPEC as ModulusUpsampleBlockSPEC
from ..components.phase_aware_upsample_block import SPEC as PhaseAwareUpsampleBlockSPEC

from ....constants import INTERPOLATION_BILINIAR
from ....constants import SKIP_STANDARD, SKIP_MODULUS, SKIP_COMPLEX_RAW, SKIP_COMPLEX_MAG_PHASE
from ....utils._internal.core import VariantSpec, HyperparamSpec, ComponentSpec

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

# == ScatteringUNetDecoder ==
class ScatteringUNetDecoder(nn.Module):
    """
    Monolithic (Loop-Based) Scattering Transform.
    
    Processing:
        Iterates over scales (j1, j2) sequentially.
        Pros: Lower peak memory usage (never materializes full 6D tensors).
        Cons: Slower wall-clock time due to lack of kernel fusion/parallelism.
    """
    
    def __init__(
        self,
        J: int,
        L: int,
        in_channels: int,
        base_channels: int,
        skip_type: str = SKIP_MODULUS, # "modulus", "raw", "polar"
        out_channels: int = 6,
        gate_hidden_channels: int = 32,
        eps: float = 1e-6,
        upsample_kernel_size: int = 3,
        upsample_padding: int = 1,
        upsample_bias: bool = False,
        upsample_inplace: bool = True,
        interpolation: str = INTERPOLATION_BILINIAR, # "bilinear" or "nearest"
        align_corners: bool = False,
        fuse_kernel_size: int = 1,
        fuse_padding: int = 0,
        fuse_bias: bool = False,
        activation: Optional[str] = None,
        **unused
    ):
        super().__init__()
        self.J = J
        self.L = L

        self.in_channels = in_channels
        self.base_channels = base_channels

        self.skip_type = skip_type

        self.gate_hidden_channels = gate_hidden_channels
        self.eps = eps
        
        self.upsample_kernel_size = upsample_kernel_size
        self.upsample_padding = upsample_padding
        self.upsample_bias = upsample_bias
        self.upsample_inplace = upsample_inplace

        self.interpolation = interpolation
        self.align_corners = align_corners

        self.fuse_kernel_size = fuse_kernel_size
        self.fuse_padding = fuse_padding
        self.fuse_bias = fuse_bias

        # Calculate Skip Width: 
        # Scattering Encoder flattens (B, C, L, H, W) -> (B, C*L, H, W)
        self.blocks = nn.ModuleList()
        
        # Setting upsample block
        if self.skip_type == SKIP_STANDARD:
            semantic_logger.error(
                f"{SKIP_STANDARD} is dedicated to standard u-net. use either {SKIP_MODULUS} instead"
            )
            debug_logger.error(
                f"{SKIP_STANDARD} is dedicated to standard u-net. use either {SKIP_MODULUS} instead"
            )
            raise ValueError(
                f"{SKIP_STANDARD} is dedicated to standard u-net. use either {SKIP_MODULUS} instead"
            )
        
        # Build Levels from Coarse (Deep) to Fine (Shallow)
        for j in range(self.J):
            # Scale Index: i=0 is Deepest (Level J-1), i=J-1 is Finest (Level 0)
            
            # Constant width strategy (matching typical Scattering networks)
            # or could expand/contract. We assume Base Channels width.
            if self.skip_type == SKIP_COMPLEX_RAW or self.skip_type == SKIP_COMPLEX_MAG_PHASE:
                # M6: Use Phase-Aware Block
                # Argument name: 'wav_channels'
                self.blocks.append(
                    PhaseAwareUpsampleBlock(
                        in_channels=self.in_channels,
                        base_channels=self.base_channels,
                        L=self.L,
                        skip_type=self.skip_type,
                        gate_hidden_channels=self.gate_hidden_channels,
                        kernel_size=upsample_kernel_size,
                        padding=upsample_padding,
                        bias=upsample_bias,
                        inplace=upsample_inplace,
                        eps=self.eps,
                        interpolation=self.interpolation,
                        align_corners=self.align_corners,
                        activation=activation,
                    )
                )
            elif self.skip_type == SKIP_MODULUS:
                # M4/M5: Use Standard Block
                # Argument name: 'skip_channels'
                
                # Handle M9 (none): Skips are effectively 0 or handled by block logic
                # If 'none', we might pass 0, but the block might expect a tensor.
                # Usually we pass 'skip_width' and feed zeros if 'none'.
                self.blocks.append(
                    ModulusUpsampleBlock(
                        in_channels=self.in_channels,
                        base_channels=self.base_channels,
                        L=self.L,
                        kernel_size=upsample_kernel_size,
                        padding=self.upsample_padding,
                        bias=self.upsample_bias,
                        inplace=self.upsample_inplace,
                        interpolation=self.interpolation,
                        align_corners=self.align_corners,
                    )
                )
            else:
                raise ValueError(
                    f"Unsupported skip_type: {self.skip_type}"
                )
        
        self.final = nn.Conv2d(
            base_channels,
            out_channels,
            kernel_size=fuse_kernel_size,
            padding=fuse_padding,
            bias=fuse_bias
        )

    # -- forward
    def forward(
        self,
        bottleneck_feat: torch.Tensor,
        skips_list: Dict[int, torch.Tensor],
    ):
        """
        Iterates from Coarse to Fine.
        U_coarse: Bottleneck feature.
        A_lp: Dict {level: Tensor} - Low Pass from Encoder.
        D_hp: Dict {level: Tensor} - High Pass from Encoder.
        skips: List [Skip_Coarse, ..., Skip_Fine] OR [Skip_Fine, ..., Skip_Coarse]?
               Wrapper passed `skips_list` reversed: [Fine...Coarse][::-1] -> [Coarse...Fine].
        """
        x = bottleneck_feat
        
        # We iterate through blocks. 
        # Block[0] is the Coarsest (Deepest).
        for level in reversed(range(self.J)):
            skip_feat = skips_list[level]
            block_idx = self.J - 1 - level  # 0 for J-1, ..., J-1 for 0
            x = self.blocks[block_idx](x, skip_feat)
            
        return self.final(x)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- scattering_u_net_decoder_builder
def scattering_u_net_decoder_builder(**kwargs) -> Callable[..., torch.Tensor]:
    """
    Standard builder for VectorizedScattering.
    Maps config dictionaries to class arguments.
    """
    # 1. Extract Core Hyperparameters
    # We use .get() with defaults or explicit checks to ensure safety
    # 1. Extract 'params' which contains the model parameters (injected by builders.py)
    params = kwargs.get('params')
    if params is None:
        raise ValueError("AdamOptimizer requires 'params' (model parameters) to be passed during build.")

    J = kwargs.pop('J', None)
    if J is None:
        debug_logger.error("No passed J parameter value.")
        semantic_logger.error("No passed J parameter value.")
        raise ValueError("No passed J parameter value.")
    
    L = kwargs.pop('L', None)
    if L is None:
        debug_logger.error("No passed L parameter value.")
        semantic_logger.error("No passed L parameter value.")
        raise ValueError("No passed L parameter value.")
    
    in_channels = kwargs.pop('in_channels', None)
    if in_channels is None:
        debug_logger.error("No passed in_channels parameter value.")
        semantic_logger.error("No passed in_channels parameter value.")
        raise ValueError("No passed in_channels parameter value.")
    
    base_channels = kwargs.pop('base_channels', None)
    if base_channels is None:
        debug_logger.error("No passed base_channels parameter value.")
        semantic_logger.error("No passed base_channels parameter value.")
        raise ValueError("No passed base_channels parameter value.")
    
    skip_type = kwargs.pop('skip_type', None)
    if skip_type == SKIP_STANDARD:
        debug_logger.error(f"{SKIP_STANDARD} is dedicated to standard u-net. use either {SKIP_MODULUS} instead")
        semantic_logger.error(f"{SKIP_STANDARD} is dedicated to standard u-net. use either {SKIP_MODULUS} instead")
        raise ValueError(f"{SKIP_STANDARD} is dedicated to standard u-net. use either {SKIP_MODULUS} instead")
    if skip_type is SKIP_MODULUS:
        debug_logger.warning(f"{SKIP_STANDARD} passed. using ModulusUpsampleBlock.")
        semantic_logger.warning(f"{SKIP_STANDARD} passed. using ModulusUpsampleBlock.")
    if skip_type is SKIP_COMPLEX_RAW:
        debug_logger.warning(f"{SKIP_COMPLEX_RAW} passed. using PhaseAwareUpsampleBlock with ALL WAVELET COEFFICIENTS.")
        semantic_logger.warning(f"{SKIP_COMPLEX_RAW} passed. using PhaseAwareUpsampleBlock with ALL WAVELET COEFFICIENTS.")
    if skip_type is SKIP_COMPLEX_MAG_PHASE:
        debug_logger.warning(f"{SKIP_COMPLEX_MAG_PHASE} passed. using PhaseAwareUpsampleBlock with MAGNITUDE AND PHASE.")
        semantic_logger.warning(f"{SKIP_COMPLEX_MAG_PHASE} passed. using PhaseAwareUpsampleBlock with MAGNITUDE AND PHASE.")
    if skip_type is None:
        debug_logger.warning(f"No passed skip_type parameter value. Switching to default '{SKIP_COMPLEX_MAG_PHASE}'.")
        semantic_logger.warning(f"No passed skip_type parameter value. Switching to default '{SKIP_COMPLEX_MAG_PHASE}'.")
        skip_type = SKIP_COMPLEX_MAG_PHASE

    out_channels = kwargs.pop('out_channels', None)
    if out_channels is None:
        debug_logger.warning(f"No passed out_channels parameter value. Switching to default '6'.")
        semantic_logger.warning(f"No passed out_channels parameter value. Switching to default '6'.")
        out_channels = 6

    gate_hidden_channels = kwargs.pop('gate_hidden_channels', None)
    if gate_hidden_channels is None:
        debug_logger.warning(f"No passed gate_hidden_channels parameter value. Switching to default '32'.")
        semantic_logger.warning(f"No passed gate_hidden_channels parameter value. Switching to default '32'.")
        gate_hidden_channels = 32

    eps = kwargs.pop('eps', None)
    if eps is None:
        debug_logger.warning(f"No passed eps parameter value. Switching to default '1e-6'.")
        semantic_logger.warning(f"No passed eps parameter value. Switching to default '1e-6'.")
        eps = 1e-6

    upsample_kernel_size = kwargs.pop('upsample_kernel_size', None)
    if upsample_kernel_size is None:
        debug_logger.warning(f"No passed upsample_kernel_size parameter value. Switching to default '3'.")
        semantic_logger.warning(f"No passed upsample_kernel_size parameter value. Switching to default '3.")
        upsample_kernel_size = 3

    upsample_padding = kwargs.pop('upsample_padding', None)
    if upsample_padding is None:
        debug_logger.warning(f"No passed upsample_padding parameter value. Switching to default '1'.")
        semantic_logger.warning(f"No passed upsample_padding parameter value. Switching to default '1'.")
        upsample_padding = 1

    upsample_bias = kwargs.pop('upsample_bias', None)
    if upsample_bias is None:
        debug_logger.warning(f"No passed upsample_bias parameter value. Switching to default 'False'.")
        semantic_logger.warning(f"No passed upsample_bias parameter value. Switching to default 'False'.")
        upsample_bias = False

    upsample_inplace = kwargs.pop('upsample_inplace', None)
    if upsample_inplace is None:
        debug_logger.warning(f"No passed upsample_inplace parameter value. Switching to default 'True'.")
        semantic_logger.warning(f"No passed upsample_inplace parameter value. Switching to default 'True'.")
        upsample_inplace = True

    interpolation = kwargs.pop('interpolation', None)
    if interpolation is None:
        debug_logger.warning(f"No passed interpolation parameter value. Switching to default 'INTERPOLATION_BILINIAR'.")
        semantic_logger.warning(f"No passed interpolation parameter value. Switching to default 'INTERPOLATION_BILINIAR'.")
        interpolation = INTERPOLATION_BILINIAR

    align_corners = kwargs.pop('align_corners', None)
    if align_corners is None:
        debug_logger.warning(f"No passed align_corners parameter value. Switching to default 'False'.")
        semantic_logger.warning(f"No passed align_corners parameter value. Switching to default 'False'.")
        align_corners = False
    
    fuse_kernel_size = kwargs.pop('fuse_kernel_size', None)
    if fuse_kernel_size is None:
        debug_logger.warning(f"No passed fuse_kernel_size parameter value. Switching to default '1'.")
        semantic_logger.warning(f"No passed fuse_kernel_size parameter value. Switching to default '1.")
        fuse_kernel_size = 1

    fuse_padding = kwargs.pop('fuse_padding', None)
    if fuse_padding is None:
        debug_logger.warning(f"No passed fuse_padding parameter value. Switching to default '0'.")
        semantic_logger.warning(f"No passed fuse_padding parameter value. Switching to default '0'.")
        fuse_padding = 0

    fuse_bias = kwargs.pop('fuse_bias', None)
    if fuse_bias is None:
        debug_logger.warning(f"No passed fuse_bias parameter value. Switching to default 'False'.")
        semantic_logger.warning(f"No passed fuse_bias parameter value. Switching to default 'False'.")
        fuse_bias = False

    return ScatteringUNetDecoder(
        J=J,
        L=L,
        in_channels=in_channels,
        base_channels=base_channels,
        skip_type=skip_type,
        out_channels=out_channels,
        gate_hidden_channels=gate_hidden_channels,
        eps=eps,
        upsample_kernel_size=upsample_kernel_size,
        upsample_padding=upsample_padding,
        upsample_bias=upsample_bias,
        upsample_inplace=upsample_inplace,
        interpolation=interpolation,
        align_corners=align_corners,
        fuse_kernel_size=fuse_kernel_size,
        fuse_padding=fuse_padding,
        fuse_bias=fuse_bias,
        **kwargs
    )

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANT_SPEC: Final[VariantSpec] = VariantSpec(
    id="u_net_decoder",
    name="scattering_u_net_decoder",
    label="Standard Decoder",
    description="Standard configuration for M4/M5/M6 decoders.",
    hyperparams=[],
    components=[],
)

SPEC: Final[ComponentSpec] = ComponentSpec(
    id="scattering_u_net_decoder",
    label="Morlet Grid Bank",
    kind="generator",
    description="Generates a stack of Morlet wavelets (K, M, N) in Fourier domain.",
    tags=["wavelets", "fourier", "filterbank"],
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

FACTORY: Final[Callable[..., nn.Module]] = ScatteringUNetDecoder

# -------------------------------------------------------------------------------------------------------------------

def validate_spec() -> None:
    from ....utils._internal.core import validate_component_spec
    validate_component_spec(SPEC)

def get_spec() -> ComponentSpec:
    return SPEC

def get_factory() -> type:
    return FACTORY
