# -*- coding: utf-8 -*-
"""
Model Profiler Module.
Analyzes model complexity, receptive field, and efficiency.
"""

# Importing Global Libraries
from __future__ import annotations

import logging

from typing import Dict, Final, Optional, Callable, Any

# Import custom libraries
from ._scattering_encoder.standard_monolithic_2d_encoder import standard_monolithic_2d_encoder_builder
from ._scattering_encoder.standard_monolithic_2d_encoder import VARIANT_SPEC as standard_monolithic_2d_encoder_SPEC

from ._scattering_encoder.standard_vectorized_2d_encoder import standard_vectorized_2d_encoder_builder
from ._scattering_encoder.standard_vectorized_2d_encoder import VARIANT_SPEC as standard_vectorized_2d_encoder_SPEC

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

# ALL IMPLEMENTATIONS ARE PUT IN THE _scattering folder FOR A 
#   WELL-STRCTURED IMPLEMENTATION

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# ALL IMPLEMENTATIONS ARE PUT IN THE _scattering folder FOR A 
#   WELL-STRCTURED IMPLEMENTATION

_INTERNAL_BUILDERS = {
    'standard_monolithic_2d_encoder': standard_monolithic_2d_encoder_builder,
    'standard_vectorized_2d_encoder': standard_vectorized_2d_encoder_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    'standard_monolithic_2d_encoder': standard_monolithic_2d_encoder_SPEC,
    'standard_vectorized_2d_encoder': standard_vectorized_2d_encoder_SPEC,
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_MODEL,
    id="scattering_encoder", # Matches the logic we want
    label="Supervised Pattern",
    description="Generic supervised training.",
    variants=VARIANTS,
    default_variant="standard_vectorized_2d_encoder",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- ScatteringEncoderFactory
def ScatteringEncoderFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public Dispatcher.
    """
    if variant_id not in _INTERNAL_BUILDERS:
        raise ValueError(f"Variant '{variant_id}' not found in SegmentationMetrics.")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = ScatteringEncoderFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)

# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(
            f"{variant_id} not found in VARIANTS.keys()"
        )
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: return SPEC

# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: return VARIANTS.get(variant_id)

# -- get_factory
def get_factory() -> Callable[..., Any]: return FACTORY
