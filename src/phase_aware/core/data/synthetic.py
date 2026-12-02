# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Synthetic Dataset
==================================================================

This module provides a synthetic data generation utility that produces random 
Gaussian noise tensors. It is primarily used for unit testing, benchmarking 
throughput, and validating the structural integrity of encoder-decoder pipelines 
without requiring external data dependencies.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import torch
from torch.utils.data import Dataset
from typing import Final, Optional, Callable, Any, Tuple, Dict

# Import custom libraries
from ...constants import KIND_DATA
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

# == SyntheticDataset ==
class SyntheticDataset(Dataset):
    """
    A Dataset provider for generating on-the-fly synthetic Gaussian noise.

    This class simulates a supervised learning setup by returning pairs of random 
    tensors representing input signals and target masks/maps.

    Parameters
    ----------
    size : int
        The total number of virtual samples in the dataset.
    channels : int
        The number of input channels (e.g., 1 for grayscale, 3 for RGB).
    height : int
        The height of the generated spatial tensors.
    width : int
        The width of the generated spatial tensors.
    out_channels : int
        The number of output channels for the target tensor.
    """
    
    # ===========

    # -- __init__
    def __init__(self, size, channels, height, width, out_channels):
        """
        Initializes the synthetic noise generator with fixed dimensions.
        """
        # ------------------------------------------------

        self.size = size
        self.channels = channels
        self.height = height
        self.width = width
        self.out_channels = out_channels

        debug_logger.debug(
            f"SyntheticDataset initialized: size={size}, dim=({channels}, {height}, {width}), "
            f"out_channels={out_channels}"
        )

    # -- __len__
    def __len__(self) -> int:
        """
        Returns the virtual size of the dataset.

        Returns
        -------
        int
            Number of samples.
        """
        # ------------------------------------------------
        return self.size

    # -- __getitem__
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generates a pair of random Gaussian noise tensors.

        Parameters
        ----------
        idx : int
            The index of the sample (ignored as noise is generated stochastically).

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            A tuple (input, target) where both are sampled from N(0, 1).
        """
        # ------------------------------------------------
        debug_logger.debug(f"Generating synthetic sample for index: {idx}")
        
        # Generate random input and target
        x = torch.randn(self.channels, self.height, self.width)
        y = torch.randn(self.out_channels, self.height, self.width) 
        
        return x, y


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- synthetic_builder
def synthetic_builder(**kwargs) -> SyntheticDataset:
    """
    Builder function that maps configuration dictionary keys to SyntheticDataset arguments.

    Parameters
    ----------
    **kwargs : Any
        Keyword arguments including 'size' and 'in_features' (mapped to channels).

    Returns
    -------
    SyntheticDataset
        An instance of the synthetic noise dataset.
    """
    # ------------------------------------------------
    
    semantic_logger.info("Builder: Configuring Synthetic Noise Dataset.")

    # Extract size
    size = kwargs.pop('size', None)
    if size is None:
        debug_logger.warning("No 'size' provided for synthetic data. Defaulting to 100.")
        semantic_logger.warning("Defaulting synthetic dataset size to 100.")
        size = 100
    
    # Extract in_features for channels
    in_features = kwargs.pop('in_features', None)
    if in_features is None:
        debug_logger.warning("No 'in_features' provided. Defaulting to 10 channels.")
        semantic_logger.warning("Defaulting synthetic input features to 10.")
        in_features = 10

    debug_logger.debug(f"Resolved builder parameters: size={size}, channels={in_features}")

    return SyntheticDataset(
        size=size,
        channels=in_features,
        **kwargs
    )

_INTERNAL_BUILDERS = {
    'synthetic_standard': synthetic_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Dict[str, VariantSpec]] = {
    "synthetic_standard": VariantSpec(
        id="synthetic",
        name="synthetic_standard",
        label="Standard Synthetic Noise",
        description=(
            "Standard variant producing white Gaussian noise tensors. "
            "Useful for verifying pipeline connectivity and dimension alignment."
        ),
        hyperparams=[]
    )
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_DATA,
    id="synthetic",
    label="Synthetic Dataset",
    description=(
        "A generator-based dataset providing random noise signals. "
        "Allows for project debugging without the need for physical data storage."
    ),
    default_variant="synthetic_standard",
    variants=VARIANTS
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- SyntheticFactory
def SyntheticFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public factory dispatcher for synthetic data generation.

    Parameters
    ----------
    variant_id : str
        The specific identifier for the variant to instantiate.
    **kwargs : Any
        Dynamic arguments passed to the underlying builder.

    Returns
    -------
    Any
        The instantiated SyntheticDataset.

    Raises
    ------
    ValueError
        If the variant_id does not exist in the internal registry.
    """
    # ------------------------------------------------
    
    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Variant '{variant_id}' is not a valid Synthetic builder.")
        raise ValueError(f"Variant '{variant_id}' not found in SyntheticDataset registry.")
    
    debug_logger.debug(f"Dispatching Synthetic builder for variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = SyntheticFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """Validates the Synthetic ElementSpec against core package standards."""
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)

# -- validate_variant_spec
def validate_variant_spec(variant_id: str) -> None:
    """
    Validates the structural integrity of a specific synthetic variant.

    Parameters
    ----------
    variant_id : str
        The variant key to check.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(f"{variant_id} not found in Synthetic variants.")
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level synthetic specification."""
    return SPEC

# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the variant-specific specification for synthetic data."""
    return VARIANTS.get(variant_id)

# -- get_factory
def get_factory() -> Callable[..., Any]: 
    """Returns the public factory for the synthetic element."""
    return FACTORY
