# -*- coding: utf-8 -*-
"""
Data Profiler Module.
====================

This module provides the DataProfiler class and associated builders for 
analyzing dataset statistics. It computes spatial metrics such as mean 
and standard deviation, as well as spectral physics metrics like 
spectral decay ratios via Fourier analysis.
"""

# ---------------------------------------------------------------------
# GLOBAL LIBRARIES
# ---------------------------------------------------------------------

from __future__ import annotations

import logging
from typing import Dict, Final, Optional, Callable, Any, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------
# CUSTOM LIBRARIES
# ---------------------------------------------------------------------

from ..registry import KIND_PROFILER
from ...utils._internal.core import ElementSpec, VariantSpec, HyperparamSpec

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

# == DataProfiler ==
class DataProfiler:
    """
    Scientific Ruler for Datasets.

    This class provides tools to analyze the statistical and spectral 
    properties of a dataset. It is designed to work with PyTorch DataLoaders 
    to estimate global statistics from a subset of samples.

    Attributes
    ----------
    max_samples : int
        Maximum number of samples to process from the dataloader for 
        profiling estimations.
    """
    
    # ===========

    # -- __init__
    def __init__(self, max_samples: int = 2000):
        """
        Initializes the DataProfiler with sampling constraints.

        Parameters
        ----------
        max_samples : int, optional
            The upper limit of samples to analyze for statistical stability. 
            Default is 2000.
        """
        # ------------------------------------------------

        debug_logger.debug(f"Initializing DataProfiler with max_samples={max_samples}")
        self.max_samples = max_samples
    
    # -- run
    def run(self, dataloader: DataLoader) -> Dict[str, Any]:
        """
        Executes the dataset profiling suite.

        Iterates through the provided dataloader to compute:
        1. Spatial Statistics: Channel-wise mean and standard deviation.
        2. Spectral Analysis: 2D FFT magnitude accumulation to determine 
           the spectral decay ratio (low-frequency vs high-frequency energy).

        Parameters
        ----------
        dataloader : DataLoader
            The PyTorch DataLoader containing the dataset to profile.

        Returns
        -------
        Dict[str, Any]
            A dictionary containing:
            - 'mean': List of channel-wise mean values.
            - 'std': List of channel-wise standard deviation values.
            - 'spectral_decay_ratio': The ratio of low-frequency energy to 
              high-frequency energy.
        """
        # ------------------------------------------------

        semantic_logger.info(f"Profiling Data (Max Samples: {self.max_samples})...")
        debug_logger.debug("Starting data profiling iteration.")
        
        results = {}
        pixel_sum = 0.0
        pixel_sq_sum = 0.0
        count = 0
        fft_accum = None
        
        # 1. Batch Iteration
        for i, batch in enumerate(dataloader):
            debug_logger.debug(f"Processing batch {i} (Current sample count: {count})")
            
            if isinstance(batch, dict):
                imgs = batch.get('image', batch.get('x'))
            else:
                imgs = batch[0]
                
            if imgs is None: 
                debug_logger.warning(f"Batch {i} contains no valid image data. Skipping.")
                continue
            
            # 2. Spatial Statistics Computation
            debug_logger.debug(f"Computing spatial stats for batch {i}.")
            imgs_flat = imgs.float().view(imgs.size(0), imgs.size(1), -1)
            pixel_sum += imgs_flat.mean(dim=2).sum(dim=0)
            pixel_sq_sum += (imgs_flat ** 2).mean(dim=2).sum(dim=0)
            count += imgs.size(0)
            
            # 3. Spectral Analysis Computation
            if count <= self.max_samples:
                debug_logger.debug(f"Performing spectral analysis on batch {i}.")
                gray = imgs.mean(dim=1) 
                fft = torch.fft.fft2(gray)
                fft_mag = torch.fft.fftshift(fft.abs())
                
                if fft_accum is None:
                    fft_accum = fft_mag.sum(dim=0)
                else:
                    fft_accum += fft_mag.sum(dim=0)
            
            # 4. Termination Check
            if count >= self.max_samples:
                debug_logger.debug(f"Sample limit ({self.max_samples}) reached.")
                break
                
        # 5. Finalize Statistics
        debug_logger.debug("Finalizing dataset statistics.")
        mean = torch.tensor(pixel_sum) / count
        std = torch.sqrt((torch.tensor(pixel_sq_sum) / count) - (mean ** 2))
        # mean = pixel_sum / count
        # std = torch.sqrt((pixel_sq_sum / count) - (mean ** 2))
        
        results["mean"] = mean.tolist()
        results["std"] = std.tolist()
        
        # 6. Finalize Spectral Decay
        if fft_accum is not None:
            debug_logger.debug("Finalizing spectral decay ratio computation.")
            avg_spectrum = fft_accum / count
            h, w = avg_spectrum.shape
            center_h, center_w = h//2, w//2
            r = min(h, w) // 4
            
            y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
            dist = (y - center_h)**2 + (x - center_w)**2
            low_mask = (dist < r**2).float().to(avg_spectrum.device)
            
            total_E = avg_spectrum.sum()
            low_E = (avg_spectrum * low_mask).sum()
            high_E = total_E - low_E
            
            results["spectral_decay_ratio"] = (low_E / (high_E + 1e-6)).item()
            
        semantic_logger.info("Data profiling completed.")
        debug_logger.debug(f"Profiling results generated: {results}")
        return results

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- data_profiler_standard_builder
def data_profiler_standard_builder(**kwargs) -> DataProfiler:
    """
    Constructs a standard DataProfiler by resolving configuration parameters.

    Parameters
    ----------
    **kwargs : Any
        Key-value pairs for configuration:
        - max_samples (int): The sample limit for profiling.

    Returns
    -------
    DataProfiler
        An instantiated standard data profiler.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Resolving Data Profiler parameters...")
    
    max_samples = kwargs.pop('max_samples', None)
    if max_samples is None:
        debug_logger.warning("No 'max_samples' provided. Defaulting to 2000.")
        max_samples = 2000

    semantic_logger.info(f"Initializing DataProfiler instance.")
    return DataProfiler(
        max_samples=max_samples,
        **kwargs
    )

_INTERNAL_BUILDERS = {
    'data_profiler_standard': data_profiler_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "data_profiler_standard": VariantSpec(
        id="data_profiler",
        name="data_profiler_standard",
        label="Standard Data Profiler",
        description="Computes Mean, Std, and Spectral Texture Energy.",
        hyperparams=[
        ],
        components=[]
    ),
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_PROFILER,
    id="data_profiler",
    label="Data Profiler",
    description="Analyzes Dataset Statistics.",
    variants=VARIANTS,
    default_variant="data_profiler_standard",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- DataProfilerFactory
def DataProfilerFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public factory for Data Profiler instantiation.

    Parameters
    ----------
    variant_id : str
        The specific profiler variant to construct.
    **kwargs : Any
        Arguments passed to the internal builder.

    Returns
    -------
    Any
        The constructed DataProfiler instance.

    Raises
    ------
    ValueError
        If the variant_id is not registered.
    """
    # ------------------------------------------------

    debug_logger.debug(f"Factory dispatching variant: {variant_id}")
    
    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Failed to build Data Profiler: Variant '{variant_id}' unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in DataProfiler builders.")
    
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = DataProfilerFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the ElementSpec for the Data Profiler against project core rules.
    """
    # ------------------------------------------------
    debug_logger.debug("Validating Data Profiler ElementSpec.")
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """
    Validates a specific variant specification.

    Parameters
    ----------
    variant_id : str
        The ID of the variant to validate.

    Raises
    ------
    ValueError
        If the variant ID is not found in VARIANTS.
    """
    # ------------------------------------------------
    debug_logger.debug(f"Validating VariantSpec for ID: {variant_id}")
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        semantic_logger.error(f"Validation failed: variant {variant_id} not registered.")
        raise ValueError(
            f"{variant_id} not found in VARIANTS.keys()"
        )
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level element specification."""
    # ------------------------------------------------
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a specific variant."""
    # ------------------------------------------------
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., Any]: 
    """Returns the profiler factory function."""
    # ------------------------------------------------
    return FACTORY