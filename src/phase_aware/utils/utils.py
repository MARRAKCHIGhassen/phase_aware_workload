# -*- coding: utf-8 -*-
"""frame_theo.utils.utils
=========================

Logging and general utility functions for the Frame‑Theoretic Adaptive Scattering package.

This module provides:

- configure_logging: central entry point to configure project-wide logging
  behavior (debug vs normal/notebook modes, console vs file handlers), using
  the log mode constants defined in `_constants.log_constants`.
- get_corresponding_str_based_on_int: generic helper to invert a mapping from
  string identifiers to integer codes, used by higher-level helpers for
  datasets, logging modes, etc.

End users are expected to call `configure_logging` once at the start of their
script or notebook, and to rely on higher-level helpers (e.g. dataset or log
mode utilities) rather than importing internal constants modules directly.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging
import math
import random
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from typing import Tuple, Dict, Any, Optional
from scipy.ndimage import map_coordinates, gaussian_filter

# Import custom libraries

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# LOGGERS
# ---------------------------------------------------------------------

debug_logger = logging.getLogger(f"{__name__.split('.')[0]}.debug")
semantic_logger = logging.getLogger(f"{__name__.split('.')[0]}.semantic")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# GLOBALS
# ---------------------------------------------------------------------

# -- set_seeds
def set_seeds(seed: int) -> None:
    """
    Set random seeds for reproducibility.
    """
        
    # ------------------------------------------------

    # 
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# -- deep_merge
def deep_merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merges the 'update' dictionary into the 'base' dictionary.
    
    Behavior:
    - Dicts are traversed recursively.
    - Lists and scalars in 'update' overwrite those in 'base' entirely.
    - Returns the modified 'base' dictionary.
    """
        
    # ------------------------------------------------

    # 
    for key, value in update.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base

# -- ensure_path_suffix
def ensure_path_suffix(
    base_path_str: str, 
    last_suffix: str, 
    before_last_suffix: Optional[str] = None, 
    before_twice_last_suffix: Optional[str] = None
) -> str:
    """
    Ensures a path ends with the specified suffix hierarchy without duplication.
    """
    # 1. Build the list of suffixes in order, filtering out None
    suffix_sequence = []
    if before_twice_last_suffix:
        suffix_sequence.append(before_twice_last_suffix)
    if before_last_suffix:
        suffix_sequence.append(before_last_suffix)
    suffix_sequence.append(last_suffix)

    base_path = Path(base_path_str)
    base_parts = base_path.parts  # Tuple of path segments

    # 2. Find the maximum overlap
    # We check if the end of base_parts matches the start of suffix_sequence
    # Example: base=('a', 'b'), suffix=('b', 'c') -> overlap is ('b',)
    overlap_index = 0
    max_possible_overlap = min(len(base_parts), len(suffix_sequence))

    for i in range(max_possible_overlap, 0, -1):
        # Check if the last 'i' parts of base_path match the first 'i' parts of suffix_sequence
        if base_parts[-i:] == tuple(suffix_sequence[:i]):
            overlap_index = i
            break

    # 3. Construct the new path
    # Take the original path and append only the parts of the sequence 
    # that follow the overlap point.
    needed_suffixes = suffix_sequence[overlap_index:]
    
    # Use joinpath to handle OS-specific separators correctly
    final_path = base_path.joinpath(*needed_suffixes)

    return str(final_path)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SCATTERING SPECIFIC
# ---------------------------------------------------------------------

# -- fft2_safe
@torch.compiler.disable
def fft2_safe(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.fft2(x)

# -- ifft2_safe
@torch.compiler.disable
def ifft2_safe(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.ifft2(x)

# -- get_monolithic_padding_size
def get_monolithic_padding_size(wavelet_obj, J):
    """
    Asks the wavelet for its spatial support and returns 
    the nearest power-of-2 padding size.
    """
        
    # ------------------------------------------------

    # 
    # Max support is at the largest scale J
    support = wavelet_obj.get_spatial_support(J-1)
    # Rule of thumb: pad by at least half the support size
    pad = int(support // 2) + 1
    return pad

# -- get_stateless_padding_size_for_morlet
def get_stateless_padding_size_for_morlet(
    J: int, 
    sigma0: float = 0.8
) -> int:
    """
    Stateless calculation of the required padding size.
    Based on the maximum spatial spread of the wavelet at scale J.
    """
        
    # ------------------------------------------------

    # 
    # 1. Calculate max sigma at the largest scale (J-1)
    # sigma = sigma0 * 2^j
    sigma_max = sigma0 * (2 ** (J - 1))

    # 2. Captures ~99.9% of the spatial envelope
    multiplier = 4.5

    # 3. Final Padding Size
    # Rule of thumb: pad by the radius of the largest wavelet
    pad = int(math.ceil(sigma_max * multiplier))
    
    # Return as a safe integer
    return pad

# -- stressful_elastic_transform
def stressful_elastic_transform(
    image: torch.Tensor, 
    mask: torch.Tensor, 
    alpha: float = 2000.0, 
    sigma: float = 50.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Implements U-Net style elastic deformation.
    
    Args:
        image: (1, H, W) Tensor
        mask: (H, W) or (1, H, W) Tensor
        alpha: Scaling factor for deformation intensity (Higher = more distortion)
        sigma: Smoothing factor (Higher = smoother, more 'water-like' distortions)
    """
        
    # ------------------------------------------------

    # 
    # 1. Convert to Numpy (Computation is easier in CPU/Numpy for this specific alg)
    img_np = image.squeeze(0).numpy()
    mask_np = mask.squeeze(0).numpy() if mask.ndim == 3 else mask.numpy()
    
    shape = img_np.shape
    
    # 2. Generate Random Displacement Fields
    # We generate random jitter and smooth it to create 'elastic' potential
    dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha

    # 3. Create Grid
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = np.reshape(y+dy, (-1, 1)), np.reshape(x+dx, (-1, 1))

    # 4. Apply Synchronized Deformation
    # Image: Bilinear interpolation (order=1)
    distorted_img = map_coordinates(img_np, indices, order=1, mode='reflect').reshape(shape)
    
    # Mask: Nearest Neighbor interpolation (order=0) to preserve integer classes
    distorted_mask = map_coordinates(mask_np, indices, order=0, mode='reflect').reshape(shape)

    # 5. Convert back to Tensor
    return (
        torch.from_numpy(distorted_img).unsqueeze(0), 
        torch.from_numpy(distorted_mask) # Add unsqueeze if your pipeline expects (1,H,W) mask
    )

# == LargeBatchWrapper ==
class LargeBatchWrapper:
    """
    Streams mini-batches to GPU and aggregates high-dimensional scattering tensors.
    """
    
    # ===========

    # -- __init__
    def __init__(self, scattering_model: nn.Module, device_batch_size: int, offload_to_cpu: bool = True):
        self.model = scattering_model
        self.device_batch_size = device_batch_size
        self.offload_to_cpu = offload_to_cpu
        self.device = next(scattering_model.parameters()).device

    # -- transform
    @torch.no_grad()
    def transform(self, x_cpu: torch.Tensor) -> Dict[str, torch.Tensor]:
        n_samples = x_cpu.shape[0]
        results_buffer = []

        # 1. Mini-batch streaming
        for i in range(0, n_samples, self.device_batch_size):
            batch = x_cpu[i : i + self.device_batch_size].to(self.device)
            batch_out = self.model(batch)
            
            # Immediately move dict values back to CPU to save VRAM
            if self.offload_to_cpu:
                cpu_out = {
                    k: v.to("cpu") 
                    if isinstance(v, torch.Tensor) else v 
                    for k, v in batch_out.items()
                }
            else:
                # Keep on GPU
                cpu_out = batch_out
            results_buffer.append(cpu_out)

        # 2. Aggregation for S0, S1, and S2
        final_dict = {}
        for k in results_buffer[0].keys():
            if isinstance(results_buffer[0][k], torch.Tensor):
                # Concatenate along batch dimension
                final_dict[k] = torch.cat([d[k] for d in results_buffer], dim=0)
            else:
                final_dict[k] = results_buffer[0][k]
                
        return final_dict
    