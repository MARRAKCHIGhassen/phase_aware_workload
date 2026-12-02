# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: BSD Dataset
============================================================

This module provides the implementation for the Berkeley Segmentation Dataset (BSD) 
specifically tailored for denoising benchmarks. It handles automated noise 
injection, geometric augmentations, and split management for BSD68 and BSD500.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import os
import glob
from PIL import Image
from typing import Final, Tuple, Optional, Dict, Callable, Any

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode # Required for Tensor operations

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

# == BSDDataset ==
class BSDDataset(Dataset):
    """
    BSD68/500 Denoising Benchmark Dataset implementation.

    This class handles the loading of BSD images and applies on-the-fly 
    Gaussian noise injection and geometric transformations. It supports 
    fixed rotations for stability analysis and subset indexing for 
    hyperparameter optimization.

    Parameters
    ----------
    root : str
        Root directory containing the BSD subfolders.
    sigma : float, default=25.0
        Standard deviation of the Gaussian noise to be added.
    crop_size : int, default=128
        Size of the square crop for training patches.
    train : bool, default=True
        If True, loads BSD400 training set. Otherwise, loads BSD68 validation set.
    grayscale : bool, default=True
        Whether to convert images to single-channel grayscale.
    subset_fraction : float, default=1.0
        Fraction of the dataset to load (useful for quick experiments).
    fixed_rotation : float, default=0.0
        Specific rotation angle applied during evaluation for stability tests.
    **kwargs : Any
        Additional parameters passed to the parent Dataset class.
    """
    
    # ===========

    # -- __init__
    def __init__(
        self, 
        root: str, 
        sigma: float = 25.0,
        crop_size: int = 128,
        split: str = "train", 
        color: str = 'rgb',
        subset_fraction: float = 1.0, # Handled for grid search
        fixed_rotation: float = 0.0,  # NEW: Support for Stability Experiment
        **kwargs
    ):
        """
        Initializes the BSD Dataset with the specified configuration.
        """
        # ------------------------------------------------

        super().__init__()

        self.root = root
        self.sigma = sigma
        self.split = split
        self.crop_size = crop_size
        self.grayscale = (color == 'grayscale')
        self.subset_fraction = subset_fraction
        self.fixed_rotation = fixed_rotation

        semantic_logger.info(
            f"Initializing BSDDataset \n"
            f"(Mode: {'Train' if split == 'train' else 'Test'}, \n"
            f"Color: {'Grayscale' if self.grayscale else 'RGB'}) \n"
            f"Crop size: {self.crop_size}, Subset: {subset_fraction}) \n"
            f"Fixed Rotation: {self.fixed_rotation}"
        )

        # 1. Path Resolution
        if not root:
            # Fallback for debugging, assuming 'data' exists in CWD
            if os.path.exists("data"):
                root = "data"
                debug_logger.debug("Root not provided, falling back to local 'data' directory.")
            else:
                raise ValueError("Dataset 'root' path is empty. Please specify 'root' in params or check paths config.")

        # 2. Select Sub-Dataset
        if self.split == 'train':
            # Train: Loads clean images from BSD400
            target_dir = os.path.join(root, "BSD", "BSD400")
        else:
            # Test/Val: Loads clean images from BSD68/original
            # We ignore 'noise25', 'noise50' folders and generate noise synthetically
            # to ensure consistency with the requested 'sigma' param.
            target_dir = os.path.join(root, "BSD", "BSD68", "original")

        if not os.path.exists(target_dir):
            raise ValueError(f"Target directory not found: {target_dir}")

        # Load Files (png or jpg)
        self.files = sorted(glob.glob(os.path.join(target_dir, "*.png")) + 
                            glob.glob(os.path.join(target_dir, "*.jpg")))

        if not self.files:
            raise ValueError(f"No images found in {target_dir}")
            
        # Subset Fraction
        if subset_fraction < 1.0:
            count = int(len(self.files) * subset_fraction)
            self.files = self.files[:max(1, count)]
            debug_logger.debug(f"Subset fraction applied. Reduced file count to {len(self.files)}")
            
        semantic_logger.info(f"BSDDataset ready with {len(self.files)} samples.")
    
    # -- __len__
    def __len__(self):
        """
        Returns the total number of samples in the dataset.

        Returns
        -------
        int
            Dataset length.
        """
        # ------------------------------------------------
        return len(self.files)

    # -- __getitem__
    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieves a sample from the dataset.

        Applies color conversion, geometric transforms, and noise injection.

        Parameters
        ----------
        idx : int
            Index of the sample to retrieve.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            A tuple containing (noisy_image, clean_image).
        """
        # ------------------------------------------------

        path = self.files[idx]
        img = Image.open(path)
        debug_logger.debug(f"Loading image index {idx}: {path}")
        
        # Force Grayscale if requested (Standard for BSD68)
        if self.grayscale:
            img = img.convert('L')
        else:
            img = img.convert('RGB')

        # Spatial Normalization
        img = TF.to_tensor(img) 

        # A. Geometric Transforms
        if self.split == 'train':
            # Training: Random Patch Extraction and Flips

            # Shape is (C, H, W)
            H, W = img.shape[-2], img.shape[-1]
            
            # Ensure image is large enough for crop
            if H < self.crop_size or W < self.crop_size:
                raise ValueError(f"Image {path} too small ({H}x{W}) for crop {self.crop_size}")

            i = torch.randint(0, H - self.crop_size + 1, (1,)).item()
            j = torch.randint(0, W - self.crop_size + 1, (1,)).item()
            
            img = TF.crop(img, int(i), int(j), self.crop_size, self.crop_size)
            
            # Stochastic Flips
            if torch.rand(1).item() < 0.5:
                img = TF.hflip(img)
            if torch.rand(1).item() < 0.5:
                img = TF.vflip(img)

            # Random 90-degree Rotations
            rot = torch.randint(0, 4, (1,)).item()
            if rot > 0:
                img = TF.rotate(img, rot * 90, interpolation=InterpolationMode.NEAREST)
        else:
            # # Safe Center Crop (Multiple of 16 for Scattering J=4)
            # H, W = img.shape[-2], img.shape[-1]
            # new_w = (W // 16) * 16
            # new_h = (H // 16) * 16
            
            # # Use List[int] for output_size to satisfy type checker
            # img = TF.center_crop(img, [new_h, new_w])

            # We must center crop to EXACTLY crop_size (128).
            # 1. Matches Scattering Filters (128x128).
            # 2. Fits U-Net because 128 is divisible by 16.
            img = TF.center_crop(img, [self.crop_size, self.crop_size])
            
            # Apply fixed rotation for Stability Experiment
            if self.fixed_rotation != 0:
                img = TF.rotate(img, self.fixed_rotation, interpolation=InterpolationMode.BILINEAR)

        # C. Add Noise
        sigma_norm = self.sigma / 255.0
        noise = torch.randn_like(img) * sigma_norm
        noisy_t = torch.clamp(img + noise, 0.0, 1.0)

        # Return: Input (Noisy), Target (Clean)
        return noisy_t, img

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# DATA MANAGER (NEW)
# ---------------------------------------------------------------------
class BSDDataManager:
    """
    Manager that spawns Phase-Specific Datasets (Train/Val/Test).
    """
    def __init__(self, **kwargs):
        self.config = kwargs
        self.subset_cfg = kwargs.get('subset_fraction', 1.0)

    def build_split(self, phase: str) -> BSDDataset:
        params = self.config.copy()
        
        if phase == 'train':
            params['split'] = 'train'
        elif phase == 'val':
            params['split'] = 'val'
        else:
            params['split'] = 'test'
        semantic_logger.info(f"Split: {params['split']}")

        if isinstance(self.subset_cfg, dict):
            params['subset_fraction'] = self.subset_cfg.get(phase, 1.0)
        else:
            params['subset_fraction'] = float(self.subset_cfg)
        semantic_logger.info(f"Used subset fraction... {params['subset_fraction']}")

        return BSDDataset(**params)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- bsd_builder
def bsd_builder(**kwargs) -> BSDDataManager:
    """
    Orchestrates the construction of a BSDDataset by resolving configuration keys.

    Parameters
    ----------
    **kwargs : Any
        Dynamic parameters including root, sigma, crop_size, and train status.

    Returns
    -------
    BSDDataset
        An instantiated BSD dataset.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Resolving BSD Dataset parameters...")
    debug_logger.debug(f"Raw builder kwargs: {list(kwargs.keys())}")

    root = kwargs.pop('root', None)
    if root is None:
        debug_logger.warning(f"No passed root parameter value. Switching to default ''.")
        semantic_logger.warning(f"No passed root parameter value. Switching to default ''.")
        root = ""

    # split = kwargs.pop('split', None)
    # if split is None:
    #     debug_logger.warning(f"No passed split parameter value. Switching to default 'train'.")
    #     semantic_logger.warning(f"No passed split parameter value. Switching to default 'train'.")
    #     split = 'train'

    sigma = kwargs.pop('sigma', None)
    if sigma is None:
        debug_logger.warning(f"No passed sigma parameter value. Switching to default '25.0'.")
        semantic_logger.warning(f"No passed sigma parameter value. Switching to default '25.0'.")
        sigma = 25.0

    crop_size = kwargs.pop('crop_size', None)
    if crop_size is None:
        debug_logger.warning(f"No passed crop_size parameter value. Switching to default '128'.")
        semantic_logger.warning(f"No passed crop_size parameter value. Switching to default '128'.")
        crop_size = 128

    color = kwargs.pop('color', None)
    if color is None:
        debug_logger.warning(f"No passed color parameter value. Switching to default 'rgb'.")
        semantic_logger.warning(f"No passed color parameter value. Switching to default 'rgb'.")
        color = "grayscale"

    subset_fraction = kwargs.pop('subset_fraction', None)
    if subset_fraction is None:
        debug_logger.warning(f"No passed subset_fraction parameter value. Switching to default '1.0'.")
        semantic_logger.warning(f"No passed subset_fraction parameter value. Switching to default '1.0'.")
        subset_fraction = 1.0

    fixed_rotation = kwargs.pop('fixed_rotation', None)
    if fixed_rotation is None:
        debug_logger.warning(f"No passed fixed_rotation parameter value. Switching to default '0.0'.")
        semantic_logger.warning(f"No passed fixed_rotation parameter value. Switching to default '0.0'.")
        fixed_rotation = 0.0
    
    return BSDDataManager(
        root=root,
        # split=split,
        sigma=sigma,
        crop_size=crop_size,
        color=color,
        subset_fraction=subset_fraction,
        fixed_rotation=fixed_rotation,
        **kwargs
    )

_INTERNAL_BUILDERS = {
    'denoising_bsd_standard': bsd_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "denoising_bsd_standard": VariantSpec(
        id="bsd",
        name="denoising_bsd_standard",
        label="Standard Denoising BSD",
        description=(
            "Standard loading pipeline for BSD68 (test) and BSD400 (train). "
            "Includes additive Gaussian white noise (AWGN) and random patch "
            "extraction for deep learning training."
        ),
        hyperparams=[],
        components=[]
    ),
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_DATA,
    id="bsd",
    label="BSD (Berkeley Segmentation Dataset)",
    description=(
        "Standard dataset for image denoising benchmarks. Consists of high-quality "
        "natural images used to evaluate signal recovery performance under various "
        "noise levels."
    ),
    variants=VARIANTS,
    default_variant="denoising_bsd_standard",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- BSDFactory
def BSDFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public factory for BSD dataset instantiation.

    Parameters
    ----------
    variant_id : str
        The specific variant to construct.
    **kwargs : Any
        Parameters for the dataset builder.

    Returns
    -------
    Any
        The constructed BSDDataset instance.

    Raises
    ------
    ValueError
        If the variant_id is not registered in internal builders.
    """
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Failed to build BSD: Variant {variant_id} unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in BSDDataset.")
    
    debug_logger.debug(f"Factory dispatching variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = BSDFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the ElementSpec for the BSD dataset against the project core.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(variant_id: str) -> None:
    """
    Validates a specific variant specification.

    Parameters
    ----------
    variant_id : str
        The variant to validate.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(f"{variant_id} not found in registered VARIANTS.")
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
    """Returns the dataset factory function."""
    return FACTORY