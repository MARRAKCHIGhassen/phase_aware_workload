# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: ISIC Dataset.
====================

This module provides the implementation for the International Skin Imaging 
Collaboration (ISIC) dataset, specifically tailored for lesion segmentation. 
It handles synchronized image-mask augmentations, spatial normalization, 
and split management for training and validation.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import os
import glob
from PIL import Image
from torchvision.transforms.functional import InterpolationMode

from typing import Final, Tuple, Optional, Dict, Callable, Any

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import Normalize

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

# == ISICDataset ==
class ISICDataset(Dataset):
    """
    ISIC Skin Lesion Segmentation Dataset implementation.

    This class handles synchronized augmentation for image-mask pairs, including
    flipping and discrete rotations. It supports both RGB and grayscale modes
    and applies standard ImageNet normalization for color inputs.

    Parameters
    ----------
    root : str
        The base directory where the ISIC-18 dataset is located.
    image_size : int, default=128
        The target resolution for spatial resizing (square).
    train : bool, default=True
        Whether to load the training split or the validation split.
    subset_fraction : float, default=1.0
        The portion of the dataset to be utilized (for rapid prototyping).
    grayscale : bool, default=False
        If True, converts the input images to single-channel grayscale.
    split : Optional[str], default=None
        Overrides the 'train' flag to target a specific folder (e.g., 'test').
    **kwargs : Any
        Additional keyword arguments for inheritance support.
    """
    
    # ===========

    # -- __init__
    def __init__(
        self, 
        root: str, 
        split: str = "train", 
        size: Tuple[int, int] = (256, 256),
        color: str = 'rgb',
        subset_fraction: float = 1.0,
        **kwargs
    ):
        """
        Initializes the ISIC Dataset with path resolution and file discovery.
        """
        # ------------------------------------------------
        super().__init__()

        self.root = root
        self.split = split
        self.size = size if isinstance(size, tuple) else tuple(size)
        self.grayscale = (color == 'grayscale')
        self.subset_fraction = subset_fraction
        
        semantic_logger.info(f"Initializing ISICDataset \n"
            f"(Mode: {'Train' if split == 'train' else 'Test'}, \n"
            f"Color: {'Grayscale' if self.grayscale else 'RGB'}) \n"
            f"Size: {self.size}, Subset: {subset_fraction})"
        )
        
        # 1. Path Resolution
        self.img_dir = os.path.join(root, "ISIC-18", split, "data")
        self.mask_dir = os.path.join(root, "ISIC-18", split, "ground_truth")
        semantic_logger.warning(f"Fetching {split} split from {os.path.join(root, 'ISIC-18', split)}")

        # 2. File Discovery
        extensions = ["*.jpg", "*.png"]
        self.images = []
        self.masks = []
        for ext in extensions:
            self.images.extend(glob.glob(os.path.join(self.img_dir, ext)))
            self.masks.extend(glob.glob(os.path.join(self.mask_dir, ext)))
        self.images = sorted(self.images)
        self.masks = sorted(self.masks)

        # Validation checks
        if not self.images:
            semantic_logger.warning(f"No images found in {self.img_dir}")
            raise ValueError(f"No images found in {self.img_dir}")
        if not self.masks:
            semantic_logger.warning(f"No images found in {self.mask_dir}")
            raise ValueError(f"No masks found in {self.mask_dir}")
        if len(self.images) != len(self.masks) and split != 'test':
            min_len = min(len(self.img_dir), len(self.mask_dir))
            self.images = self.images[:min_len]
            self.masks = self.masks[:min_len]
            semantic_logger.warning(f"Mismatch between images and masks count. Keeping {min_len} samples.")

        # 3. Subsetting
        if subset_fraction < 1.0:
            count = int(len(self.images) * subset_fraction)
            self.images = self.images[:count]
            self.masks = self.masks[:count]
            debug_logger.info(f"Subset active: Loaded {count} samples ({subset_fraction*100}%)")
        

        # Standard Normalization (ImageNet)
        self.normalize = Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
        
        semantic_logger.info(f"ISICDataset loaded successfully with {len(self.images)} samples.")

    # -- __len__
    def __len__(self):
        """
        Returns the total number of images in the dataset.

        Returns
        -------
        int
            Number of samples.
        """
        # ------------------------------------------------
        return len(self.images)

    # -- __getitem__
    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieves an image and its corresponding segmentation mask.

        Parameters
        ----------
        idx : int
            Index of the sample to fetch.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            Normalized image tensor and binary mask tensor.
        """
        # ------------------------------------------------

        debug_logger.debug(f"Fetching sample index: {idx}")

        # Load Image
        img_path = self.images[idx]
        mask_path = self.masks[idx]
        image = Image.open(img_path).convert('L' if self.grayscale else 'RGB')
        mask = Image.open(mask_path).convert('L')

        # 1. To Tensor (Convert immediately to fix type errors)
        # This scales [0, 255] -> [0.0, 1.0]
        img = TF.to_tensor(image)
        mask = TF.to_tensor(mask)

        # 2. Resize (On Tensor)
        # Use InterpolationMode enum to handle Tensor resizing correctly
        img = TF.resize(img, list(self.size), interpolation=InterpolationMode.BILINEAR)
        if mask is not None:
            mask = TF.resize(mask, list(self.size), interpolation=InterpolationMode.NEAREST)

        # 3. Synchronized Augmentation (Train Only)
        if self.split == 'train':
            # Horizontal Flip
            if torch.rand(1) < 0.5:
                img = TF.hflip(img)
                if mask is not None: mask = TF.hflip(mask)

            # Vertical Flip
            if torch.rand(1) < 0.5:
                img = TF.vflip(img)
                if mask is not None: mask = TF.vflip(mask)

            # Rotation (90 deg increments)
            rot = torch.randint(0, 4, (1,)).item()
            if rot > 0:
                angle = rot * 90
                img = TF.rotate(img, angle, interpolation=InterpolationMode.BILINEAR)
                if mask is not None: mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)

        # 4. Final Processing
        if self.grayscale:
            img = TF.rgb_to_grayscale(img)
        else:
            # Apply Normalization for RGB
            img = self.normalize(img)
            
        # Binarize Mask (Ensure exact 0/1)
        if mask is not None:
            # 1. Binarize
            mask = (mask > 0.5).float()
            # 2. Remove the channel dim: (1, H, W) -> (H, W)
            mask = mask.squeeze(0)
            # 3. Convert to Long for CrossEntropy compatibility
            mask = mask.long()
        else:
            mask = torch.zeros(self.size, dtype=torch.long)

        # Return: Input (Image), Target (Mask)
        return img, mask

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# DATA MANAGER (NEW)
# ---------------------------------------------------------------------
class ISICDataManager:
    """
    Manager that spawns Phase-Specific Datasets (Train/Val/Test).
    """
    def __init__(self, **kwargs):
        self.config = kwargs
        self.subset_cfg = kwargs.get('subset_fraction', 1.0)

    def build_split(self, phase: str) -> ISICDataset:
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

        return ISICDataset(**params)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- isic_segmentation_standard_builder
def isic_segmentation_standard_builder(**kwargs) -> ISICDataManager:
    """
    Builder function to instantiate an ISICDataset from configuration parameters.

    Parameters
    ----------
    **kwargs : Any
        Keyword arguments including root, image_size, and split flags.

    Returns
    -------
    ISICDataset
        The instantiated dataset.
    """
    # ------------------------------------------------
    root = kwargs.pop('root', None)
    if root is None:
        debug_logger.warning(f"No passed root parameter value. Switching to default ''.")
        semantic_logger.warning(f"No passed root parameter value. Switching to default ''.")
        root = ""

    split = kwargs.pop('split', None)
    if split is None:
        debug_logger.warning(f"No passed split parameter value. Switching to default 'train'.")
        semantic_logger.warning(f"No passed split parameter value. Switching to default 'train'.")
        split = 'train'

    size = kwargs.pop('size', None)
    if size is None:
        debug_logger.warning(f"No passed size parameter value. Switching to default '(256, 256)'.")
        semantic_logger.warning(f"No passed size parameter value. Switching to default '(256, 256)'.")
        size = (256, 256)

    color = kwargs.pop('color', None)
    if color is None:
        debug_logger.warning(f"No passed color parameter value. Switching to default 'rgb'.")
        semantic_logger.warning(f"No passed color parameter value. Switching to default 'rgb'.")
        color = "rgb"

    subset_fraction = kwargs.pop('subset_fraction', None)
    if subset_fraction is None:
        debug_logger.warning(f"No passed subset_fraction parameter value. Switching to default '1.0'.")
        semantic_logger.warning(f"No passed subset_fraction parameter value. Switching to default '1.0'.")
        subset_fraction = 1.0
    
    return ISICDataManager(
        root=root,
        split=split,
        size=size,
        color=color,
        subset_fraction=subset_fraction,
        **kwargs
    )

_INTERNAL_BUILDERS = {
    'isic_segmentation_standard': isic_segmentation_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "isic_segmentation_standard": VariantSpec(
        id="isic_segmentation",
        name="isic_segmentation_standard",
        label="ISIC 2018 Skin Lesion Segmentation",
        description=(
            "Standard loading variant for ISIC 2018. Features synchronized image-mask "
            "spatial augmentations (flips and orthogonal rotations) designed for "
            "semantic segmentation tasks."
        ),
        hyperparams=[],
        components=[]
    ),
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_DATA,
    id="isic_segmentation",
    label="ISIC Dataset",
    description=(
        "The International Skin Imaging Collaboration dataset for lesion segmentation. "
        "Provides dermoscopic images paired with physician-annotated masks."
    ),
    variants=VARIANTS,
    default_variant="isic_segmentation_standard",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- ISICFactory
def ISICFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public factory dispatcher for ISIC datasets.

    Parameters
    ----------
    variant_id : str
        The specific identifier for the variant to build.
    **kwargs : Any
        Arbitrary builder arguments.

    Returns
    -------
    Any
        The constructed dataset instance.
    """
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Requested unknown ISIC variant: {variant_id}")
        raise ValueError(f"Variant '{variant_id}' not found in ISICDataset.")
        
    debug_logger.debug(f"Dispatching ISIC builder for variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = ISICFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """Validates the ElementSpec using the core validation logic."""
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)

# -- validate_variant_spec
def validate_variant_spec(variant_id: str) -> None:
    """Validates a specific variant's specification."""
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(f"{variant_id} not found in ISIC variant mapping.")
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level dataset specification."""
    return SPEC

# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a chosen variant."""
    return VARIANTS.get(variant_id)

# -- get_factory
def get_factory() -> Callable[..., Any]: 
    """Returns the factory function for the ISIC element."""
    return FACTORY
