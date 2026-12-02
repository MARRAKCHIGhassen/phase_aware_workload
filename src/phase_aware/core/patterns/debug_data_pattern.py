# -*- coding: utf-8 -*-
"""
Model Profiler Module.
Analyzes model complexity, receptive field, and efficiency.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import os
import time
import torch

from typing import Dict, Final, Optional, Callable, Any

import torchvision

# Import custom libraries
from ._baseline import BasePattern
from ...constants import KIND_PATTERN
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

# == SupervisedPattern ==
class DebugDataPattern(BasePattern):
    """
    Minimal pattern to verify DataLoaders.
    Does NOT require a model or optimizer.
    """
    def __init__(self, max_epochs:int, all_paths: Dict[str, str], **kwargs):
        super().__init__(max_epochs=max_epochs, all_paths=all_paths, **kwargs)
        self.output_dir = kwargs.get("root_output", "./debug_outputs")
        os.makedirs(self.output_dir, exist_ok=True)
        # Flags to ensure we only print/save ONCE per epoch
        self.has_checked = {"train": False, "val": False, "test": False}

    # # OVERRIDE FIT: Do not loop over epochs. Do not loop over dataset.
    # def fit(self, train_loader, val_loader=None):
    #     print("\n=== STARTING FAST DATA VERIFICATION ===")
        
    #     # Check Train
    #     if train_loader:
    #         print(f" > Fetching 1 batch from TRAIN (Total: {len(train_loader)} batches)...")
    #         batch = next(iter(train_loader))
    #         self._verify_batch(batch, "train")
        
    #     # Check Val
    #     if val_loader:
    #         print(f" > Fetching 1 batch from VAL (Total: {len(val_loader)} batches)...")
    #         batch = next(iter(val_loader))
    #         self._verify_batch(batch, "val")
            
    #     print("=== VERIFICATION COMPLETE (Exiting Early) ===\n")

    def fit(self, train_loader, val_loader=None):
        print("\n=== STARTING FULL DATA INTEGRITY SWEEP ===")
        
        self._sweep_loader(train_loader, "train")
        if val_loader:
            self._sweep_loader(val_loader, "val")
            
        print("\n=== INTEGRITY CHECK PASSED (No crashes found) ===\n")

    def _sweep_loader(self, loader, stage):
        if not loader: return
        
        total_batches = len(loader)
        print(f"\n[{stage.upper()}] Scanning {total_batches} batches...")
        
        start_time = time.time()
        
        for i, batch in enumerate(loader):
            # 1. Verification (First Batch Only)
            if i == 0:
                self._verify_visuals(batch, stage)
                print(f"[{stage}] Batch 0 visual check saved. Scanning remaining data...")

            # 2. The Loop (Just touching data triggers loading/augmentation)
            # We don't need to do anything else. If a file is corrupt, 
            # the loader will crash here.
            
            # Optional: Simple progress bar every 10%
            if i > 0 and i % max(1, total_batches // 10) == 0:
                elapsed = time.time() - start_time
                speed = (i+1) / elapsed
                print(f"   > {i}/{total_batches} checked ({speed:.1f} batch/s)...")

    def _verify_visuals(self, batch, stage):
        try:
            x, y = batch
            # Console Stats
            print(f"   > Verified Shapes: Input {x.shape}, Target {y.shape}")
            print(f"   > Verified Range: [{x.min():.2f}, {x.max():.2f}]")

            # Save Image
            # Handle 3D (B, C, D, H, W) -> Middle Slice
            if x.ndim == 5: x = x[:, :, x.shape[2]//2]
            
            grid = torchvision.utils.make_grid(x[:8], nrow=4, normalize=True)
            save_path = os.path.join(self.output_dir, f"debug_{stage}_verified.png")
            torchvision.utils.save_image(grid, save_path)
        except Exception as e:
            print(f"[{stage}] VISUALIZATION ERROR: {e}")

    # ------------------------------------------------------------------
    # 1. Abstract Methods Implementation (Lifecycle & Steps)
    # ------------------------------------------------------------------

    def set_mode(self, train: bool):
        """No-op for data debugging, or simple logging."""
        mode = "Train" if train else "Eval"
        # debug_logger.info(f"[DEBUG] Set mode to: {mode}")

    def training_step(self, batch) -> Dict[str, Any]:
        """
        Intercepts the training batch to verify data.
        Returns dummy loss to satisfy optimization loop.
        """
        self._verify_batch(batch, stage="train")
        # Return a dummy tensor with grad so backward() doesn't crash
        return {"loss": torch.tensor(0.0, requires_grad=True)}

    def validation_step(self, batch) -> Dict[str, Any]:
        """Intercepts validation batch."""
        self._verify_batch(batch, stage="val")
        return {"loss": torch.tensor(0.0)}

    def test_step(self, batch) -> Dict[str, Any]:
        """Intercepts test batch."""
        self._verify_batch(batch, stage="test")
        return {"loss": torch.tensor(0.0)}

    def on_train_start(self):
        print("\n>>> [DEBUG] Starting Data Verification Epoch...")

    def on_train_end(self):
        print("<<< [DEBUG] Data Verification Epoch Complete.\n")

    # ------------------------------------------------------------------
    # 2. Checkpointing (No-ops for Debugging)
    # ------------------------------------------------------------------

    def save_checkpoint(self, filename: str):
        # We don't save model checkpoints in data debug mode
        pass

    def load_checkpoint(self, path: str):
        # We don't load model checkpoints in data debug mode
        pass

    def save_artifacts(self, stage="test"):
        # Artifacts (images) are saved immediately in _verify_batch
        pass

    # ------------------------------------------------------------------
    # 3. Verification Logic (The core functionality)
    # ------------------------------------------------------------------

    def _verify_batch(self, batch, stage: str):
        # Only run verification once per stage to avoid spamming logs/disk
        if self.has_checked.get(stage, False):
            return

        print(f"\n--- Verifying {stage.upper()} Batch ---")
        try:
            x, y = batch
            
            # A. Console Verification
            print(f"[{stage}] Input Shape:  {x.shape} | Type: {x.dtype} | Range: [{x.min():.2f}, {x.max():.2f}]")
            if isinstance(y, torch.Tensor):
                print(f"[{stage}] Target Shape: {y.shape} | Type: {y.dtype}")
            else:
                print(f"[{stage}] Target Type: {type(y)}")

            # B. Visual Verification (Save to Disk)
            # Handle 3D volumes (take middle slice) or 2D images
            img_viz = x[:8]
            if img_viz.ndim == 5: # (B, C, D, H, W)
                mid = img_viz.shape[2] // 2
                img_viz = img_viz[:, :, mid, :, :]
            
            # Create a grid
            grid = torchvision.utils.make_grid(img_viz, nrow=4, normalize=True)
            
            save_path = os.path.join(self.output_dir, f"debug_{stage}_batch.png")
            torchvision.utils.save_image(grid, save_path)
            print(f"[{stage}] Saved visualization to: {save_path}")

            self.has_checked[stage] = True

        except Exception as e:
            print(f"[{stage}] ERROR verifying batch: {e}")
            import traceback
            traceback.print_exc()

    # def verify_loader(self, loader, name):
    #     print(f"\n--- Checking {name} loader ---")
    #     if not loader:
    #         print("Loader is None/Empty.")
    #         return

    #     # Fetch one batch
    #     try:
    #         batch = next(iter(loader))
    #         x, y = batch
            
    #         # 1. Print Shapes
    #         print(f"[{name}] Input Shape:  {x.shape} (Type: {x.dtype})")
    #         print(f"[{name}] Target Shape: {y.shape} (Type: {y.dtype})")
    #         print(f"[{name}] Input Range:  [{x.min():.3f}, {x.max():.3f}]")
            
    #         # 2. Save Visualization
    #         # Handle Grayscale (1 channel) vs RGB (3 channels) for plotting
    #         # If ISIC mask (B, 1, H, W), it's fine.
    #         # If 3D volume, take middle slice.
    #         if x.ndim == 5: x = x[:, :, x.shape[2]//2] 
            
    #         # Create grid
    #         img_grid = torchvision.utils.make_grid(x[:8], nrow=4, normalize=True)
    #         target_grid = torchvision.utils.make_grid(y[:8], nrow=4, normalize=True)
            
    #         save_path = os.path.join(self.output_dir, f"debug_{name}_batch.png")
    #         torchvision.utils.save_image(torch.cat([img_grid, target_grid], dim=1), save_path)
    #         print(f"[{name}] Saved batch visualization to: {save_path}")
            
    #     except Exception as e:
    #         print(f"[{name}] CRASHED: {e}")
    #         import traceback
    #         traceback.print_exc()


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- debug_data_pattern_builder
def debug_data_pattern_builder(**kwargs):
    """
    Builder that maps generic construction keys to the class args.
    """
    # This ensures it is passed correctly to the SupervisedPattern and BasePattern
    max_epochs = kwargs.pop('max_epochs', 10)
    return DebugDataPattern(max_epochs=max_epochs, **kwargs)

_INTERNAL_BUILDERS = {
    'debug_data_pattern': debug_data_pattern_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "standard": VariantSpec(
        id="debug_data_pattern",
        name="standard",
        label="supervised",
        description="Standard training loop.",
        hyperparams=[
            HyperparamSpec(
                name="max_epochs", 
                py_type=int, 
                cli_flag="--epochs", 
                label="Epochs", 
                default=100, 
                help="Total number of training epochs",
                description="Total number of training epochs",
            ),
            HyperparamSpec(
                name="lr", 
                py_type=float, 
                cli_flag="--lr", 
                label="Learning Rate", 
                default=1e-3, 
                help="Global learning rate (if optimizer not pre-configured)",
                description="Global learning rate (if optimizer not pre-configured)",
            ),
            HyperparamSpec(
                name="early_stopping", 
                py_type=bool, 
                cli_flag="--early-stopping", 
                label="Early Stopping", 
                default=False, 
                help="Enable early stopping mechanism",
                description="Enable early stopping mechanism",
            ),
            HyperparamSpec(
                name="patience", 
                py_type=int, 
                cli_flag="--patience", 
                label="ES Patience", 
                default=5, 
                help="Epochs to wait for early stopping",
                description="Epochs to wait for early stopping",
            ),
        ],
        components=[]
    ),
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_PATTERN,
    id="debug_data_pattern", # Matches the logic we want
    label="Supervised Pattern",
    description="Generic supervised training.",
    variants=VARIANTS,
    default_variant="standard",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- DebugDataPatternFactory
def DebugDataPatternFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public Dispatcher.
    """
    if variant_id not in _INTERNAL_BUILDERS:
        raise ValueError(f"Variant '{variant_id}' not found in SegmentationMetrics.")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = DebugDataPatternFactory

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
