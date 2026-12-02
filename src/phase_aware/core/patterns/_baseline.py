# -*- coding: utf-8 -*-
"""
Base Engine Module.
Defines the skeleton for all training loops (Template Method Pattern).

Capabilities:
- Lifecycle Management: fit(), test()
- State Persistence: Checkpointing, Resuming
- Logging: Unified Tensorboard/Terminal via MLLogger
- Early Stopping: Built-in logic
- Artifacts: Automatic JSON/Matrix saving
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import os
import json
import shutil

import torch
from torch.utils.tensorboard.writer import SummaryWriter

from typing import Dict, Optional, Any, Tuple
from abc import ABC, abstractmethod
# from tqdm import tqdm

# Import custom libraries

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

# == BasePattern ==
class BasePattern(ABC):
    """
    Abstract Base Class for all Trainers.
    
    The 'Engine' governs the flow of the experiment (Epochs -> Batches -> Logging -> Saving),
    while the Child Class governs the Logic (Forward -> Loss -> Backward).
    """
    
    # ===========

    # -- __init__
    def __init__(
        self, 
        all_paths: Dict[str, str],
        max_epochs: int,
        log_interval: int = 1,
        monitored_value: str = "loss",
        device: str = "cuda",
        early_stopping: bool = False,
        patience: int = 5,
        min_delta: float = 0.0,
        **kwargs
    ):
        """
        Args:
            run_dir: Directory for checkpoints, logs, and results.
            max_epochs: Total training epochs.
            log_interval: Frequency of logging (in epochs).
            device: 'cuda' or 'cpu'.
            early_stopping: Enable early stopping mechanism.
            patience: Epochs to wait before stopping.
            min_delta: Minimum change to qualify as an improvement.
        """
        # Change 2: Route paths correctly based on YAML keys
        self.paths = all_paths
        self.run_dir = all_paths.get('run', None) # Fallback
        if self.run_dir is None:
            semantic_logger.error(f"WITHIN BASEPATTERN, No passed run_dir. Defaulting to 'run'")
            semantic_logger.error(f"WITHIN BASEPATTERN, No passed run_dir. Defaulting to 'run'")
            self.run_dir = os.path.join('.', 'run')
        self.ckpt_dir = all_paths.get('models', self.run_dir) # Use 'models' for .pth
        self.results_dir = all_paths.get('results', self.run_dir) # Use 'results' for .json
        self.log_dir = all_paths.get('log', self.run_dir) # Use 'log' for TensorBoard

        self.max_epochs = max_epochs
        self.log_interval = log_interval
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        # Experiment State
        self.current_epoch = 0
        self.global_step = 0
        self.best_score = float('inf') # Assumes minimization (Loss).
        self.monitored_value = monitored_value
        
        # Early Stopping State
        self.early_stopping_enabled = early_stopping
        self.es_patience = patience
        self.es_delta = min_delta
        self.es_counter = 0
        self.es_best_loss = float('inf')
        
        # Setup Workspace (Ensure all category folders exist)
        for p in self.paths.values():
            if isinstance(p, str): os.makedirs(p, exist_ok=True)
        # TensorBoard uses the dedicated log directory
        self.writer = SummaryWriter(log_dir=self.log_dir) 
        self._setup_logging()

    # -----------------------------------------------------------------
    # LIFECYCLE: FIT
    # -----------------------------------------------------------------
    # -- fit
    def fit(self, train_loader, val_loader=None, resume_from: Optional[str] = None, extended_epochs: Optional[int] = None):
        """
        The Master Training Loop.
        """
        debug_logger.info("Starting Training Phase...")
        semantic_logger.info("Starting Training Phase...")

        # 0. Resume if requested
        if resume_from and os.path.exists(resume_from):
            self.load_checkpoint(resume_from)
        
        # Handle extending training after resume
        target_epochs = extended_epochs if extended_epochs is not None else self.max_epochs
        if self.current_epoch >= target_epochs:
            debug_logger.warning(
                f"Current epoch {self.current_epoch} >= Max epochs {target_epochs}. Training will not run."
            )
            semantic_logger.warning(
                f"Current epoch {self.current_epoch} >= Max epochs {target_epochs}. Training will not run."
            )

        self.on_train_start()

        for epoch in range(self.current_epoch, self.max_epochs):
            self.current_epoch = epoch
            
            # 1. Train Loop
            train_metrics = self.run_epoch(train_loader, mode="train")
            
            # 2. Validation Loop
            val_metrics = {}
            if val_loader:
                val_metrics = self.run_epoch(val_loader, mode="val")
                
            # 3. Logging & Visualization
            if (epoch + 1) % self.log_interval == 0:
                self.log_epoch_results(train_metrics, val_metrics, epoch)
                self._log_to_tensorboard(train_metrics, val_metrics, epoch)
                # Define Filename Once
                ckpt_name = f"epoch{epoch+1:03d}_global{self.global_step:06d}.pth"
                # Save Current
                self.save_checkpoint(ckpt_name)
                self.save_metric_results(train_metrics, f"epoch{epoch+1:03d}_global{self.global_step:06d}_train_results.json")
                self.save_metric_results(val_metrics, f"epoch{epoch+1:03d}_global{self.global_step:06d}_val_results.json")
                # Copy as Latest (FIXED)
                src_path = os.path.join(self.ckpt_dir, ckpt_name)
                dst_path = os.path.join(self.ckpt_dir, "last.pth")
                if os.path.exists(src_path):
                    shutil.copyfile(src_path, dst_path)
            
            # 4. Best Model Logic
            # We track 'loss' by default. Children can override `get_monitor_metric`.
            monitor_val, monitored_value = self.get_monitor_metric(val_metrics if val_loader else train_metrics)
            # Save Best
            if self._is_improvement(monitor_val):
                self.best_score = monitor_val
                # Save specific name
                best_name = "best_{}.pth".format(monitored_value)
                self.save_checkpoint(best_name)
                # Save standard alias for other patterns
                src = os.path.join(self.ckpt_dir, best_name)
                dst = os.path.join(self.ckpt_dir, "best.pth")
                if os.path.exists(src):
                    shutil.copyfile(src, dst)
                
            # 5. Early Stopping
            self.step_schedulers(monitor_val)
            if self.early_stopping_enabled and val_loader:
                if self.check_early_stopping(val_metrics.get("loss", float('inf'))):
                    debug_logger.info(f"Early stopping triggered at epoch {epoch+1}.")
                    semantic_logger.info(f"Early stopping triggered at epoch {epoch+1}.")
                    break
                    
        self.on_train_end()
        self.writer.close()
        debug_logger.info("Training Finished.")
        semantic_logger.info("Training Finished.")

    # -----------------------------------------------------------------
    # LIFECYCLE: TEST
    # -----------------------------------------------------------------
    # -- test
    def test(self, test_loader, checkpoint_path: Optional[str] = None):
        """
        The Testing Phase.
        Automatically loads weights, runs inference, and dumps artifacts.
        """
        debug_logger.info("Starting Testing Phase...")
        semantic_logger.info("Starting Testing Phase...")
        
        # 1. Load weights (Best or specific)
        if checkpoint_path is None:
            # Default to best model in run_dir
            checkpoint_path = os.path.join(self.ckpt_dir, "best.pth")
            
        if os.path.exists(checkpoint_path):
            self.load_checkpoint(checkpoint_path)
            debug_logger.info(f"Loaded checkpoint for testing: {checkpoint_path}")
            semantic_logger.info(f"Loaded checkpoint for testing: {checkpoint_path}")
        else:
            debug_logger.warning(f"No checkpoint found at {checkpoint_path}. Testing with current weights.")
            semantic_logger.warning(f"No checkpoint found at {checkpoint_path}. Testing with current weights.")
            
        # 2. Run Inference
        test_metrics = self.run_epoch(test_loader, mode="test")
        
        # 3. Persistence
        self.save_metric_results(test_metrics, "test_results.json")
        self.save_artifacts("test") # Hook for Confusion Matrix / Embeddings
        
        debug_logger.info(f"Test Finished. Metrics saved.")
        semantic_logger.info(f"Test Finished. Metrics saved.")
        return test_metrics
    
    # -----------------------------------------------------------------
    # CORE: RUN EPOCH
    # -----------------------------------------------------------------
    # -- run_epoch
    def run_epoch(self, loader, mode="train") -> Dict[str, float]:
        """
        Generic iterator for Train, Val, and Test.
        Handles: Progress Bar, Device Transfer, Metric Aggregation.
        """
        is_train = (mode == "train")
        self.set_mode(is_train)
        
        # Reset Metrics in Collection
        self._reset_metrics(mode)
            
        # Setup Progress Bar
        desc = f"{mode.upper()} Ep {self.current_epoch+1}/{self.max_epochs}" if is_train else f"{mode.upper()}"
        # pbar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
        
        epoch_loss = 0.0
        steps = 0

        for batch in loader:
            batch = self.to_device(batch)
            
            # --- STEP ---
            if is_train:
                step_out = self.training_step(batch)
            elif mode == "val":
                with torch.no_grad(): step_out = self.validation_step(batch)
            else: # Test
                with torch.no_grad(): step_out = self.test_step(batch)
            # ------------
            
            # --- FIXED: Robust Step Output Handling ---
            # If step_out is None (e.g. skipped batch or void test_step), skip loss accum.
            if step_out:
                # Loss Accumulation
                # Children can return {'loss': ..., 'loss_ce': ...} for breakdown logging
                loss_tensor = step_out.get("loss", torch.tensor(0.0))
                loss_val = loss_tensor.item()
                epoch_loss += loss_val
                steps += 1
            else:
                # Optionally log warning if expecting output
                # debug_logger.warning(f"Step {batch_idx} returned None.")
                pass
            
            # Update Step (Global)
            if is_train: self.global_step += 1
            
            # Pbar visual update (Show loss)
            # pbar.set_postfix({"loss": f"{loss_val:.4f}"})

        # Finalize Epoch Stats
        avg_loss = epoch_loss / (steps + 1e-8)
        results = {"loss": avg_loss}
        
        # Compute & Merge Custom Metrics (Dice, Acc, etc.)
        results.update(self._compute_metrics(mode))

        return {k: (v.item() if isinstance(v, torch.Tensor) else v) for k, v in results.items()}
    
    # -- get_monitor_metric
    def get_monitor_metric(self, metrics: Dict[str, float]) -> Tuple[float, str]:
        """
        Override this to monitor 'dice', 'accuracy' instead of 'loss'.
        Default: returns 'loss'.
        """
        if self.monitored_value in metrics.keys():
            return metrics[self.monitored_value], self.monitored_value
        return metrics.get("loss", float('inf')), "loss"

    # -- _is_improvement
    def _is_improvement(self, current_val: float) -> bool:
        """
        Override this if maximizing a metric (e.g. Dice).
        Default: Minimizing Loss.
        """
        return current_val < self.best_score

    # -----------------------------------------------------------------
    # HELPERS: STATE & IO
    # -----------------------------------------------------------------
    # -- _setup_logging
    def _setup_logging(self, *args, **kwargs):
        """Initializes internal trackers or connects to MLLogger."""
        # Placeholder for MLLogger initialization if strictly required.
        # In this base, we use standard logging which connects to the system's logger.
        debug_logger.info(f"Engine initialized on device: {self.device}")
        semantic_logger.info(f"Engine initialized on device: {self.device}")
        debug_logger.info(f"Artifacts will be saved to: {self.run_dir}")
        semantic_logger.info(f"Artifacts will be saved to: {self.run_dir}")

    # -- _log_to_tensorboard
    def _log_to_tensorboard(self, train, val, epoch):
        for k, v in train.items():
            self.writer.add_scalar(f"Train/{k}", v, epoch)
        if val:
            for k, v in val.items():
                self.writer.add_scalar(f"Val/{k}", v, epoch)

    # -- to_device
    def to_device(self, batch):
        """Recursively moves batch to device."""
        if isinstance(batch, torch.Tensor): 
            return batch.to(self.device)
        elif isinstance(batch, dict): 
            return {k: self.to_device(v) for k, v in batch.items()}
        elif isinstance(batch, (list, tuple)): 
            return [self.to_device(v) for v in batch]
        return batch

    # -- check_early_stopping
    def check_early_stopping(self, current_loss: float) -> bool:
        """Checks if training should stop based on validation loss."""
        if current_loss < (self.es_best_loss - self.es_delta):
            self.es_best_loss = current_loss
            self.es_counter = 0
        else:
            self.es_counter += 1
        return self.es_counter >= self.es_patience
    
    # -- step_schedulers
    def step_schedulers(self, monitor_metric: float):
        """Steps all schedulers, handling ReduceLROnPlateau."""
        # Must be implemented/called by children who hold the schedulers list
        pass
    
    # -- save_metric_results
    def save_metric_results(self, metrics: Dict[str, float], filename: str):
        """Dumps dictionary to JSON."""
        path = os.path.join(self.results_dir, filename)
        try:
            with open(path, 'w') as f:
                json.dump(metrics, f, indent=4)
        except Exception as e:
            debug_logger.error(f"Failed to save metrics: {e}")
            semantic_logger.error(f"Failed to save metrics: {e}")
    
    # -- log_epoch_results
    def log_epoch_results(self, train: Dict, val: Dict, epoch: int):
        """Verbose Logging to Terminal."""
        # Clean float formatting for readability
        def fmt(d): return " | ".join([f"{k}: {v:.4f}" for k, v in d.items() if "loss" in k or "acc" in k or "dice" in k])
        
        debug_logger.info(f"Epoch {epoch+1} Results:")
        semantic_logger.info(f"Epoch {epoch+1} Results:")
        debug_logger.info(f"  TRAIN: {fmt(train)}")
        semantic_logger.info(f"  TRAIN: {fmt(train)}")
        if val:
            debug_logger.info(f"  VALID: {fmt(val)}")
            semantic_logger.info(f"  VALID: {fmt(val)}")

    # -- _reset_metrics
    def _reset_metrics(self, mode: str):
        """Resets the MetricCollection for the given mode."""
        col = getattr(self, f"metrics_{mode}", None)
        if col: col.reset()

    # -- _compute_metrics
    def _compute_metrics(self, mode: str) -> Dict[str, float]:
        """Computes and cleans the MetricCollection for the given mode."""
        col = getattr(self, f"metrics_{mode}", None)
        if not col: return {}
        
        raw = col.compute()
        # Ensure we return floats, not tensors, for JSON serialization
        clean = {}
        for k, v in raw.items():
            clean[k] = v.item() if isinstance(v, torch.Tensor) else v
        return clean

    # -- _sanitize_and_load
    def _sanitize_and_load(self, model: torch.nn.Module, path: str):
        """Smart loader: Unwraps keys, filters mismatched shapes, loads with strict=False."""
        if not os.path.exists(path):
            return

        semantic_logger.info(f"Loading weights from: {path}")
        state_dict = torch.load(path, map_location=self.device)

        # 1. Unwrap common wrappers
        for key in ['params', 'model', 'net', 'state_dict']:
            if key in state_dict and isinstance(state_dict[key], dict):
                state_dict = state_dict[key]
                break

        # 2. Filter Mismatches
        model_state = model.state_dict()
        sanitized_state = {}
        
        for k, v in state_dict.items():
            if k in model_state:
                if v.shape == model_state[k].shape:
                    sanitized_state[k] = v
                # Else: Shape mismatch -> Skip
            # Else: Key not in model -> Skip

        # 3. Load
        missing, _ = model.load_state_dict(sanitized_state, strict=False)
        if missing:
            debug_logger.info(f"Loaded with {len(missing)} missing keys (expected for transfer learning).")

    # -----------------------------------------------------------------
    # ABSTRACT INTERFACE (Must be implemented by Children)
    # -----------------------------------------------------------------
    # -- set_mode
    @abstractmethod
    def set_mode(self, train: bool):
        """Sets the model(s) to train or eval mode."""
        pass

    # -- training_step
    @abstractmethod
    def training_step(self, batch) -> Dict[str, Any]:
        """
        Execute Forward -> Loss -> Backward -> Optimizer Step.
        Returns: {'loss': tensor, 'pred': ..., 'target': ...}
        """
        pass

    # -- validation_step
    @abstractmethod
    def validation_step(self, batch) -> Dict[str, Any]:
        """
        Execute Forward -> Loss.
        Returns: {'loss': tensor}
        """
        pass

    # -- test_step
    @abstractmethod
    def test_step(self, batch) -> Dict[str, Any]:
        """
        Execute Forward -> Metric Update.
        Can optionally hook for artifact saving.
        """
        pass

    # -- save_checkpoint
    @abstractmethod
    def save_checkpoint(self, filename: str):
        """Saves model components to disk."""
        pass

    # -- load_checkpoint
    @abstractmethod
    def load_checkpoint(self, path: str):
        """Loads model components from disk."""
        pass

    # -- on_train_start
    @abstractmethod
    def on_train_start(self): pass

    # -- on_train_end
    @abstractmethod
    def on_train_end(self): pass

    # -- save_artifacts
    @abstractmethod
    def save_artifacts(self, stage="test"):
        """Hook for saving Confusion Matrices, Embeddings, ROC curves."""
        pass
