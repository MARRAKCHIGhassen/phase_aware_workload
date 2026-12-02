# -*- coding: utf-8 -*-
"""
Model Profiler Module.
Analyzes model complexity, receptive field, and efficiency.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import os
import copy

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from typing import Dict, Final, Optional, Callable, Any, Union, List, Tuple

from torchmetrics import MetricCollection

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
class SupervisedPattern(BasePattern):
    """
    The Universal Workhorse for Supervised Learning.
    
    Logic:
    1. Unpack Batch -> 2. Forward (Model or Components) -> 3. Loss -> 4. Backward (All Opts) -> 5. Metrics
    """
    
    # ===========

    # -- __init__
    def __init__(
        self,
        all_paths: Dict[str, str],
        # Core Math
        loss: nn.Module,
        # Unified Model Input
        models: Union[nn.Module, Dict[str, nn.Module]],
        max_epochs: int,
        # Metrics
        metrics_train: Optional[Any] = None,
        metrics_val: Optional[Any] = None,
        metrics_test: Optional[Any] = None,
        # Optimization
        optimizer: Optional[Union[torch.optim.Optimizer, List[torch.optim.Optimizer]]] = None,
        # Scheduler
        scheduler: Optional[Union[Any, List[Any]]] = None,
        # Base Engine Config
        **kwargs
    ) -> None:
        super().__init__(max_epochs=max_epochs, all_paths=all_paths, **kwargs)

        self.paths = all_paths

        # -------------------------------------------------------------
        # 1. ARCHITECTURE SETUP
        # -------------------------------------------------------------
        self.models = models if isinstance(models, dict) else {'main': models}
        # Device Placement
        for _, model in self.models.items():
            model.to(self.device)
            
        # -------------------------------------------------------------
        # 2. OPTIMIZATION SETUP
        # -------------------------------------------------------------
        self.optimizers = []
        if optimizer:
            self.optimizers = optimizer if isinstance(optimizer, list) else [optimizer]
            
        self.schedulers = []
        if scheduler:
            self.schedulers = scheduler if isinstance(scheduler, list) else [scheduler]

        # -------------------------------------------------------------
        # 3. METRICS & LOSS SETUP
        # -------------------------------------------------------------
        self.loss_fn = loss
        # 2. FIX: Wrap dicts in MetricCollection so we can call .to() and manage state easily
        #    This solves the "AttributeError: 'dict' object has no attribute 'to'"
        self.metrics_train = MetricCollection(metrics_train or {}).to(self.device)
        self.metrics_val = MetricCollection(metrics_val or {}).to(self.device)
        self.metrics_test = MetricCollection(metrics_test or {}).to(self.device)

        # Move metrics to device
        for m in [self.metrics_train, self.metrics_val, self.metrics_test]:
            if m: m.to(self.device)

        # -------------------------------------------------------------
        # 4. ARTIFACT STATE
        # -------------------------------------------------------------
        # Temporary buffers for embedding extraction during Test phase
        self._artifact_buffer: Dict[str, List[torch.Tensor]] = {
            "embeddings": [],
            "labels": [],
            "predictions": []
        }

        self._setup_weight_loading()
    
    # -----------------------------------------------------------------
    # LIFECYCLE STEPS
    # -----------------------------------------------------------------
    # -- fit (OVERRIDDEN to handle Dict Loaders)
    def fit(self, train_loader, val_loader=None, **kwargs):
        """
        Unwraps dictionary loaders provided by run.py before passing to the engine.
        """
        # 1. Unwrap Train Loader
        if isinstance(train_loader, dict):
            # Prioritize 'main', else take the first one
            if 'main' in train_loader:
                train_loader = train_loader['main']
            elif train_loader:
                train_loader = next(iter(train_loader.values()))
                debug_logger.warning("Train loader is a dict without 'main'. Using first available key.")
        
        # 2. Unwrap Val Loader
        if isinstance(val_loader, dict):
            if 'main' in val_loader:
                val_loader = val_loader['main']
            elif val_loader:
                val_loader = next(iter(val_loader.values()))
        
        return super().fit(train_loader, val_loader, **kwargs)
    
    # -- test (OVERRIDDEN)
    def test(self, dataloader, **kwargs):
        """
        Custom Test Loop that:
        1. Loads the best checkpoint (if available).
        2. Forces interpolation to 'bilinear' for high-quality outputs.
        """
        # 0. Unwrap Loader
        if isinstance(dataloader, dict):
            if 'main' in dataloader:
                dataloader = dataloader['main']
            elif dataloader:
                dataloader = next(iter(dataloader.values()))
                debug_logger.warning("Test loader is a dict without 'main'. Using first available key.")

        # 1. Load Best Checkpoint
        best_ckpt_path = os.path.join(self.ckpt_dir, "best.pth")
        if os.path.exists(best_ckpt_path):
            semantic_logger.info(f"Test Phase: Loading best model from {best_ckpt_path}")
            self.load_checkpoint(best_ckpt_path)
        else:
            # Fallback logic if needed, or warning
            semantic_logger.warning("Test Phase: 'best.pth' not found. Using current weights.")

        # 2. Force Interpolation (Bilinear)
        semantic_logger.info("Test Phase: Forcing 'bilinear' interpolation on all Upsample layers.")
        self._force_interpolation_mode(mode='bilinear')

        # 3. Run Standard Test Loop (via BasePattern)
        return super().test(dataloader, **kwargs)
    
    # -- _force_interpolation_mode
    def _force_interpolation_mode(self, mode: str = 'bilinear'):
        """
        Recursively finds all nn.Upsample layers and sets their mode.
        """
        for name, model in self.models.items():
            count = 0
            for module in model.modules():
                if isinstance(module, nn.Upsample):
                    # Only change if different to avoid overhead
                    if module.mode != mode:
                        module.mode = mode
                        # Ensure align_corners is valid for the mode
                        if mode in ['linear', 'bilinear', 'bicubic', 'trilinear']:
                            module.align_corners = False # Default safe choice
                        else:
                            module.align_corners = None
                        count += 1
            debug_logger.debug(f"Updated {count} Upsample layers in model '{name}' to mode='{mode}'")

    # -- training_step
    def training_step(self, batch) -> Dict[str, Any]:
        x, y = self._unpack_batch(batch)
        
        # 1. Forward
        out = self.forward_pass(x)
        y_pred = out["pred"] if isinstance(out, dict) else out
        
        # 2. Loss
        loss = self.loss_fn(y_pred, y)
        
        # 3. Backward (Multi-Optimizer Support)
        # We assume independent optimizers (common in Encoder/Head setups)
        # If they share parameters, this is still safe as grads accumulate
        for opt in self.optimizers: opt.zero_grad()
        loss.backward()
        for opt in self.optimizers: opt.step()
        
        # 4. Metrics
        if self.metrics_train:
            metric_args = {}
            if isinstance(out, dict):
                metric_args = {
                    'coeffs': out.get('scattering_coeffs', None), 
                    'input_x': x,
                    'filters': out.get('filters', None)
                }
            self.metrics_train.update(y_pred, y, **metric_args)
            
        return {"loss": loss, "pred": y_pred, "target": y}
    
    # -- validation_step
    def validation_step(self, batch) -> Dict[str, Any]:
        x, y = self._unpack_batch(batch)
        
        out = self.forward_pass(x)
        y_pred = out["pred"] if isinstance(out, dict) else out
        
        loss = self.loss_fn(y_pred, y)
        
        if self.metrics_val:
            metric_args = {}
            if isinstance(out, dict):
                metric_args = {
                    'coeffs': out.get('scattering_coeffs', None), 
                    'input_x': x,
                    'filters': out.get('filters', None)
                }
            self.metrics_val.update(y_pred, y, **metric_args)
            
        return {"loss": loss}
    
    # -- test_step
    def test_step(self, batch) -> Dict[str, Any]:
        x, y = self._unpack_batch(batch)
        
        out = self.forward_pass(x)
        y_pred = out["pred"] if isinstance(out, dict) else out
        
        loss = self.loss_fn(y_pred, y)

        if self.metrics_test:
            metric_args = {}
            if isinstance(out, dict):
                metric_args = {
                    'coeffs': out.get('scattering_coeffs', None), 
                    'input_x': x,
                    'filters': out.get('filters', None)
                }
            self.metrics_test.update(y_pred, y, **metric_args)
            
        # -------------------------------------------
        # ARTIFACT HARVESTING (Embeddings for t-SNE)
        # -------------------------------------------
        # We buffer them here and save them in 'save_artifacts' to keep memory low
        # Only detach and CPU move to avoid OOM
        if 'features' in out:
            self._artifact_buffer['embeddings'].append(out['features'].detach().cpu())
        
        self._artifact_buffer['predictions'].append(y_pred.detach().cpu())
        if y is not None:
            self._artifact_buffer['labels'].append(y.detach().cpu())

        return {"loss": loss}
    
    # -- on_train_start
    def on_train_start(self):
        """Called at end of fit(). Used for schedulers if needed."""
        # Simple epoch-based scheduler step
        pass # Schedulers usually stepped in loop, but if ReduceLROnPlateau, handle in fit()

    # -- on_train_end
    def on_train_end(self):
        """Called at end of fit(). Used for schedulers if needed."""
        # Simple epoch-based scheduler step
        pass # Schedulers usually stepped in loop, but if ReduceLROnPlateau, handle in fit()

    # -----------------------------------------------------------------
    # CORE LOGIC: FORWARD
    # -----------------------------------------------------------------
    # -- forward_pass
    def forward_pass(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        Determines execution flow based on dictionary keys.
        """
        # Case A: Separate Encoder/Head
        if 'encoder' in self.models and 'head' in self.models:
            feats = self.models['encoder'](x)
            pred = self.models['head'](feats)
            return {'pred': pred, 'features': feats}
            
        # Case B: Single Main Model
        if 'main' in self.models:
            out = self.models['main'](x)
            if isinstance(out, dict): return out
            return {'pred': out}
            
        # Case C: Fallback (Just run the first available model)
        key = next(iter(self.models))
        out = self.models[key](x)
        if isinstance(out, dict): return out
        return {'pred': out}
    
    # -- set_mode
    def set_mode(self, train: bool):
        """
        Smartly sets mode. 
        Crucial: Does NOT set .train() if the module has no trainable parameters (Frozen).
        """
        for _, model in self.models.items():
            if train:
                # Check if model is frozen (no params require grad)
                has_grad = any(p.requires_grad for p in model.parameters())
                if has_grad:
                    model.train()
                else:
                    model.eval() # Keep frozen layers (like Scattering) in eval
            else:
                model.eval()

    # -- step_schedulers
    def step_schedulers(self, monitor_metric: float):
        """Handles ReduceLROnPlateau vs Standard schedulers."""
        for sched in self.schedulers:
            if isinstance(sched, ReduceLROnPlateau):
                sched.step(monitor_metric)
            else:
                sched.step()

    # -- _unpack_batch
    def _unpack_batch(self, batch) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Standardizes batch unpacking (Dict vs Tuple)."""
        if isinstance(batch, dict):
            # Try standard keys (adaptable to MedMNIST/Decathlon)
            x = batch.get('image', batch.get('x', batch.get('input')))
            y = batch.get('label', batch.get('y', batch.get('target', batch.get('seg'))))
            
            if x is None: raise ValueError(f"Batch missing input key (checked 'image', 'x', 'input'). Keys: {batch.keys()}")
            return x, y
        
        # Assume Tuple (x, y)
        return batch[0], batch[1]
    
    # -----------------------------------------------------------------
    # PERSISTENCE
    # -----------------------------------------------------------------
    # -- save_checkpoint
    def save_checkpoint(self, filename: str):
        path = os.path.join(self.ckpt_dir, filename)
        temp_path = path + ".tmp"
        state = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'best_score': self.best_score,
            'models': {k: v.state_dict() for k, v in self.models.items()},
            'optimizers': [opt.state_dict() for opt in self.optimizers],
            'schedulers': [sch.state_dict() for sch in self.schedulers]
        }
        # Atomic Write
        torch.save(state, temp_path)
        os.replace(temp_path, path)
        debug_logger.debug(f"Checkpoint saved: {filename}")
        semantic_logger.debug(f"Checkpoint saved: {filename}")

    # -- load_checkpoint
    def load_checkpoint(self, path: str):
        if not os.path.exists(path): return
        checkpoint = torch.load(path, map_location=self.device)
        
        # Load Models
        if 'models' in checkpoint:
            for k, v in self.models.items():
                if k in checkpoint['models']:
                    v.load_state_dict(checkpoint['models'][k])
        
        # Load State
        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_score = checkpoint.get('best_score', float('inf'))
        
        # Load Optimizers
        if 'optimizers' in checkpoint:
            for i, opt in enumerate(self.optimizers):
                if i < len(checkpoint['optimizers']):
                    opt.load_state_dict(checkpoint['optimizers'][i])
                    
        # Load Schedulers
        if 'schedulers' in checkpoint:
            for i, sch in enumerate(self.schedulers):
                if i < len(checkpoint['schedulers']):
                    sch.load_state_dict(checkpoint['schedulers'][i])
                    
        debug_logger.info(f"Resumed from {path} (Epoch {self.current_epoch})")
        semantic_logger.info(f"Resumed from {path} (Epoch {self.current_epoch})")

    # -- save_artifacts
    def save_artifacts(self, stage="test"):
        """
        Dumps harvested embeddings and predictions to disk.
        """
        # 1. Embeddings
        if self._artifact_buffer['embeddings']:
            debug_logger.info("Saving Embeddings Artifact...")
            semantic_logger.info("Saving Embeddings Artifact...")
            feats = torch.cat(self._artifact_buffer['embeddings'], dim=0)
            
            # Helper to consolidate labels/preds
            labels = torch.cat(self._artifact_buffer['labels'], dim=0) if self._artifact_buffer['labels'] else None
            preds = torch.cat(self._artifact_buffer['predictions'], dim=0)
            
            torch.save(
                {'features': feats, 'labels': labels, 'predictions': preds},
                os.path.join(self.ckpt_dir, f"{stage}_embeddings.pt")
            )
            
        # Clear buffer to free RAM
        for k in self._artifact_buffer:
            self._artifact_buffer[k] = []

    # -- _setup_weight_loading
    def _setup_weight_loading(self):
        """
        Precedence:
        1. Resume (last.pth exists) -> Handled by fit(resume_from=...) in Runner.
        2. Transfer (model.initial_checkpoint exists) -> Load here.
        3. Scratch -> Do nothing.
        """
        # We only handle Transfer here. Resume is handled by the Engine's fit() call.
        # Check if we are resuming (if last.pth exists, Runner will pass it to fit, so we skip)
        last_ckpt = os.path.join(self.ckpt_dir, "last.pth")
        if os.path.exists(last_ckpt):
            return # Let Engine resume

        # Logic for Transfer Learning
        for name, model in self.models.items():
            if hasattr(model, 'initial_checkpoint'):
                self._sanitize_and_load(model, model.initial_checkpoint)


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- supervised_pattern_standard_builder
def supervised_pattern_standard_builder(**kwargs) -> SupervisedPattern:
    """
    Builder that maps generic construction keys to the class args.
    """

    # 1. Extract and REMOVE (pop) arguments that we handle explicitly.
    # This prevents them from being passed a second time via **kwargs.
    # The dictionary from builder has keys: 'models', 'optimizers', 'losses', 'data'
    # We map them to __init__ arguments.
    
    # Models
    models = kwargs.pop('models', {})
    if not models:
        raise ValueError("SupervisedPattern requires 'models'.")
    
    # Handle 'losses' dict -> single 'loss' module (usually 'main')
    losses_dict = kwargs.pop('losses', {}) # run.py passes 'losses' (plural)
    losses_dict = kwargs.pop('loss', losses_dict)
    # We must have at least one loss for supervised learning
    if not losses_dict:
        # Fallback for some configs where loss might be directly passed or missing
        # But Supervised usually mandates it.
        # We try to see if 'loss' was passed directly in kwarg
        raise ValueError(
            "SupervisedPattern requires a loss function, but none were provided in the config under 'loss'."
        )
    main_loss = losses_dict.get('main', next(iter(losses_dict.values())))
    
    # Handle 'optimizers' dict -> list of optimizers
    # Optimizers -> optimizer
    opts_dict = kwargs.pop('optimizers', {}) # run.py passes 'optimizers' (plural)
    opts_dict = kwargs.pop('optimizer', opts_dict) # fallback
    # Convert dict of optimizers to list
    if isinstance(opts_dict, dict):
        opt_list = list(opts_dict.values())
    elif isinstance(opts_dict, list):
        opt_list = opts_dict
    else:
        opt_list = []

    # The Master Builder returns 'metrics', not 'metrics_train'
    all_metrics = kwargs.pop('metrics', None)
    if not all_metrics:
        debug_logger.warning("No metrics are passed to supervised pattern")
        debug_logger.warning("No metrics are passed to supervised pattern")
        all_metrics = {}
    
    # Simple strategy: Share the same metric instances across phases.
    # The Engine's run_epoch() calls .reset() at the start of every epoch, 
    # so reusing instances is safe for sequential execution (Train -> Val).
    metrics_train = copy.deepcopy(all_metrics)
    metrics_val   = copy.deepcopy(all_metrics)
    metrics_test  = copy.deepcopy(all_metrics)

    # This ensures it is passed correctly to the SupervisedPattern and BasePattern
    # run.py passes **core.get('phases', {}) which becomes kwargs['train']
    if 'train' in kwargs and isinstance(kwargs['train'], dict):
        potential_epochs = kwargs['train'].get('epochs')
        if potential_epochs is not None and 'max_epochs' not in kwargs:
            kwargs['max_epochs'] = potential_epochs
            debug_logger.debug(f"Extracted max_epochs={potential_epochs} from phase config.")
    max_epochs = kwargs.pop('max_epochs', 10)

    return SupervisedPattern(
        models=models,
        loss=main_loss,
        optimizer=opt_list,
        metrics_train=metrics_train, 
        metrics_val=metrics_val,
        metrics_test=metrics_test,
        max_epochs=max_epochs,
        **kwargs # Passes through 'max_epochs', 'run_dir', etc.
    )

_INTERNAL_BUILDERS = {
    'supervised_pattern_standard': supervised_pattern_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "supervised_pattern_standard": VariantSpec(
        id="supervised_pattern",
        name="supervised_pattern_standard",
        label="supervised",
        description="Standard training loop.",
        hyperparams=[],
        components=[]
    ),
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_PATTERN,
    id="supervised_pattern", # Matches the logic we want
    label="Supervised Pattern",
    description="Generic supervised training.",
    variants=VARIANTS,
    default_variant="supervised_pattern_standard",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- SupervisedPatternFactory
def SupervisedPatternFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public Dispatcher.
    """
    if variant_id not in _INTERNAL_BUILDERS:
        raise ValueError(f"Variant '{variant_id}' not found in SegmentationMetrics.")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = SupervisedPatternFactory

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
