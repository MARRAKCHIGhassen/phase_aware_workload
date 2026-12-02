# -*- coding: utf-8 -*-
"""
Stability Pattern Module.
Evaluates model robustness against geometric transformations (Rotation).
"""
from __future__ import annotations
import logging
import os
import torch
import torchvision.transforms.functional as TF
from typing import Callable, Tuple, Optional, Any, Dict, List

from ._baseline import BasePattern
from ..metrics.stability_metrics import StabilityMetrics
from ...constants import KIND_PATTERN
from ...utils._internal.core import ElementSpec, VariantSpec, HyperparamSpec

# ---------------------------------------------------------------------
# LOGGERS
# ---------------------------------------------------------------------
debug_logger = logging.getLogger(f"{__name__.split('.')[0]}.debug")
semantic_logger = logging.getLogger(f"{__name__.split('.')[0]}.semantic")

# ---------------------------------------------------------------------
# IMPLEMENTATION
# ---------------------------------------------------------------------

class StabilityPattern(BasePattern):
    """
    Inference-only pattern for Group C (Rotational Robustness).
    """
    def __init__(
        self, 
        all_paths: Dict[str, str],
        models: Any, 
        metrics_test: StabilityMetrics, 
        rotations: List[int] = [0, 15, 30, 45, 90], 
        **kwargs
    ):
        # Force max_epochs=1 as this is a single-pass inference pattern
        super().__init__(max_epochs=1, all_paths=all_paths, **kwargs)
        
        # 1. Architecture Setup
        self.models = models if isinstance(models, dict) else {'main': models}
        for _, model in self.models.items():
            model.to(self.device)
            model.eval() # Strictly inference
            
        # 2. Metrics Setup
        self.metrics_test = metrics_test
        if self.metrics_test:
            self.metrics_test.to(self.device)
            
        # 3. Config
        self.rotations = rotations
        self.current_angle = 0
        
        semantic_logger.info(f"Initialized StabilityPattern with rotations: {rotations}")

    def fit(self, *args, **kwargs):
        raise NotImplementedError("StabilityPattern is Inference-Only. Use .test()")

    def test(self, test_loader, **kwargs):
        """
        Executes the stability protocol.
        """
        # --- BRIDGE: Unwrap Dictionary Loader ---
        if isinstance(test_loader, dict):
            if 'main' in test_loader:
                test_loader = test_loader['main']
            elif test_loader:
                test_loader = next(iter(test_loader.values()))
                debug_logger.warning("Test loader is a dict without 'main'. Using first available key.")
        
        best_ckpt = os.path.join(self.ckpt_dir, "best.pth")
        if os.path.exists(best_ckpt):
            semantic_logger.info(f"[Stability] Loading best weights from {best_ckpt}")
            # Manual load since BasePattern.load_checkpoint expects full state dict structure
            checkpoint = torch.load(best_ckpt, map_location=self.device)
            if 'best_score' in checkpoint:
                self.best_score = checkpoint['best_score']
                semantic_logger.info(f"[Stability] Restored Best Training Score: {self.best_score}")
            if 'models' in checkpoint:
                for k, v in self.models.items():
                    if k in checkpoint['models']:
                        v.load_state_dict(checkpoint['models'][k])
        else:
            semantic_logger.warning("[Stability] No best.pth found. Using provided model state.")
        
        results = {}
        for angle in self.rotations:
            self.current_angle = angle
            
            # Reset metrics for this rotation angle
            if self.metrics_test:
                self.metrics_test.reset()
                
            semantic_logger.info(f"Testing Rotation: {angle}°")
            
            # We use the BasePattern's run_epoch to handle the iteration
            # It calls self.test_step internally
            metrics = self.run_epoch(test_loader, mode="test")
            
            # Key the results by rotation angle
            results[f"rot_{angle}"] = metrics
            
        return results

    def test_step(self, batch):
        x, _ = self._unpack_batch(batch)
        
        # 1. Reference (Clean) - Pass 0 degrees or original
        # Note: StabilityMetrics usually expects (perturbed_pred, clean_pred)
        # We need the model's prediction on the CLEAN image as target? 
        # Or the ground truth? Usually stability is "self-consistency".
        # Assuming StabilityMetrics expects: preds=perturbed_output, target=clean_output
        
        with torch.no_grad():
            ref_out = self.forward_pass(x)
            
        # 2. Perturbed (Rotated)
        if self.current_angle == 0:
            pert_out = ref_out
        else:
            # Rotate input
            x_pert = TF.rotate(x, float(self.current_angle))
            with torch.no_grad():
                pert_out = self.forward_pass(x_pert)
        
        # 3. Update Metric
        if self.metrics_test:
            self.metrics_test.update(preds=pert_out, target=ref_out)
            
        return {}

    def forward_pass(self, x):
        # Reuse logic from SupervisedPattern for robustness
        if 'main' in self.models:
            out = self.models['main'](x)
        else:
            key = next(iter(self.models))
            out = self.models[key](x)
            
        if isinstance(out, dict): return out
        return {'pred': out, 'features': out} # Fallback
    
    def _unpack_batch(self, batch) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if isinstance(batch, dict):
            x = batch.get('image', batch.get('x', batch.get('input')))
            y = batch.get('label', batch.get('y', batch.get('target', batch.get('seg'))))
            if x is None: raise ValueError(f"Batch missing input key. Keys: {batch.keys()}")
            return x, y
        return batch[0], batch[1]
    
    # Required stubs
    def set_mode(self, train: bool): pass
    def training_step(self, batch): pass
    def validation_step(self, batch): pass
    def save_checkpoint(self, filename): pass
    def load_checkpoint(self, path): pass
    def on_train_start(self): pass
    def on_train_end(self): pass
    def save_artifacts(self, stage="test"): pass

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

def stability_pattern_standard_builder(**kwargs) -> StabilityPattern:
    """
    Builder for StabilityPattern.
    """
    # 1. Models
    models = kwargs.pop('models', {})
    if not models:
        raise ValueError("StabilityPattern requires 'models'.")

    # 2. Metrics
    metrics = kwargs.pop('metrics', {})
    # Expecting 'stability_metrics' usually, or just 'test' metrics
    metrics_test = metrics.get('test', metrics.get('main', None))
    if metrics_test is None and metrics:
        debug_logger.warning("No stability metrics are passed to stability pattern. Defaulting to 'test' metric.")
        debug_logger.warning("No stability metrics are passed to stability pattern. Defaulting to 'test' metric.")
        metrics_test = next(iter(metrics.values()))

    # 3. Extract Rotations (Bridge Logic)
    # Check if 'rotations' is in the top level
    rotations = kwargs.pop('rotations', None)
    if metrics_test is None and metrics:
        debug_logger.warning("No rotation angles are passed to stability pattern. Defaulting to [0, 15, 30, 45, 90] angles.")
        debug_logger.warning("No rotation angles are passed to stability pattern. Defaulting to [0, 15, 30, 45, 90] angles.")
        rotations = [0, 15, 30, 45, 90]
    
    # Check if 'rotations' is hidden inside the 'test' phase config (common in our YAML)
    if 'test' in kwargs and isinstance(kwargs['test'], dict):
        test_cfg = kwargs['test']
        if 'rotations' in test_cfg:
            rotations = test_cfg['rotations']
    
    return StabilityPattern(
        models=models,
        metrics_test=metrics_test,
        rotations=rotations,
        **kwargs # Passes all_paths
    )

_INTERNAL_BUILDERS = {
    'stability_pattern_standard': stability_pattern_standard_builder,
    'stability': stability_pattern_standard_builder,
}

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS = {
    "stability_pattern_standard": VariantSpec(
        id="stability_pattern",
        name="stability_pattern_standard",
        label="Stability Pattern",
        description="Rotational robustness evaluation.",
        hyperparams=[],
        components=[]
    ),
}

SPEC = ElementSpec(
    kind=KIND_PATTERN,
    id="stability_pattern",
    label="Stability Pattern",
    description="Inference-only stability analysis.",
    variants=VARIANTS,
    default_variant="stability_pattern_standard",
)

def StabilityPatternFactory(variant_id: str, **kwargs) -> Any:
    if variant_id not in _INTERNAL_BUILDERS:
        # Fallback for generic usage
        return _INTERNAL_BUILDERS['stability_pattern'](**kwargs)
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY = StabilityPatternFactory

def validate_spec() -> None:
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)

def validate_variant_spec(variant_id: str) -> None:
    from ...utils._internal.core import validate_variant_spec
    validate_variant_spec(VARIANTS[variant_id]) 

def get_spec() -> ElementSpec: return SPEC
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: return VARIANTS.get(variant_id)
def get_factory() -> Callable[..., Any]: return FACTORY