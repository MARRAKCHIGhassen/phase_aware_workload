# -*- coding: utf-8 -*-
"""
Profiling Pattern Module.
========================

This module provides the ProfilingPattern, a specialized execution engine 
that bypasses standard training to perform deep static and dynamic analysis 
of the Model and Data components.

It leverages:
1. ModelProfiler: For complexity, latency, and receptive field analysis.
2. DataProfiler: For statistical and spectral dataset analysis.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import os
import json
import torch
import torch.nn as nn

from typing import Dict, Final, Optional, Callable, Any, Tuple, Union

# Import custom libraries
from ._baseline import BasePattern
from ..profilers.model_profiler import ModelProfiler
from ..profilers.data_profiler import DataProfiler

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

# == ProfilingPattern ==
class ProfilingPattern(BasePattern):
    """
    Scientific Auditor for Deep Learning Experiments.

    Unlike standard training patterns, this engine does not optimize parameters.
    Instead, it executes a "Dry Run" analysis to generate quantitative reports
    on the architecture and dataset.

    Capabilities:
    - Model: Params, Latency (ms), VRAM (MB), Receptive Field (px).
    - Data: Mean, Std, Spectral Decay Ratio (Low/High freq energy).
    """
    
    # ===========

    # -- __init__
    def __init__(
        self,
        all_paths: Dict[str, str],
        models: Union[nn.Module, Dict[str, nn.Module]],
        max_epochs: int = 1, # Ignored, but required by signature
        # Profiler Configs
        profiler_input_shape: Tuple[int, ...] = (1, 128, 128),
        profiler_max_samples: int = 2000,
        **kwargs
    ) -> None:
        """
        Initializes the Profiling Engine.
        """
        # We pass max_epochs=1 because we only run the analysis once.
        super().__init__(max_epochs=1, all_paths=all_paths, **kwargs)

        self.models = models if isinstance(models, dict) else {'main': models}
        
        # Initialize the Specialist Tools
        self.model_profiler = ModelProfiler(
            input_shape=profiler_input_shape,
            device=self.device.type
        )
        self.data_profiler = DataProfiler(
            max_samples=profiler_max_samples
        )

    # -----------------------------------------------------------------
    # MAIN EXECUTION (Overrides Fit)
    # -----------------------------------------------------------------
    
    def fit(self, train_loader, val_loader=None, **kwargs):
        """
        Executes the Audit.
        Overrides the standard epoch loop.
        """
        # --- BRIDGE: Unwrap Dictionary Loaders ---
        if isinstance(train_loader, dict):
            train_loader = train_loader.get('main', next(iter(train_loader.values())) if train_loader else None)
        if isinstance(val_loader, dict):
            val_loader = val_loader.get('main', next(iter(val_loader.values())) if val_loader else None)
        # -----------------------------------------

        print("\n=== STARTING SYSTEM PROFILING AUDIT ===")
        semantic_logger.info("Starting System Profiling Audit.")

        results_report = {
            "model_analysis": {},
            "data_analysis": {}
        }

        # -----------------------------
        # 1. DATA AUDIT
        # -----------------------------
        print("\n[AUDIT] Phase 1: Data Profiling...")
        
        if train_loader:
            print(" > Analyzing Training Distribution...")
            train_stats = self.data_profiler.run(train_loader)
            results_report["data_analysis"]["train"] = train_stats
            print(f"   > Mean: {train_stats.get('mean')}")
            print(f"   > Spectral Decay: {train_stats.get('spectral_decay_ratio'):.4f}")

        if val_loader:
            print(" > Analyzing Validation Distribution...")
            val_stats = self.data_profiler.run(val_loader)
            results_report["data_analysis"]["val"] = val_stats

        # -----------------------------
        # 2. MODEL AUDIT
        # -----------------------------
        print("\n[AUDIT] Phase 2: Model Architecture Profiling...")
        
        # [ADD THIS BLOCK] Check for weights to profile trained model
        best_ckpt = os.path.join(self.ckpt_dir, "best.pth")
        if os.path.exists(best_ckpt):
            print(f" > Found trained weights: {best_ckpt}. Loading...")
            checkpoint = torch.load(best_ckpt, map_location=self.device)
            if 'models' in checkpoint:
                for k, v in self.models.items():
                    if k in checkpoint['models']:
                        v.load_state_dict(checkpoint['models'][k])
        else:
            print(" > No trained weights found. Profiling initialized model structure.")
        
        for name, model in self.models.items():
            print(f" > Profiling Model: '{name}'...")
            
            # Ensure model is in eval mode and on device
            model.to(self.device)
            model.eval()
            
            try:
                metrics = self.model_profiler.run(model)
                results_report["model_analysis"][name] = metrics
                
                print(f"   > Params: {metrics.get('total_params'):,}")
                print(f"   > Latency: {metrics.get('latency_ms'):.2f} ms")
                print(f"   > VRAM Peak: {metrics.get('peak_memory_mb'):.2f} MB")
                print(f"   > Receptive Field: ~{metrics.get('receptive_field_approx_px'):.2f} px")
                
            except Exception as e:
                debug_logger.error(f"Failed to profile model '{name}': {e}")
                print(f"   [!] Failed: {e}")

        # -----------------------------
        # 3. REPORTING
        # -----------------------------
        print("\n[AUDIT] Saving Reports...")
        
        # Save JSON
        report_path = os.path.join(self.results_dir, "system_profile_report.json")
        with open(report_path, "w") as f:
            json.dump(results_report, f, indent=4)
            
        print(f" > Report saved to: {report_path}")
        print("=== AUDIT COMPLETE ===\n")
        
        # Update internal best_score so the runner doesn't complain
        self.best_score = 0.0 

    # -----------------------------------------------------------------
    # ABSTRACT METHODS (No-ops for this pattern)
    # -----------------------------------------------------------------
    
    def set_mode(self, train: bool): pass
    def training_step(self, batch): pass
    def validation_step(self, batch): pass
    def test_step(self, batch): pass
    def save_checkpoint(self, filename): pass
    def load_checkpoint(self, path): pass
    def on_train_start(self): pass
    def on_train_end(self): pass
    def save_artifacts(self, stage="test"): pass


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- profiling_pattern_standard_builder
def profiling_pattern_standard_builder(**kwargs) -> ProfilingPattern:
    """
    Builder for the Profiling Pattern.
    Extracts profiler-specific configurations.
    """
    
    # 1. Extract Models (Required)
    models = kwargs.pop('models', {})
    if not models:
        raise ValueError("ProfilingPattern requires 'models' to audit.")

    # 2. Extract paths
    # all_paths = kwargs.pop('all_paths', None)
    # if all_paths is None:
    #     debug_logger.warning("No 'all_paths' provided. Defaulting to execution root.")
    #     all_paths = os.path.abspath(".")
    # if isinstance(all_paths, str):
    #     debug_logger.warning("One single path is provided. Defaulting to execution root for all paths.")
    #     all_paths = {
    #         "root_output": all_paths,
    #         "data": all_paths,
    #         "results": all_paths,
    #         "run": all_paths,
    #         "models": all_paths,
    #         "plots": all_paths,
    #         "logs": all_paths,
            
    #     }
    
    # 3. Extract Profiling Configs (Optional, with defaults)
    # These might come from the 'execution' or 'core' section of YAML
    input_shape = kwargs.pop('input_shape', None)
    if input_shape is None:
        debug_logger.warning("No 'input_shape' provided. Defaulting to (1, 256, 256).")
        semantic_logger.warning("No 'input_shape' provided. Defaulting to (1, 256, 256).")
        input_shape = (1, 256, 256)
    
    if isinstance(input_shape, str):
        debug_logger.debug(f"Evaluating input_shape string: {input_shape}")
        try:
            input_shape = eval(input_shape)
        except Exception as e:
            debug_logger.warning(f"Failed to evaluate input_shape string: {e}. Using fallback.")
            semantic_logger.error(f"Failed to evaluate input_shape string: {e}. Using fallback.")
            input_shape = (1, 256, 256)

    # 4. Device Resolution
    device = kwargs.pop('device', None)
    if device is None:
        debug_logger.warning("No 'device' provided. Defaulting to 'cpu'.")
        semantic_logger.warning("No 'device' provided. Defaulting to 'cpu'.")
        device = 'cpu'

    max_samples = kwargs.pop('max_samples', None)
    if max_samples is None:
        debug_logger.warning("No 'max_samples' provided. Defaulting to 2000.")
        semantic_logger.warning("No 'max_samples' provided. Defaulting to 2000.")
        max_samples = 2000

    # BasePattern requires max_epochs, but we ignore it.
    # We pop it to avoid double passing if it exists.
    _ = kwargs.pop('max_epochs', None)

    return ProfilingPattern(
        models=models,
        profiler_input_shape=input_shape,
        profiler_max_samples=max_samples,
        max_epochs=1,
        **kwargs
    )

_INTERNAL_BUILDERS = {
    'profiling_pattern_standard': profiling_pattern_standard_builder,
    'profiler': profiling_pattern_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "profiling_pattern_standard": VariantSpec(
        id="profiling_pattern",
        name="profiling_pattern_standard",
        label="Standard Profiler",
        description="Audits Model Complexity and Data Statistics.",
        hyperparams=[],
        components=[]
    ),
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_PATTERN,
    id="profiling_pattern",
    label="Profiling Pattern",
    description="Analyzes System Components (Data & Model).",
    variants=VARIANTS,
    default_variant="profiling_pattern_standard",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- ProfilingPatternFactory
def ProfilingPatternFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public Dispatcher.
    """
    if variant_id not in _INTERNAL_BUILDERS:
        # Fallback for generic ID
        if 'profiler' in variant_id:
             return _INTERNAL_BUILDERS['profiling_pattern'](**kwargs)
        raise ValueError(f"Variant '{variant_id}' not found in ProfilingPattern.")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = ProfilingPatternFactory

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