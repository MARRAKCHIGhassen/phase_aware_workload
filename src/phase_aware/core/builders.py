# -*- coding: utf-8 -*-
"""
Core Builders.
Orchestrates the instantiation of the Config dictionary into Python Objects.
"""

# Importing Global Libraries
from __future__ import annotations

import torch.nn as nn
import torch.optim as optim
import copy
from typing import Dict, Any, Optional
from torchmetrics import Metric

import inspect

from phase_aware.constants import SCATTERING_SMOOTHING_SCALED

# Import custom libraries
from .registry import (
    KIND_DATA, KIND_MODEL, KIND_OPTIM, KIND_LOSS, 
    KIND_METRIC, KIND_PROFILER, KIND_PLOT
)
from .registry import is_valid_element, resolve_element_from_variant, get_default_variant
from .factory import get_factory
# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------
ModelMap = Dict[str, nn.Module]
LossMap = Dict[str, nn.Module]
OptimMap = Dict[str, optim.Optimizer]
DataMap = Dict[str, Any] # Datasets/Loaders
MetricMap = Dict[str, Metric] 
PlotMap = Dict[str, Any] 
ProfilerMap = Dict[str, Any] 

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# GENERIC BUILDER
# ---------------------------------------------------------------------------

# -- build_generic
def build_generic(kind: str, cfg: Dict[str, Any], **extra_kwargs) -> Any:
    """
    Generic instantiation logic.
    cfg expects: {'id': 'name', 'params': {...}}
    """
    original_id = cfg.get("id") or cfg.get("type")
    if not original_id:
        raise ValueError(f"Config for {kind} missing 'id' field: {cfg}")

    # 2. Resolve Factory and Variant
    factory_id = original_id
    if not is_valid_element(kind, factory_id):
        # Case: It's a Variant ID (e.g., 'weight_decay_adam')
        # We find the parent Element that owns this variant
        resolved_parent = resolve_element_from_variant(kind, factory_id)
        if resolved_parent:
            factory_id = resolved_parent
    if not original_id:
        raise ValueError(f"Unknown {kind} ID: '{original_id}'. Not an Element or Variant.")

    # 3. Retrieve parameters from the config dict
    params = copy.deepcopy(cfg.get("params", {}))
    params = {k: v for k, v in params.items() if k != "variant_id"}
    print(f"  [BUILDER] > Instantiating {kind.upper()}: '{original_id}'")
    print(f"            > Params: {params}")
    if extra_kwargs:
        print(f"            > Extra : {extra_kwargs}")
    
    # # --- SAFETY CHECK ---
    # # We inspect the builder function (e.g., adam_standard_builder)
    # sig = inspect.signature(factory)
    # valid_params = set(sig.parameters.keys())
    # # Does the builder accept **kwargs?
    # accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    # # Check for typos
    # given_params = set(params.keys())
    # unknown_params = given_params - valid_params - {'variant_id'}
    # if unknown_params and not accepts_kwargs:
    #     # STRICT ERROR: The builder definitely can't take this.
    #     raise ValueError(f"Unknown params {unknown_params} for {kind} '{requested_id}'")
    # elif unknown_params and accepts_kwargs:
    #     # SOFT WARNING: The builder takes kwargs, so this MIGHT be okay, 
    #     # but it's suspicious if it's not a standard param.
    #     print(f"  [WARNING] YAML contains keys not explicitly defined in builder signature: {unknown_params}")
    # # --------------------

    return get_factory(kind, factory_id)(variant_id=original_id, **params, **extra_kwargs)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# GENERIC BUILDER
# ---------------------------------------------------------------------------

# -- build_models
def build_models(models_cfg: Dict[str, Dict]) -> ModelMap:
    built = {}
    for role, cfg in models_cfg.items():
        print(f"  > Building Model [{role}]: {cfg.get('id')}")
        built[role] = build_generic(KIND_MODEL, cfg)
    return built

# -- build_losses
def build_losses(losses_cfg: Dict[str, Dict]) -> LossMap:
    built = {}
    for role, cfg in losses_cfg.items():
        print(f"  > Building Loss [{role}]: {cfg.get('id')}")
        built[role] = build_generic(KIND_LOSS, cfg)
    return built

# -- build_optimizers
def build_optimizers(optim_cfg: Dict[str, Dict], models: ModelMap) -> OptimMap:
    """
    Builds optimizers.
    CRITICAL: Optimizers need model parameters.
    Assumption: optim_cfg key 'main' maps to model role 'main'.
    """
    built = {}
    for role, cfg in optim_cfg.items():
        if role not in models:
            raise ValueError(f"Optimizer role '{role}' has no corresponding model.")
        
        target_model = models[role]
        print(f"  > Building Optimizer [{role}]: {cfg.get('id')} for Model [{role}]")
        print(f"---------- type : {type(target_model)}")
        # Inject 'params' argument for torch.optim
        # build_generic passes **kwargs, so we pass params=...
        built[role] = build_generic(
            KIND_OPTIM, 
            cfg, 
            params=target_model.parameters() # Torch optimizers expect 'params'
        )
    return built

# -- build_data
def build_data(data_cfg: Dict[str, Dict]) -> DataMap:
    built = {}
    for role, cfg in data_cfg.items():
        print(f"  > Building Data [{role}]: {cfg.get('id')}")
        built[role] = build_generic(KIND_DATA, cfg)
    return built

# -- build_metrics
def build_metrics(metrics_cfg: Dict[str, Dict], models: Optional[ModelMap] = None) -> MetricMap:
    """
    Builds metrics. Expected Config: {'train_acc': {'id': 'accuracy'}, ...}
    """
    built = {}
    if not metrics_cfg: return built
    
    for role, cfg in metrics_cfg.items():
        # --- Automatic Filter Injection for ScatteringMetrics ---
        scattering_metric_name = "scattering_metrics_standard"
        metric_role_name = cfg["id"]
        if metric_role_name == scattering_metric_name and models is not None:
            print(f"    [Injecting Filters] Found ScatteringMetrics in '{role}'. Scanning models...")
            
            found_filters = False
            for model_role, model in models.items():
                # We look for the 'encoder.bank' structure common in your PhaseAwareUNet
                if hasattr(model, 'encoder') and hasattr(model.encoder, 'bank'):
                    bank = model.encoder.bank
                    
                    # --- VERIFICATION LOGIC ---
                    # Prepare format: {'psi': (K,M,N), 'phi': (1,M,N)}
                    filters_dict = {
                        'psi': bank.psi,
                        'phi': bank.phi_global,
                        'phi_local': bank.phi_local if bank.smoothing_mode == SCATTERING_SMOOTHING_SCALED else None
                    }
                    
                    # Inject into metric
                    cfg["params"]["filters"] = filters_dict
                    cfg["params"]["J"] = getattr(model, "J", None)
                    cfg["params"]["L"] = getattr(model, "L", None)
                    cfg["params"]["in_channels"] = getattr(model, "in_channels", None)
                    print(f"    [Injecting Filters] Injected filters from '{model_role}' into '{role}'.")
                    found_filters = True
                    break
            
            if not found_filters:
                print(f"    [WARNING] ScatteringMetrics active but no model with 'encoder.bank' found. Frame Error will be skipped.")
        
        
        print(f"  > Building Metric [{role}]: {cfg.get('id')}")
        built[role] = build_generic(KIND_METRIC, cfg)
    return built

# -- build_plots
def build_plots(plots_cfg: Dict[str, Dict]) -> PlotMap:
    built = {}
    if not plots_cfg: return built
    for role, cfg in plots_cfg.items():
        built[role] = build_generic(KIND_PLOT, cfg)
    return built

# -- build_profilers
def build_profilers(prof_cfg: Dict[str, Dict]) -> ProfilerMap:
    built = {}
    if not prof_cfg: return built
    for role, cfg in prof_cfg.items():
        built[role] = build_generic(KIND_PROFILER, cfg)
    return built

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# GENERIC BUILDER
# ---------------------------------------------------------------------------

# -- build_models
def build_core_components(core_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Constructs the entire experiment state from the Atomic Config 'core' block.
    Enforces the dependency order.
    """
    print("[BUILDER] Constructing Core Components...")
    # raise SystemExit(0)
    
    # 1. Data (Independent)
    # print("**********************************")
    # print(f"[BUILDER] Building Data {core_config.get('data', {})}")
    # raise SystemExit(0)
    data = build_data(core_config.get("data", {}))
    
    # 2. Models (Independent)
    models = build_models(core_config.get("models", {}))
    print("---- models : \n")
    print(models)
    
    # 3. Optimizers (Depends on Models)
    optimizers = build_optimizers(core_config.get("optimizer", {}), models)
    
    # 4. Losses (Independent)
    losses = build_losses(core_config.get("loss", {}))
    
    # 5. Pattern (The Engine)
    # The pattern isn't "built" here usually, it's instantiated in run.py 
    # using these components, OR we build it here if it's in the registry.
    # For now, we return the bag of components.

    # Optional Components
    metrics = build_metrics(core_config.get("metrics", {}), models=models)
    plots = build_plots(core_config.get("plots", {}))
    profilers = build_profilers(core_config.get("profilers", {}))
    
    return {
        "data": data,
        "models": models,
        "optimizers": optimizers,
        "losses": losses,
        "pattern_name": core_config.get("pattern"),
        "metrics": metrics,
        "plots": plots,
        "profilers": profilers
    }

