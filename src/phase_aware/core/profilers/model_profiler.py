# -*- coding: utf-8 -*-
"""
Model Profiler Module.
=====================

This module provides the ModelProfiler class and associated builders for 
analyzing model architectural complexity, receptive field size, and runtime 
efficiency metrics such as latency and peak memory consumption.
"""

# ---------------------------------------------------------------------
# GLOBAL LIBRARIES
# ---------------------------------------------------------------------

from __future__ import annotations

import logging
from typing import Dict, Final, Optional, Callable, Any, Tuple

import torch
import torch.nn as nn

from thop import profile as thop_profile

# ---------------------------------------------------------------------
# CUSTOM LIBRARIES
# ---------------------------------------------------------------------

from ..registry import KIND_PROFILER
from ...utils._internal.core import ElementSpec, VariantSpec
from ...utils._internal.core import count_parameters, compute_gradient_receptive_field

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

# == ModelProfiler ==
class ModelProfiler:
    """
    Scientific Ruler for Models.

    This class provides a comprehensive suite of tools to measure a model's 
    static complexity (parameters) and dynamic performance (latency, memory, 
    and activation statistics).

    Attributes
    ----------
    input_shape : Tuple[int, ...]
        The shape of the input tensor (e.g., (C, H, W)) for profiling.
    model : nn.Module
        The PyTorch model instance to be profiled.
    device : torch.device
        The computation device (CUDA or CPU) where profiling is executed.
    """
    
    # ===========

    # -- __init__
    def __init__(
        self,
        input_shape: Tuple[int, ...],
        device: str = "cuda",
        **unused: object
    ) -> None:
        """
        Initializes the ModelProfiler with a model and target hardware settings.

        Parameters
        ----------
        model : nn.Module
            The model to analyze.
        input_shape : Tuple[int, ...]
            The expected input dimensions excluding the batch size.
        device : str, optional
            The target device string. Defaults to "cuda".
        **unused : object
            Additional arguments ignored by the profiler.
        """
        # ------------------------------------------------

        debug_logger.debug(f"Initializing ModelProfiler with input_shape={input_shape} on device={device}")
        
        self.input_shape = input_shape
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        if device == "cuda" and not torch.cuda.is_available():
            debug_logger.warning("CUDA requested but not available. Falling back to CPU.")
    
    # -- run
    def run(self, model: nn.Module,) -> Dict[str, Any]:
        """
        Executes the full profiling suite including static and dynamic analysis.

        The execution sequence involves:
        1. Static parameter counting.
        2. Receptive field estimation via gradient backpropagation.
        3. Latency measurement over 50 iterations with GPU synchronization.
        4. Peak memory tracking.
        5. Bottleneck activation sparsity analysis.

        Returns
        -------
        Dict[str, Any]
            A dictionary containing metrics: 'total_params', 'receptive_field_approx_px',
            'latency_ms', 'peak_memory_mb', 'activation_sparsity', and 'bottleneck_shape'.
        """
        # ------------------------------------------------

        semantic_logger.info("Starting full model profiling suite.")
        model = model.to(self.device)
        results = {}

        # 1. Static Complexity Analysis
        debug_logger.debug("Running static complexity analysis (parameter count).")
        params = count_parameters(model)
        results.update(params)

        # 2. Receptive Field Estimation
        debug_logger.debug("Computing gradient-based receptive field estimation.")
        rf = compute_gradient_receptive_field(model, self.input_shape, self.device)
        results["receptive_field_approx_px"] = rf

        # 3. Dynamic Performance Benchmark
        debug_logger.debug(f"Initializing dynamic performance loops for device: {self.device}")
        dummy = torch.randn((1, *self.input_shape), device=self.device)
        
        # Warmup phase
        debug_logger.debug("Executing 5 warmup iterations.")
        for _ in range(5): 
            _ = model(dummy)
        
        # Latency measurement
        debug_logger.debug("Beginning 50-run latency measurement loop.")
        torch.cuda.reset_peak_memory_stats(self.device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record(torch.cuda.current_stream())
        with torch.no_grad():
            for _ in range(50): 
                _ = model(dummy)
        end_event.record(torch.cuda.current_stream())
        torch.cuda.synchronize()

        total_time_ms = start_event.elapsed_time(end_event)
        results["latency_ms"] = total_time_ms / 50.0
        
        # Memory tracking
        mem_bytes = torch.cuda.max_memory_allocated(self.device)
        results["peak_memory_mb"] = mem_bytes / (1024 ** 2)
        debug_logger.debug(f"Dynamic metrics recorded: {results['latency_ms']:.2f}ms, {results['peak_memory_mb']:.2f}MB")

        # GFLOPS
        _ = thop_profile(model, inputs=(dummy, ), verbose=False)
        macs = _[0]
        results["gflops"] = macs / 1e9

        # 4. Sparsity and Activation Analysis
        debug_logger.debug("Performing single-pass activation sparsity analysis.")
        with torch.no_grad():
            out = model(dummy)
            if isinstance(out, dict): 
                out = next(iter(out.values()))
            
            zero_acts = (out.abs() < 1e-6).float().mean().item()
            results["activation_sparsity"] = zero_acts
            results["bottleneck_shape"] = list(out.shape)

        semantic_logger.info("Model profiling suite completed successfully.")
        return results

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- model_profiler_standard_builder
def model_profiler_standard_builder(**kwargs) -> ModelProfiler:
    """
    Constructs a standard ModelProfiler by resolving configuration parameters.

    Parameters
    ----------
    **kwargs : Any
        Key-value pairs for configuration:
        - input_shape (Tuple or str): The shape of the test tensor.
        - device (str): The target hardware device.

    Returns
    -------
    ModelProfiler
        An instantiated standard profiler.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Resolving Standard Model Profiler parameters.")
    
    # 1. Input Shape Resolution
    input_shape = kwargs.pop('input_shape', None)
    if input_shape is None:
        debug_logger.warning("No 'input_shape' provided. Defaulting to (1, 256, 256).")
        input_shape = (1, 256, 256)
    
    if isinstance(input_shape, str):
        debug_logger.debug(f"Evaluating input_shape string: {input_shape}")
        try:
            input_shape = eval(input_shape)
        except Exception as e:
            debug_logger.error(f"Failed to evaluate input_shape string: {e}. Using fallback.")
            input_shape = (1, 256, 256)

    # 2. Device Resolution
    device = kwargs.pop('device', None)
    if device is None:
        debug_logger.warning("No 'device' provided. Defaulting to 'cuda'.")
        device = 'cuda'

    raise SystemExit(1)
    semantic_logger.info("Initializing ModelProfiler instance.")
    return ModelProfiler(
        input_shape=input_shape,
        device=device,
        **kwargs
    )

_INTERNAL_BUILDERS = {
    'model_profiler_standard': model_profiler_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "model_profiler_standard": VariantSpec(
        id="model_profiler",
        name="model_profiler_standard",
        label="Standard Profiler",
        description="Measures Params, FLOPs proxy, Latency, and Receptive Field.",
        hyperparams=[],
        components=[]
    ),
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_PROFILER,
    id="model_profiler",
    label="Model Profiler",
    description="Analyzes architectural complexity and runtime cost.",
    variants=VARIANTS,
    default_variant="model_profiler_standard",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- ModelProfilerFactory
def ModelProfilerFactory(
        variant_id: str,
        **kwargs
) -> Any:
    """
    Public factory for Model Profiler instantiation.

    Parameters
    ----------
    variant_id : str
        The specific profiler variant to construct.
    **kwargs : Any
        Arguments passed to the internal builder.

    Returns
    -------
    Any
        The constructed ModelProfiler instance.

    Raises
    ------
    ValueError
        If the variant_id is not registered.
    """
    # ------------------------------------------------

    debug_logger.debug(f"Factory dispatching variant: {variant_id}")
    
    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Failed to build Profiler: Variant '{variant_id}' unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in ModelProfiler builders.")
    
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = ModelProfilerFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the ElementSpec for the Model Profiler against project core rules.
    """
    # ------------------------------------------------
    debug_logger.debug("Validating Model Profiler ElementSpec.")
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