# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Efficiency Metrics
===================================================================

This module implements hardware efficiency metrics, aggregating throughput 
and latency profiling into a standard registry. It ensures consistent 
performance monitoring across different execution environments.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging

import torch
from torchmetrics import Metric, MetricCollection
from typing import Dict, Final, Optional, Any, Callable, Union, cast

# Import custom libraries
from .components.throuput_metric import ThroughputMetric
from .components.throuput_metric import SPEC as ThroughputMetricSPEC

from ._baseline import BaseMetric
from ..registry import KIND_METRIC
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

# == EfficiencyMetrics ==
class EfficiencyMetrics(BaseMetric):
    """
    Suite for monitoring model execution performance.

    Aggregates throughput (samples/s) and latency (ms) into a single 
    tracked collection.

    Attributes
    ----------
    collection : MetricCollection
        The internal container for the efficiency tracked metrics.
    """
    
    # ===========

    # -- __init__
    def __init__(self, **unused: Any) -> None:
        """
        Initializes the efficiency suite.
        """
        # ------------------------------------------------
        super().__init__()
        
        semantic_logger.info("Initializing Efficiency metrics suite.")
        self.collection: MetricCollection = MetricCollection({"efficiency": ThroughputMetric()})
        debug_logger.debug("Efficiency MetricCollection established.")

    
    # -- update
    def update(self, batch_size: int, duration_seconds: float, **kwargs) -> None:
        """
        Updates profiling data.

        Parameters
        ----------
        batch_size : int
            Number of samples in the processed batch.
        duration_seconds : float
            Total processing time for the batch.
        """
        # ------------------------------------------------
        if self.collection:
            self.collection["efficiency"].update(batch_size, duration_seconds)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- efficiency_metrics_standard_builder
def efficiency_metrics_standard_builder(**kwargs) -> EfficiencyMetrics:
    """
    Builder function to instantiate EfficiencyMetrics from config.
    """
    # ------------------------------------------------
    semantic_logger.info("Builder: Configuring standard efficiency metrics.")
    return EfficiencyMetrics(**kwargs)


_INTERNAL_BUILDERS = {
    "efficiency_metrics_standard": efficiency_metrics_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "efficiency_metrics_standard": VariantSpec(
        id="efficiency_metrics",
        name="efficiency_metrics_standard",
        label="Standard Performance Tracking",
        description=(
            "Tracks standard execution efficiency metrics including Throughput "
            "(samples per second) and Latency (average batch processing time)."
        ),
        hyperparams=[],
        components=[
            ThroughputMetricSPEC,
        ]
    )
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_METRIC,
    id="efficiency_metrics",
    label="Efficiency Metrics",
    description=(
        "Suite of hardware performance metrics for evaluating model scalability "
        "and inference speed."
    ),
    variants=VARIANTS,
    default_variant="efficiency_metrics_standard"
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- EfficiencyMetricsFactory
def EfficiencyMetricsFactory(
        variant_id: str,
        **kwargs
) -> BaseMetric:
    """
    Public factory dispatcher for efficiency metrics.
    """
    # ------------------------------------------------
    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Efficiency Variant '{variant_id}' is unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in EfficiencyMetrics registry.")
    
    debug_logger.debug(f"Factory dispatching efficiency variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)


FACTORY: Final[Callable[..., BaseMetric]] = EfficiencyMetricsFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """Validates the Efficiency ElementSpec."""
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """Validates a specific efficiency variant."""
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(f"{variant_id} not found in registered Efficiency VARIANTS.")
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level efficiency specification."""
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns a specific variant spec."""
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., BaseMetric]: 
    """Returns the factory dispatcher."""
    return FACTORY