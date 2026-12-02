# -*- coding: utf-8 -*-
"""
Adam Optimizer Module.
======================

This module provides a wrapper for PyTorch's Adam and AdamW optimizers. 
It facilitates the construction of optimization algorithms with standard 
configurations or specialized L2 weight decay (AdamW) variants, integrated 
into the project's element specification system.
"""

# ---------------------------------------------------------------------
# GLOBAL LIBRARIES
# ---------------------------------------------------------------------

from __future__ import annotations

import logging
from typing import Final, Dict, Optional, Callable, Any, Tuple

import torch.optim as optim

# ---------------------------------------------------------------------
# CUSTOM LIBRARIES
# ---------------------------------------------------------------------

from ...constants import KIND_OPTIM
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

# == AdamOptimizer ==
class AdamOptimizer:
    """
    Adam optimizer wrapper factory.

    This class serves as a configuration container and factory for creating 
    PyTorch Adam or AdamW optimizer instances. The actual optimizer is 
    instantiated and bound to model parameters during the .build() phase.

    Attributes
    ----------
    lr : float
        The learning rate for the optimizer.
    betas : Tuple[float, float]
        Coefficients used for computing running averages of gradient and its square.
    weight_decay : float
        The weight decay (L2 penalty) coefficient.
    """
    
    # ===========

    # -- __init__
    def __init__(
        self,
        adam_lr: float = 0.001,
        adam_betas: Tuple[float, float] = (0.9, 0.999),
        adam_weight_decay: float = 0.0,
        **unused: object,
    ) -> None:
        """
        Initializes the Adam configuration with the specified hyperparameters.

        Parameters
        ----------
        adam_lr : float, optional
            The learning rate. Default is 0.001.
        adam_betas : float, optional
            The first beta coefficient (beta1). Beta2 is fixed at 0.999. Default is 0.9.
        adam_weight_decay : float, optional
            The L2 penalty coefficient. Default is 0.0.
        **unused : object
            Additional arguments captured but not used by the optimizer.
        """
        # ------------------------------------------------

        debug_logger.debug(f"Initializing AdamOptimizer config: lr={adam_lr}, beta1={adam_betas}, weight_decay={adam_weight_decay}")
        
        self.lr = adam_lr
        self.betas = adam_betas  # (beta1, beta2)
        self.weight_decay = adam_weight_decay

    # -- build
    def build(self, model_params: Any) -> Any:
        """
        Instantiates the PyTorch optimizer bound to the provided model parameters.

        This method selects between Adam and AdamW based on the weight decay value.

        Parameters
        ----------
        model_params : Any
            The model parameters (typically model.parameters() or a list of param groups).

        Returns
        -------
        Any
            An instantiated instance of optim.Adam or optim.AdamW.
        """
        # ------------------------------------------------

        # 1. Selection Logic based on Weight Decay
        if self.weight_decay > 0:
            semantic_logger.info(f"Building AdamW optimizer (Weight Decay: {self.weight_decay})")
            debug_logger.debug(f"Instantiating optim.AdamW with lr={self.lr}, betas={self.betas}")
            return optim.AdamW(
                model_params,
                lr=self.lr,
                betas=self.betas,
                weight_decay=self.weight_decay,
            )
        else:
            semantic_logger.info("Building standard Adam optimizer.")
            debug_logger.debug(f"Instantiating optim.Adam with lr={self.lr}, betas={self.betas}")
            return optim.Adam(
                model_params,
                lr=self.lr,
                betas=self.betas,
            )

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- adam_standard_builder
def adam_standard_builder(**kwargs: Any) -> Any:
    """
    Builder function for the standard Adam optimizer variant.

    This builder extracts learning rate and beta parameters from keyword 
    arguments and returns a built Adam instance.

    Parameters
    ----------
    **kwargs : Any
        Hyperparameters including 'adam_lr' and 'adam_betas'. 
        Expected to contain the model parameters for the .build() call.

    Returns
    -------
    Any
        An instantiated PyTorch Adam optimizer.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Resolving standard Adam parameters.")

    # 0. Extract Model Parameters (Crucial Step)
    # builders.py injects the model parameters generator as 'params' in kwargs.
    # We must extract it so we don't pass the dict of strings to the optimizer.
    model_params = kwargs.pop('params', None)
    if model_params is None:
        # Fallback for cases where factory is just being initialized (rare)
        # But generally, we expect params here.
        debug_logger.warning("No 'params' found in builder kwargs. Optimizer might fail if built immediately.")

    # 1. Parameter Extraction: Learning Rate
    adam_lr = kwargs.pop('adam_lr', None)
    if adam_lr is None:
        debug_logger.warning("No 'adam_lr' provided. Falling back to default '0.001'.")
        semantic_logger.warning("No 'adam_lr' provided. Using default '0.001'.")
        adam_lr = 0.001
    if isinstance(adam_lr, str):
        adam_lr = float(adam_lr)
    
    # 2. Parameter Extraction: Betas
    adam_betas = kwargs.pop('adam_betas', None)
    if adam_betas is None:
        debug_logger.warning("No 'adam_betas' provided. Falling back to default '0.9'.")
        semantic_logger.warning("No 'adam_betas' provided. Using default '0.9'.")
        adam_betas = (0.9, 0.999)

    # 3. Factory and Build Execution
    debug_logger.debug(f"Constructing AdamOptimizer with lr={adam_lr}, beta1={adam_betas}")
    optimizer_factory = AdamOptimizer(
        adam_lr=adam_lr,
        adam_betas=adam_betas,
        **kwargs
    )

    # 4. Build
    # Pass the actual model parameters, NOT the kwargs dictionary
    if model_params:
        return optimizer_factory.build(model_params)
    else:
        return optimizer_factory

# -- adam_weight_decay_builder
def adam_weight_decay_builder(**kwargs: Any) -> Any:
    """
    Builder function for the AdamW (weight decay) optimizer variant.

    Extracts learning rate, beta, and weight decay parameters to return 
    a built AdamW instance.

    Parameters
    ----------
    **kwargs : Any
        Hyperparameters including 'adam_lr', 'adam_betas', and 'adam_weight_decay'.
        Expected to contain the model parameters for the .build() call.

    Returns
    -------
    Any
        An instantiated PyTorch AdamW optimizer.

    Raises
    ------
    ValueError
        If 'adam_weight_decay' is passed as a negative value.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Resolving Adam with Weight Decay parameters.")

    # 0. Extract Model Parameters (Crucial Step)
    # builders.py injects the model parameters generator as 'params' in kwargs.
    # We must extract it so we don't pass the dict of strings to the optimizer.
    model_params = kwargs.pop('params', None)
    if model_params is None:
        # Fallback for cases where factory is just being initialized (rare)
        # But generally, we expect params here.
        debug_logger.warning("No 'params' found in builder kwargs. Optimizer might fail if built immediately.")

    # 1. Parameter Extraction: Learning Rate
    adam_lr = kwargs.pop('adam_lr', None)
    if adam_lr is None:
        debug_logger.warning("No 'adam_lr' provided. Falling back to default '0.001'.")
        semantic_logger.warning("No 'adam_lr' provided. Using default '0.001'.")
        adam_lr = 0.001
    if isinstance(adam_lr, str):
        adam_lr = float(adam_lr)
    
    # 2. Parameter Extraction: Betas
    adam_betas = kwargs.pop('adam_betas', None)
    if adam_betas is None:
        debug_logger.warning("No 'adam_betas' provided. Falling back to default '0.9'.")
        semantic_logger.warning("No 'adam_betas' provided. Using default '0.9'.")
        adam_betas = (0.9, 0.999)
    
    # 3. Parameter Extraction: Weight Decay
    adam_weight_decay = kwargs.pop('adam_weight_decay', None)
    if adam_weight_decay is None:
        debug_logger.warning("No 'adam_weight_decay' provided. Falling back to default '0.0'.")
        semantic_logger.warning("No 'adam_weight_decay' provided. Using default '0.0'.")
        adam_weight_decay = 0.0
    elif adam_weight_decay < 0:
        semantic_logger.error(f"Invalid weight decay value: {adam_weight_decay}")
        raise ValueError("AdamOptimizer requires 'adam_weight_decay' to be non-negative.")

    # 4. Factory and Build Execution
    debug_logger.debug(f"Constructing AdamOptimizer (Weight Decay) with lr={adam_lr}, wd={adam_weight_decay}")
    optimizer_factory = AdamOptimizer(
        adam_lr=adam_lr,
        adam_betas=adam_betas,
        adam_weight_decay=adam_weight_decay,
        **kwargs
    )

    # 4. Build
    # Pass the actual model parameters, NOT the kwargs dictionary
    if model_params:
        return optimizer_factory.build(model_params)
    else:
        return optimizer_factory

_INTERNAL_BUILDERS = {
    'adam_standard': adam_standard_builder,
    'adam_weight_decay': adam_weight_decay_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "adam_standard": VariantSpec(
        id="adam",
        name="adam_standard",
        label="Default Adam",
        description="Standard Adam optimizer with default settings",
        hyperparams=[
        ],
        components=None,
    ),
    "adam_weight_decay": VariantSpec(
        id="adam",
        name="adam_weight_decay",
        label="Adam with Weight Decay",
        description="Adam optimizer with L2 weight decay (AdamW)",
        hyperparams=[
        ],
        components=[],
    ),
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_OPTIM,
    id="adam",
    label="Adam",
    description="Adam optimizer with standard and weight decay variants",
    variants=VARIANTS,
    default_variant="adam_standard",
    metadata=None,
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- AdamFactory
def AdamFactory(
        variant_id: str,
        **kwargs: Any
) -> Any:
    """
    Public factory dispatcher for Adam optimizer instantiation.

    Parameters
    ----------
    variant_id : str
        The unique identifier for the variant (e.g., 'adam_standard').
    **kwargs : Any
        Parameters passed to the specific variant builder.

    Returns
    -------
    Any
        The constructed optimizer instance.

    Raises
    ------
    ValueError
        If the variant_id is not found in the registered builders.
    """
    # ------------------------------------------------

    debug_logger.debug(f"Factory dispatching request for variant: {variant_id}")
    
    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Failed to build Adam: Variant '{variant_id}' is unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in AdamOptimizer.")
    
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = AdamFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """
    Validates the global ElementSpec for the Adam optimizer against project rules.
    """
    # ------------------------------------------------
    debug_logger.debug("Validating Adam ElementSpec.")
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
        The identifier of the variant to validate.

    Raises
    ------
    ValueError
        If the variant_id does not exist in the registration dictionary.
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
    """Returns the top-level element specification for Adam."""
    # ------------------------------------------------
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a specific variant of Adam."""
    # ------------------------------------------------
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., Any]: 
    """Returns the optimizer factory function."""
    # ------------------------------------------------
    return FACTORY