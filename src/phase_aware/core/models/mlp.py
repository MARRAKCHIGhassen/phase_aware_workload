# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Simple MLP
==========================================================

This module provides a basic implementation of a Multi-Layer Perceptron (MLP).
It serves as a lightweight model for tabular data or as a baseline component 
within larger supervised learning architectures.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import torch.nn as nn
from typing import Final, Optional, Callable, Any, Dict

# Import custom libraries
from ...constants import KIND_MODEL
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

# == SimpleMLP ==
class SimpleMLP(nn.Module):
    """
    A basic three-layer Multi-Layer Perceptron.

    This class implements a simple feed-forward neural network with one 
    hidden layer and a ReLU activation function.

    Attributes
    ----------
    net : nn.Sequential
        The container holding the linear and activation layers.
    """

    # ===========

    # -- __init__
    def __init__(
        self, 
        in_features: int = 10, 
        hidden_dim: int = 64, 
        out_features: int = 1, 
        **kwargs
    ):
        """
        Initializes the SimpleMLP with specified dimensions.

        Parameters
        ----------
        in_features : int, optional
            The number of input features, by default 10.
        hidden_dim : int, optional
            The dimensionality of the hidden layer, by default 64.
        out_features : int, optional
            The number of output features, by default 1.
        **kwargs : Any
            Additional keyword arguments passed to the parent nn.Module.
        """
        # ------------------------------------------------
        super().__init__()
        
        debug_logger.debug(f"Initializing SimpleMLP: in={in_features}, hidden={hidden_dim}, out={out_features}")
        
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_features)
        )

    # -- forward
    def forward(self, x):
        """
        Performs the forward pass of the model.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor.

        Returns
        -------
        torch.Tensor
            The output of the network.
        """
        # ------------------------------------------------
        return self.net(x)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- mlp_standard_builder
def mlp_standard_builder(**kwargs) -> SimpleMLP:
    """
    Builder function to instantiate a SimpleMLP from generic keyword arguments.

    Parameters
    ----------
    **kwargs : Any
        Dynamic parameters including 'in_features', 'hidden_dim', and 'out_features'.
        Must contain 'params' for compatibility with core builders.

    Returns
    -------
    SimpleMLP
        An instantiated SimpleMLP model.

    Raises
    ------
    ValueError
        If 'params' is missing from the arguments.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Resolving SimpleMLP parameters.")
    
    # 1. Validation of mandatory core parameters
    params = kwargs.get('params')
    if params is None:
        semantic_logger.error("MLP Builder failed: 'params' not found in arguments.")
        raise ValueError("SimpleMLP builder requires 'params' (model parameters) to be passed during build.")

    # 2. Extracting dimensions with fallback logic
    in_features = kwargs.pop('in_features', None)
    if in_features is None:
        debug_logger.warning("Parameter 'in_features' missing. Defaulting to 10.")
        in_features = 10
    
    hidden_dim = kwargs.pop('hidden_dim', None)
    if hidden_dim is None:
        debug_logger.warning("Parameter 'hidden_dim' missing. Defaulting to 64.")
        hidden_dim = 64
    
    out_features = kwargs.pop('out_features', None)
    if out_features is None:
        debug_logger.warning("Parameter 'out_features' missing. Defaulting to 1.")
        out_features = 1 

    debug_logger.debug(f"Resolved SimpleMLP configuration: in={in_features}, hidden={hidden_dim}, out={out_features}")

    return SimpleMLP(
        in_features=in_features,
        hidden_dim=hidden_dim,
        out_features=out_features,
        **kwargs
    )


_INTERNAL_BUILDERS: Final[Dict[str, Callable[..., Any]]] = {
    'mlp_standard': mlp_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Dict[str, VariantSpec]] = {
    "mlp_standard": VariantSpec(
        id="mlp",
        name="mlp_standard",
        label="Default MLP",
        description="Standard configuration for a three-layer Multi-Layer Perceptron.",
        hyperparams=[],
        components=[],
    )
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_MODEL,
    id="mlp",
    label="Simple MLP",
    description="A basic Multi-Layer Perceptron implementation for baseline testing.",
    default_variant="mlp_standard",
    variants=VARIANTS
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- MLPFactory
def MLPFactory(
    variant_id: str,
    **kwargs
) -> Any:
    """
    Public factory for MLP instantiation.

    Parameters
    ----------
    variant_id : str
        The identifier for the MLP variant.
    **kwargs : Any
        Key-value arguments for the builder.

    Returns
    -------
    Any
        The constructed SimpleMLP instance.

    Raises
    ------
    ValueError
        If the variant_id is not registered.
    """
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Factory resolution failed: Variant '{variant_id}' not found.")
        raise ValueError(f"Variant '{variant_id}' not found in MLP registry.")
    
    debug_logger.debug(f"Factory dispatching to builder for variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)

FACTORY: Final[Callable[..., Any]] = MLPFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """Validates the global ElementSpec against core standards."""
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    debug_logger.debug("Validating MLP ElementSpec.")
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(variant_id: str) -> None:
    """
    Validates a specific variant specification.

    Parameters
    ----------
    variant_id : str
        The ID of the variant to validate.

    Raises
    ------
    ValueError
        If the variant_id is missing from the registry.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    
    debug_logger.debug(f"Validating MLP VariantSpec: {variant_id}")
    if variant_id not in VARIANTS.keys():
        semantic_logger.error(f"Validation failed: variant {variant_id} is unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in MLP variants.")
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level element specification."""
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a specific variant."""
    return VARIANTS.get(variant_id)


# -- get_factory
def get_factory() -> Callable[..., Any]: 
    """Returns the model factory."""
    return FACTORY