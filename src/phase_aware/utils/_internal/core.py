# -*- coding: utf-8 -*-
"""frame_theo.__args
====================

The meta-data retrieval module for Frame-Theoretic Adaptive Scattering
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass
from typing import Any, NamedTuple, Optional, List, Dict, Tuple
from ...constants import KINDS

# Import custom libraries

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# LOGGERS
# ---------------------------------------------------------------------

debug_logger = logging.getLogger(f"{__name__.split('.')[0]}.debug")
semantic_logger = logging.getLogger(f"{__name__.split('.')[0]}.semantic")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECIFICATIONS
# ---------------------------------------------------------------------

# == HyperparamSpec ==
@dataclass(frozen=True)
class HyperparamSpec:
    """
    Specification of a single user-exposed hyperparameter of an ELEMENT.

    - Attached to VariantSpec (per element variant).
    - Defaults for actual runs are resolved in _config/defaults.py,
      not here (to avoid duplication).
    """
    
    # ===========

    # Identifier / wiring
    name: str                 # Python/config key: "simple_cnn_channels"
    py_type: type             # int, float, bool, str

    # CLI / docs
    cli_flag: str             # "--simple-cnn-channels"
    label: str                # short label, e.g. "Channels"
    description: str          # longer explanation (for docs/catalog)
    help: str                 # short CLI help (can be same as description, or shorter)
    metavar: Optional[str] = None  # cosmetic; None = let argparse infer

    # Value constraints (no effective default here)
    choices: Optional[List[Any]] = None  # allowed values if enum-like
    default: Any = None                  # default value used by help
    required: bool = False               # True => must be set in config/CLI

# == ComponentSpec ==
@dataclass(frozen=True)
class ComponentSpec:
    """
    INTERNAL description of a reusable component (building block),
    not directly referenced in user config.

    Example: custom conv, SE block, data augmentation pipeline.
    """
    
    # ===========

    #
    id: str                     # "custom_conv2d", "se_block"
    label: str                  # "Custom Conv2d", "Squeeze-and-Excitation Block"
    kind: str                   # free text or narrower: "layer", "block", "augment"
    description: str            # what it does, where used

    # Purely for catalog / introspection
    tags: Optional[List[str]] = None

# == VariantSpec ==
@dataclass(frozen=True)
class VariantSpec:
    """
    Variant of an element (e.g. simple_cnn:default, simple_cnn:complex).

    Owns the hyperparameter specs visible to the user for that variant.
    """
    
    # ===========

    #
    id: str                         # "simple_cnn"
    name: Optional[str]             # "default", "complex", or None
    label: str                      # "Default", "Complex with CustomConv"
    description: str                # longer text

    # List of hyperparameters used in this variant (for catalog/docs)
    hyperparams: Optional[List[HyperparamSpec]] = None

    # List of component used in this variant (for catalog/docs)
    components: Optional[List[ComponentSpec]] = None

@dataclass(frozen=True)
class ElementSpec:
    """
    Top-level element specification: model, dataset, optimizer, loss, metric, etc.

    This is what factories, CLI, normalizer and catalog operate on.
    """
    
    # ===========

    #
    kind: str                      # "model", "dataset", "optimizer", ... (found in __kinds__)
    id: str                        # stable machine id, e.g. "simple_cnn"
    label: str                     # "Simple CNN"
    description: str               # longer description

    variants: Optional[Dict[str, VariantSpec]]

    # IMPORTANT: no default values here; default variant is a STRUCTURAL choice,
    # not a numeric hyperparameter default.
    default_variant: Optional[str] = None  # "default", "v2", etc., or None

    # Optional metadata if you have a concrete need
    # (e.g. for validation, tooling, or automatic docs)
    metadata: Optional[Dict[str, Any]] = None

class GridBankOutput(NamedTuple):
    """
    """
    
    # ===========

    #
    psi: Optional[torch.Tensor]         # (Total_Filters, M, N) - None if psi_type is None | (Total_Filters, M, N, D) for 3D (solid harmonics)
    phi_global: Optional[torch.Tensor]  # (1, M, N) - None if phi_type is None | (1, M, N, D) for 3D (solid harmonics)
    phi_local: Optional[torch.Tensor]   # (J, M, N) - None if smoothing is STANDARD | (J, M, N, D) for 3D (solid harmonics)
    indices_map: Optional[torch.Tensor] # (J, 2) - Map of start/end indices per scale
    j_effective: Optional[torch.Tensor] # (J,) - The actual physical scales used (for debugging/orchestration)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# VALIDATORS
# ---------------------------------------------------------------------

# -- validate_hyperparam_spec
def validate_hyperparam_spec(hp: HyperparamSpec) -> None:
    
    # ------------------------------------------------

    # name
    if not hp.name or not isinstance(hp.name, str):
        raise ValueError("HyperparamSpec.name must be a non-empty string")

    # py_type
    if not isinstance(hp.py_type, type):
        raise TypeError(
            f"HyperparamSpec.py_type for {hp.name!r} must be a type, "
            f"got {type(hp.py_type)!r}"
        )

    # cli_flag
    if not hp.cli_flag or not isinstance(hp.cli_flag, str):
        raise ValueError(
            f"HyperparamSpec.cli_flag for {hp.name!r} must be a non-empty string"
        )
    if not hp.cli_flag.startswith("--"):
        raise ValueError(
            f"HyperparamSpec.cli_flag for {hp.name!r} must start with '--', "
            f"got {hp.cli_flag!r}"
        )

    # label / description / help
    if not hp.label:
        raise ValueError(f"HyperparamSpec.label for {hp.name!r} must be non-empty")
    if not hp.description:
        raise ValueError(
            f"HyperparamSpec.description for {hp.name!r} must be non-empty"
        )
    if not hp.help:
        raise ValueError(f"HyperparamSpec.help for {hp.name!r} must be non-empty")

    # metavar: if provided, must be non-empty
    if hp.metavar is not None and not hp.metavar:
        raise ValueError(
            f"HyperparamSpec.metavar for {hp.name!r} cannot be empty string; "
            f"use None instead"
        )

    # choices: must match py_type
    if hp.choices is not None:
        if not isinstance(hp.choices, list) or not hp.choices:
            raise ValueError(
                f"HyperparamSpec.choices for {hp.name!r} must be a non-empty list "
                f"if provided"
            )
        for c in hp.choices:
            if not isinstance(c, hp.py_type):
                raise TypeError(
                    f"Choice {c!r} in HyperparamSpec.choices for {hp.name!r} "
                    f"does not match py_type {hp.py_type!r}"
                )

# -- validate_component_spec
def validate_component_spec(comp: ComponentSpec) -> None:
        
    # ------------------------------------------------

    # 
    if not comp.id or not isinstance(comp.id, str):
        raise ValueError("ComponentSpec.id must be a non-empty string")

    if not comp.label:
        raise ValueError(
            f"ComponentSpec.label for component {comp.id!r} must be non-empty"
        )

    if not comp.kind:
        raise ValueError(
            f"ComponentSpec.kind for component {comp.id!r} must be non-empty"
        )

    if not comp.description:
        raise ValueError(
            f"ComponentSpec.description for component {comp.id!r} must be non-empty"
        )

    if comp.tags is not None:
        if not isinstance(comp.tags, list):
            raise TypeError(
                f"ComponentSpec.tags for {comp.id!r} must be a list of strings"
            )
        for t in comp.tags:
            if not isinstance(t, str):
                raise TypeError(
                    f"Tag {t!r} in ComponentSpec.tags for {comp.id!r} "
                    f"must be a string"
                )

# -- validate_variant_spec
def validate_variant_spec(variant: VariantSpec) -> None:
        
    # ------------------------------------------------

    # 
    # element_id
    if not variant.id or not isinstance(variant.id, str):
        raise ValueError("VariantSpec.element_id must be a non-empty string")

    # name can be None or non-empty string
    if variant.name is not None and not variant.name:
        raise ValueError(
            f"VariantSpec.name for element {variant.id!r} cannot be empty; "
            f"use None or a non-empty string"
        )

    if not variant.label:
        raise ValueError(
            f"VariantSpec.label for element {variant.id!r}, "
            f"variant {variant.name!r} must be non-empty"
        )

    if not variant.description:
        raise ValueError(
            f"VariantSpec.description for element {variant.id!r}, "
            f"variant {variant.name!r} must be non-empty"
        )

    # hyperparams: optional list
    if variant.hyperparams is not None:
        if not isinstance(variant.hyperparams, list):
            raise TypeError(
                f"VariantSpec.hyperparams for element {variant.id!r}, "
                f"variant {variant.name!r} must be a list of HyperparamSpec"
            )

        seen_names: set[str] = set()
        seen_flags: set[str] = set()

        for hp in variant.hyperparams:
            if not isinstance(hp, HyperparamSpec):
                raise TypeError(
                    f"All entries in VariantSpec.hyperparams for element "
                    f"{variant.id!r}, variant {variant.name!r} "
                    f"must be HyperparamSpec instances"
                )
            validate_hyperparam_spec(hp)

            # uniqueness checks within this variant
            if hp.name in seen_names:
                raise ValueError(
                    f"Duplicate hyperparameter name {hp.name!r} in "
                    f"VariantSpec for element {variant.id!r}, "
                    f"variant {variant.name!r}"
                )
            seen_names.add(hp.name)

            if hp.cli_flag in seen_flags:
                raise ValueError(
                    f"Duplicate cli_flag {hp.cli_flag!r} in "
                    f"VariantSpec for element {variant.id!r}, "
                    f"variant {variant.name!r}"
                )
            seen_flags.add(hp.cli_flag)

    # components: optional list
    if variant.components is not None:
        if not isinstance(variant.components, list):
            raise TypeError(
                f"VariantSpec.components for element {variant.id!r}, "
                f"variant {variant.name!r} must be a list of ComponentSpec"
            )

        seen_component_ids: set[str] = set()
        for comp in variant.components:
            if not isinstance(comp, ComponentSpec):
                raise TypeError(
                    f"All entries in VariantSpec.components for element "
                    f"{variant.id!r}, variant {variant.name!r} "
                    f"must be ComponentSpec instances"
                )
            validate_component_spec(comp)

            if comp.id in seen_component_ids:
                raise ValueError(
                    f"Duplicate component id {comp.id!r} in "
                    f"VariantSpec.components for element {variant.id!r}, "
                    f"variant {variant.name!r}"
                )
            seen_component_ids.add(comp.id)

# -- validate_element_spec
def validate_element_spec(elem: ElementSpec) -> None:
        
    # ------------------------------------------------

    # kind
    if elem.kind not in KINDS:
        raise ValueError(
            f"ElementSpec.kind for id {elem.id!r}, "
            f"got {elem.kind!r}"
        )

    # id / label / description
    if not elem.id or not isinstance(elem.id, str):
        raise ValueError("ElementSpec.id must be a non-empty string")

    if not elem.label:
        raise ValueError(
            f"ElementSpec.label for element {elem.id!r} must be non-empty"
        )

    if not elem.description:
        raise ValueError(
            f"ElementSpec.description for element {elem.id!r} must be non-empty"
        )

    # variants
    if not elem.variants:
        raise ValueError(
            f"ElementSpec.variants for element {elem.id!r} must be non-empty"
        )

    if not isinstance(elem.variants, dict):
        raise TypeError(
            f"ElementSpec.variants for element {elem.id!r} must be a dict "
            f"from variant_name -> VariantSpec"
        )

    seen_variant_keys: set[Optional[str]] = set()

    for key, variant in elem.variants.items():
        if key in seen_variant_keys:
            raise ValueError(
                f"Duplicate variant key {key!r} in ElementSpec.variants "
                f"for element {elem.id!r}"
            )
        seen_variant_keys.add(key)

        if not isinstance(variant, VariantSpec):
            raise TypeError(
                f"All values in ElementSpec.variants for element {elem.id!r} "
                f"must be VariantSpec instances"
            )

        # Consistency: variant.element_id must match element.id
        if variant.id != elem.id:
            raise ValueError(
                f"VariantSpec.element_id {variant.id!r} does not match "
                f"ElementSpec.id {elem.id!r}"
            )

        validate_variant_spec(variant)

    # default_variant consistency
    if elem.default_variant is not None:
        if elem.default_variant not in elem.variants:
            raise ValueError(
                f"ElementSpec.default_variant {elem.default_variant!r} for "
                f"element {elem.id!r} is not a key in variants "
                f"(available: {list(elem.variants.keys())!r})"
            )

    # metadata: no strict check unless you have a specific need
    if elem.metadata is not None and not isinstance(elem.metadata, dict):
        raise TypeError(
            f"ElementSpec.metadata for element {elem.id!r} must be a dict if provided"
        )

# -- validate_bank_output
def validate_bank_output(output: GridBankOutput) -> None:
    
    # ------------------------------------------------

    # psi
    if output.psi is not None and not isinstance(output.psi, torch.Tensor):
        raise TypeError(
            f"BankOutput.psi must be a torch.Tensor, "
            f"got {type(output.psi)!r}"
        )

    # phi_global
    if output.phi_global is not None and not isinstance(output.phi_global, torch.Tensor):
        raise TypeError(
            f"BankOutput.phi_global must be a torch.Tensor, "
            f"got {type(output.phi_global)!r}"
        )

    # phi_local
    if output.phi_local is not None and not isinstance(output.phi_local, torch.Tensor):
        raise TypeError(
            f"BankOutput.phi_local must be a torch.Tensor, "
            f"got {type(output.phi_local)!r}"
        )

    # indices_map
    if output.indices_map is not None and not isinstance(output.indices_map, torch.Tensor):
        raise TypeError(
            f"BankOutput.indices_map must be a torch.Tensor, "
            f"got {type(output.indices_map)!r}"
        )

    # j_effective
    if output.j_effective is not None and not isinstance(output.j_effective, torch.Tensor):
        raise TypeError(
            f"BankOutput.j_effective must be a torch.Tensor, "
            f"got {type(output.j_effective)!r}"
        )

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# HELPERS: LOSS 
# ---------------------------------------------------------------------
# (SSIM)

# -- gaussian_window
def gaussian_window(window_size: int, sigma: float) -> torch.Tensor:
    gauss = torch.tensor([
        torch.exp(torch.tensor(-(x - window_size//2)**2 / float(2*sigma**2)))
        for x in range(window_size)
    ])
    return gauss / gauss.sum()

# -- create_window
def create_window(window_size: int, channel: int) -> torch.Tensor:
    _1D_window = gaussian_window(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

# -- ssim_map
def ssim_map(img1, img2, window, window_size, channel):
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2

    C1, C2 = 0.01**2, 0.03**2
    ssim_val = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
    return ssim_val

# (SSIM)
# -- complex_pool_phase
def complex_pool_phase(phase: torch.Tensor, kernel_size=2, stride=2) -> torch.Tensor:
    z = torch.polar(torch.ones_like(phase), phase)
    pool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride)
    z_down = torch.complex(pool(z.real), pool(z.imag))
    return torch.angle(z_down)

# -- angular_distance
def angular_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.abs(torch.polar(torch.ones_like(a), a) - torch.polar(torch.ones_like(b), b))**2


# ---------------------------------------------------------------------
# HELPERS: PROFILER 
# ---------------------------------------------------------------------
# -- compute_gradient_receptive_field
def compute_gradient_receptive_field(model: nn.Module, input_size: Tuple[int, ...], device: torch.device) -> float:
    """
    Estimates Effective Receptive Field (ERF) using gradients.
    1. Pass white image (all ones).
    2. Set gradient of center pixel at output to 1.
    3. Backprop to input.
    4. Count non-zero pixels in input gradient.
    """
    model.eval()
    # Create dummy input requiring grad
    dummy_input = torch.ones((1, *input_size), device=device, requires_grad=True)
    
    # Forward
    try:
        output = model(dummy_input)
        # Handle dict outputs (take 'out' or first element)
        if isinstance(output, dict):
            output = output.get('out', next(iter(output.values())))
        
        # Create grad mask: 1 at center, 0 elsewhere
        grad_mask = torch.zeros_like(output)
        
        # Handle 2D (B, C, H, W) vs 3D (B, C, D, H, W) vs 1D (B, C, L)
        center_indices = [s // 2 for s in output.shape[2:]]
        
        # Dynamic slicing to set center pixel
        # This is a simplified version; for robustness we sum gradients if shape is weird
        if len(center_indices) == 2: # 2D
             grad_mask[:, :, center_indices[0], center_indices[1]] = 1.0
        elif len(center_indices) == 3: # 3D
             grad_mask[:, :, center_indices[0], center_indices[1], center_indices[2]] = 1.0
        else:
             # Fallback: sum all gradients (Global RF check)
             grad_mask.fill_(1.0)

        # Backward
        output.backward(gradient=grad_mask)
        
        # Check input gradient
        if dummy_input.grad is None:
            return 0.0
        grad_map = dummy_input.grad.abs().sum(dim=1).squeeze() # Sum over channels
        non_zero_pixels = (grad_map > 1e-6).sum().item()
        
        # For a square RF, sqrt(area) is the approx diameter
        if len(center_indices) >= 2:
            return np.sqrt(non_zero_pixels)
        return float(non_zero_pixels)
        
    except Exception as e:
        print(f"RF Calculation Warning: {e}")
        return 0.0

# -- count_parameters
def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}