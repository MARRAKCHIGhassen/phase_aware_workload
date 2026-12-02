# -*- coding: utf-8 -*-
"""
Role identifiers and structural role specifications for :mod:`cloud_launcher`.

This module centralizes the definition of semantic roles used throughout the
configuration and normalization layers of the framework. Roles are grouped
into families (datasets, models, optimizers, losses, metrics, patterns, plots)
and each role is described by a :class:`RoleSpec` instance. These specifications
are consumed by configuration normalizers and validators to enforce basic
constraints such as role uniqueness and allowed multiplicities.

Role families
-------------
The following role families are defined:

- Dataset roles (category ``DATA``):
  - ``data_main``: Main dataset used for training and evaluation in simple
    setups.
  - ``data_source`` / ``data_target``: Source and target datasets for
    domain adaptation or multi-domain settings.
  - ``data_reference``: Auxiliary or reference dataset (e.g. for statistics
    computation or external validation).

- Model roles (category ``MODEL``):
  - ``model_main``: Primary model whose performance is reported.
  - ``model_teacher`` / ``model_student``: Teacher and student models for
    distillation patterns.
  - ``model_encoder`` / ``model_decoder`` / ``model_classifier``: Components
    that are treated as standalone models (e.g. encoder, decoder, classifier).
  - ``model_discriminator``: Discriminator model in adversarial setups.
  - ``model_aux1`` / ``model_aux2``: Auxiliary models such as priors, critics
    or extra heads.

- Optimizer roles (category ``OPT``):
  - ``opt_main``: Main optimizer associated with the primary model or joint
    parameter set.
  - ``opt_discrimination`` / ``opt_forward``: Optimizers used in adversarial
    patterns (e.g. for discriminator and generator/forward steps).
  - ``opt_aux1`` / ``opt_aux2``: Optional auxiliary optimizers for separate
    modules.

- Loss roles (category ``LOSS``):
  - ``loss_main``: Primary task loss (e.g. cross-entropy, Dice).
  - ``loss_discrimination`` / ``loss_forward``: Losses used in adversarial
    patterns.
  - ``loss_aux1`` / ``loss_aux2``: Auxiliary or regularization losses.

- Metric roles (category ``METRIC``):
  - ``metric_main``: Primary reporting metric (e.g. accuracy, Dice).
  - ``metric_aux1`` / ``metric_aux2``: Secondary metrics (e.g. precision,
    recall).

- Pattern roles (category ``PATTERN``):
  - ``pattern_typical``: Typical or standard training/evaluation regime.
  - ``pattern_adversarial``: Adversarial training regime.

- Plot roles (category ``PLOT``):
  - ``plot_main``: Main set of plots to generate for reporting and analysis.

Each role is declared as a string constant (e.g. ``MODEL_ROLE_MAIN``) and
registered in a family-specific mapping (e.g. ``MODEL_ROLES``) so that
normalization and validation code can look up structural information.

RoleSpec and aggregate mappings
-------------------------------
The :class:`RoleSpec` dataclass describes a single role within a family:

- ``id``: Canonical role identifier (such as ``"model_main"``).
- ``label``: Human-readable label used in help messages or SETTINGS summaries.
- ``category``: High-level family identifier (e.g. ``"DATA"``, ``"MODEL"``).
- ``multiple_allowed``: Whether multiple objects with this role are allowed
  in a configuration. In most cases this is ``False`` and uniqueness is
  enforced by normalization or validation logic.

For convenience, the role specifications are aggregated into:

- ``ROLES_BY_CATEGORY``: Dict mapping semantic category names
  (``"dataset"``, ``"model"``, ``"optimizer"``, ``"loss"``, ``"metric"``,
  ``"pattern"``, ``"plot"``) to per-role mappings of ``role_id -> RoleSpec``.
- :func:`get_all_role_specs`: Returns a flat mapping of all ``role_id`` values
  to their corresponding :class:`RoleSpec`. This helper checks for duplicate
  role identifiers across families and raises a :class:`RuntimeError` if a
  collision is detected.
- :func:`get_role_specs_by_category`: Returns the ``ROLES_BY_CATEGORY`` mapping
  to callers that need to inspect roles per family.
- :func:`get_roles_grouped_by_category_and_multiplicity`: Groups roles by
  semantic category and by the ``multiple_allowed`` flag to support validation
  logic that distinguishes single-slot and multi-slot roles.

The documentation style and level of detail follow the recommendations from
PEP 257 (\"Docstring Conventions\") for module and function docstrings.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging

from dataclasses import dataclass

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

# == RoleSpec ==
@dataclass(frozen=True)
class RoleSpec:
    """
    Structural description of a role within a given semantic family.

    Attributes
    ----------
    id:
        Canonical role identifier (e.g. "model_main").
    label:
        Human-readable label used in help/SETTINGS summaries.
    category:
        Semantic family: "dataset", "model", "optimizer", "loss",
        "metric", "pattern", "phase", "plot".
    multiple_allowed:
        Whether multiple elements with this role are allowed; in most
        cases this is False and uniqueness is enforced at normalization
        or validation time.
    """
    
    # ===========

    #
    id: str
    label: str
    kind: str
    multiple_allowed: bool = False

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# VALIDATORS
# ---------------------------------------------------------------------

# -- validate_role_spec
def validate_role_spec(role: RoleSpec) -> None:
    
    # ------------------------------------------------

    # id
    if not role.id or not isinstance(role.id, str):
        raise ValueError("RoleSpec.id must be a non-empty string")

    # label
    if not role.label:
        raise ValueError(f"RoleSpec.label for role {role.id!r} must be non-empty")

    # kind
    if not role.kind:
        raise ValueError(f"RoleSpec.kind for role {role.id!r} must be non-empty")

    # multiple_allowed
    if not isinstance(role.multiple_allowed, bool):
        raise TypeError(
            f"RoleSpec.multiple_allowed for role {role.id!r} must be a boolean, "
            f"got {type(role.multiple_allowed)!r}"
        )
