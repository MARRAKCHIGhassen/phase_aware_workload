# -*- coding: utf-8 -*-
"""
constants of all the package
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import os
from typing import Final

# Import custom libraries

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# GLOBALS
# ---------------------------------------------------------------------
# (do not modify at runtime)
UNDEFINED: Final[str] = "undefined"

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------
# Logging mode string codes (do not modify at runtime)
LOGGING_MODE_UNDEFINED: Final[str] = UNDEFINED
LOGGING_MODE_DEBUG: Final[str]     = "debug"
LOGGING_MODE_NORMAL: Final[str]    = "normal"
LOGGING_MODE_NOTEBOOK: Final[str]  = "notebook"
LOGGING_MODE_SILENT: Final[str]    = "silent"
# Listing of logging mode string list (for verifications)
LOGGING_MODES: Final[list[str]] = [
    LOGGING_MODE_UNDEFINED,
    LOGGING_MODE_DEBUG,
    LOGGING_MODE_NORMAL,
    LOGGING_MODE_NOTEBOOK,
]

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------
# Execution mode string codes (do not modify at runtime)
# Directory Names
# LOG_DIR_NAME: Final[str]       = "log"
RESULTS_DIR_NAME: Final[str]   = "Results"
RUN_DIR_NAME: Final[str]       = "Runs"
DATA_DIR_NAME: Final[str]  = os.path.join("Datasets", "Data", "Processed")
MODELS_DIR_NAME: Final[str]    = "Models"
PLOTS_DIR_NAME: Final[str]     = "Plots"
TEMPLATES_DIR_NAME: Final[str] = "configs" # <-- Should be set manually
# File Names
LOG_FILE_NAME: Final[str]     = "log"  # prefix; run name appended
RESULTS_FILE_NAME: Final[str] = "final_results.json"
CAMPAIGN_TEMPLATE_FILE_NAME: Final[str] = "TEMPLATE-campaign_NAME_config.yaml"
STUDY_TEMPLATE_FILE_NAME: Final[str]    = "TEMPLATE-study_ID_config.yaml"
EXP_TEMPLATE_FILE_NAME: Final[str]      = "TEMPLATE-exp_xxx_config.yaml"
CAMPAIGN_FILE_NAME: Final[str] = "Compaign.yaml"    # prefix; run name appended
STUDY_FILE_NAME: Final[str]    = "Study.yaml"       # prefix; run name appended
EXP_FILE_NAME: Final[str]      = "Experiment.yaml"  # prefix; run name appended

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# EXECUTION MODES
# ---------------------------------------------------------------------
# Execution mode string codes (do not modify at runtime)
EXEC_MODE_UNDEFINED: Final[str]  = UNDEFINED
EXEC_MODE_CAMPAIGN: Final[str]   = "campaign"
EXEC_MODE_STUDY: Final[str]      = "study"
EXEC_MODE_EXPERIMENT: Final[str] = "experiment"
# Listing of execution mode string list (for verifications)
EXEC_MODES: Final[list[str]] = [
    EXEC_MODE_UNDEFINED,
    EXEC_MODE_CAMPAIGN,
    EXEC_MODE_STUDY,
    EXEC_MODE_EXPERIMENT,
]

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# DISPATCH
# ---------------------------------------------------------------------
# Dispatch string codes (do not modify at runtime)
DISPATCH_UNDEFINED: Final[str] = UNDEFINED
DISPATCH_INTERNAL: Final[str]  = "internal"
DISPATCH_EXTERNAL: Final[str]  = "external"
# Listing of dispatch string list (for verifications)
DISPATCH_MODES: Final[list[str]] = [
    DISPATCH_UNDEFINED,
    DISPATCH_INTERNAL,
    DISPATCH_EXTERNAL,
]

# -------------------------------------------------------------------------------------------------------------------

# ------------------------------------------------
# Core Kinds
# ------------------------------------------------

KIND_MODEL: Final[str]    = "model"
KIND_DATA: Final[str]     = "data"
KIND_OPTIM: Final[str]    = "optimizer"
KIND_LOSS: Final[str]     = "loss"
KIND_METRIC: Final[str]   = "metric"
KIND_PROFILER: Final[str] = "profiler"
KIND_PHASE: Final[str]    = "phase"
KIND_PATTERN: Final[str]  = "pattern"
KIND_PLOT: Final[str]     = "plot"
KIND_CUSTOM: Final[str]   = "custom"

KINDS: Final[list[str]] = [
    KIND_DATA,
    KIND_MODEL,
    KIND_OPTIM,
    KIND_LOSS,
    KIND_METRIC,
    KIND_PATTERN,
    KIND_PLOT,
    KIND_PROFILER,
]

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPLITS
# ---------------------------------------------------------------------
SPLIT_TRAIN: Final[str]     = "train"
SPLIT_VAL: Final[str]       = "val"
SPLIT_TRAIN_VAL: Final[str] = "train/val"
SPLIT_TEST: Final[str]      = "test"
SPLIT_ALL: Final[str]       = "all"

SPLITS: Final[list[str]] = [
    SPLIT_TRAIN,
    SPLIT_VAL,
    SPLIT_TRAIN_VAL,
    SPLIT_TEST,
    SPLIT_ALL,
]

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# PHASES
# ---------------------------------------------------------------------
PHASE_TRAIN: Final[str]     = "train"
PHASE_TRAIN_VAL: Final[str] = "train/val"
PHASE_TEST: Final[str]      = "test"

PHASES: Final[list[str]] = [
    PHASE_TRAIN,
    PHASE_TRAIN_VAL,
    PHASE_TEST,
]

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# CUSTOM: SCATTERING
# ---------------------------------------------------------------------
# SMOOTHING
SCATTERING_SMOOTHING_STANDARD: Final[str] = "standard"
SCATTERING_SMOOTHING_SCALED: Final[str]   = "scaled"
SCATTERING_SMOOTHING: Final[list[str]] = [
    SCATTERING_SMOOTHING_STANDARD,
    SCATTERING_SMOOTHING_SCALED,
]
# OUTPUT TYPE
SCATTERING_OUTPUT_TYPE_ARRAY: Final[str] = "array"
SCATTERING_OUTPUT_TYPE_DICT: Final[str]  = "dict"
SCATTERING_OUTPUT_TYPE: Final[list[str]] = [
    SCATTERING_OUTPUT_TYPE_ARRAY,
    SCATTERING_OUTPUT_TYPE_DICT,
]
# OUTPUT STRUCTURE
SCATTERING_OUTPUT_STRUCTURE_ORDER: Final[str] = "order"
SCATTERING_OUTPUT_STRUCTURE_SCALE: Final[str] = "scale"
SCATTERING_OUTPUT_STRUCTURE: Final[list[str]] = [
    SCATTERING_OUTPUT_STRUCTURE_ORDER,
    SCATTERING_OUTPUT_STRUCTURE_SCALE,
]
# OUTPUT COMPLEX STRUCTURE
SCATTERING_OUTPUT_COMPLEX_STRUCTURE_POLAR: Final[str] = "polar"
SCATTERING_OUTPUT_COMPLEX_STRUCTURE_RAW: Final[str]   = "raw"
SCATTERING_OUTPUT_COMPLEX_STRUCTURE: Final[list[str]] = [
    SCATTERING_OUTPUT_COMPLEX_STRUCTURE_POLAR,
    SCATTERING_OUTPUT_COMPLEX_STRUCTURE_RAW,
]
# INTERPOLATION
INTERPOLATION_BILINIAR: Final[str] = "bilinear"
INTERPOLATION_NEAREST: Final[str]   = "nearest"
INTERPOLATION: Final[list[str]] = [
    INTERPOLATION_BILINIAR,
    INTERPOLATION_NEAREST,
]
# SKIP
SKIP_STANDARD: Final[str] = "standard"
SKIP_MODULUS: Final[str]  = "modulus"
SKIP_COMPLEX_RAW: Final[str]        = SCATTERING_OUTPUT_COMPLEX_STRUCTURE_RAW
SKIP_COMPLEX_MAG_PHASE: Final[str]  = SCATTERING_OUTPUT_COMPLEX_STRUCTURE_POLAR
SKIP: Final[list[str]] = [
    SKIP_STANDARD,
    SKIP_MODULUS,
    SKIP_COMPLEX_RAW,
    SKIP_COMPLEX_MAG_PHASE,
]
# SHUFFLE MODE
SHUFFLE_MODE_ALL: Final[str]       = "all"
SHUFFLE_MODE_PHASE: Final[str]     = "phase"
SHUFFLE_MODE_AMPLITUDE: Final[str] = "amplitude"
SHUFFLE_MODES: Final[list[str]] = [
    SHUFFLE_MODE_ALL,
    SHUFFLE_MODE_PHASE,
    SHUFFLE_MODE_AMPLITUDE,
]


# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# CUSTOM: DATA
# ---------------------------------------------------------------------
# ROTATION TRANSFORM
ROTATION_STRATEGIE_UNIFORM = "uniform"
ROTATION_STRATEGIE_DISCRETE = "discrete"

ROTATION_STRATEGIES: Final[list[str]] = [
    ROTATION_STRATEGIE_UNIFORM,
    ROTATION_STRATEGIE_DISCRETE,
]


# -------------------------------------------------------------------------------------------------------------------
