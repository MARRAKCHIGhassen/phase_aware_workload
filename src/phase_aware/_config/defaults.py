# -*- coding: utf-8 -*-
"""frame_theo.__args
====================

The meta-data retrieval module for Frame-Theoretic Adaptive Scattering
"""

# Importing Global Libraries
from __future__ import annotations

import os

from typing import Final, Optional

# Import custom libraries
from ..constants import (
    DISPATCH_INTERNAL,

    LOGGING_MODE_NORMAL,

    RESULTS_DIR_NAME,
    RUN_DIR_NAME,
    DATA_DIR_NAME,
    MODELS_DIR_NAME,
    PLOTS_DIR_NAME,

    TEMPLATES_DIR_NAME,
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# EXECUTION
# ---------------------------------------------------------------------------
# (do not modify at runtime)
DEFAULT_SEED: Final[int] = 42
DEFAULT_NBR_WORKERS: Final[int] = 1
DEFAULT_DISPATCH: str = DISPATCH_INTERNAL
DEFAULT_CUDA: Final[bool] = False
# io (do not modify at runtime)
DEFAULT_SAVE_LOSS: Final[bool] = True
DEFAULT_SAVE_METRICS: Final[bool] = True
DEFAULT_SAVE_CHECKPOINTS: Final[bool] = True
DEFAULT_SAVE_PLOTS: Final[bool] = True
DEFAULT_SAVE_EVERY: Final[int] = 10
DEFAULT_LOG_MODE: Final[str] = LOGGING_MODE_NORMAL
DEFAULT_LOG_INTERVAL: Final[int] = 10
# Execution dict (do not modify at runtime)
DEFAULT_EXECUTION_DICT: Final[dict] = {
    'seeds': [DEFAULT_SEED],
    'num_workers': DEFAULT_NBR_WORKERS,
    "dispatch": DEFAULT_DISPATCH,
    "cuda": DEFAULT_CUDA,
    "save_loss": DEFAULT_SAVE_LOSS,
    "save_metrics": DEFAULT_SAVE_METRICS,
    "save_checkpoints": DEFAULT_SAVE_CHECKPOINTS,
    "save_plots": DEFAULT_SAVE_PLOTS,
    "save_every": DEFAULT_SAVE_EVERY,
    "log_interval": DEFAULT_LOG_INTERVAL,
    "log_mode": DEFAULT_LOG_MODE,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
# (do not modify at runtime; Use a on-fly-dict)
# Concrete Default Paths (General)
DEFAULT_ROOT_PATH: Final[str] = os.path.abspath(os.path.join("..", ".."))
# Seperated paths or not
DEFAULT_SEPERATE_PATHS: Final[bool] = False
# Concrete Default Paths
DEFAULT_DATA_PATH: Final[str] = os.path.join(DEFAULT_ROOT_PATH, DATA_DIR_NAME)
# Not accesible via parsing
DEFAULT_TEMPLATES_DIR_NAME: Final[str] = os.path.join(DEFAULT_ROOT_PATH, TEMPLATES_DIR_NAME)
# Paths dict (do not modify at runtime)
DEFAULT_PATHS_DICT: Final[dict] = {
    "seperate": DEFAULT_SEPERATE_PATHS,
    "root_output": DEFAULT_ROOT_PATH,
    "data": DEFAULT_DATA_PATH,
    "results": os.path.join(DEFAULT_ROOT_PATH, RESULTS_DIR_NAME),
    "run": os.path.join(DEFAULT_ROOT_PATH, RUN_DIR_NAME),
    "models": os.path.join(DEFAULT_ROOT_PATH, MODELS_DIR_NAME),
    "plots": os.path.join(DEFAULT_ROOT_PATH, PLOTS_DIR_NAME),
    "log": os.path.join(DEFAULT_ROOT_PATH, RUN_DIR_NAME)
}
