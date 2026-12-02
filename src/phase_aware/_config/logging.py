# -*- coding: utf-8 -*-
"""
Logging configuration helpers.

This snippet focuses on normalizing a user-provided log mode string
into the internal mode constant used by the logging system.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import datetime
import logging
import os
from pathlib import Path
import sys

from typing import Optional

# Import custom libraries
from ..constants import LOGGING_MODE_NORMAL, LOGGING_MODE_DEBUG, LOGGING_MODES
from .._config.defaults import DEFAULT_PATHS_DICT
from ..constants import LOG_FILE_NAME

# -------------------------------------------------------------------------------------------------------------------

# -- configure_logging
def configure_logging(
    mode: str = LOGGING_MODE_NORMAL,
    user_log_path: Optional[str] = None,
) -> None:
    """
    Configure project-wide logging for the Frame‑Theoretic Adaptive Scattering package.

    This function centralizes all logging policy for the package. It configures
    two named loggers:

    - ``frame_theo.debug``: internal debug logger, intended for development.
    - ``frame_theo.semantic``: user-facing semantic logger, intended for
      high-level events (e.g. training progress).

    Parameters
    ----------
    mode : str or int, optional
        Logging mode. Can be passed either as a string identifier
        (e.g. ``"debug"``, ``"normal"``, ``"notebook"``) or as the
        corresponding integer code defined in :mod:`_constants.log_constants`.
        The valid modes are:

        - ``"debug"`` / MODE_DEBUG:
            - very verbose logging,
            - both debug and semantic messages are sent to
              ``logs/debug.log`` and to stdout.
        - ``"normal"`` / MODE_NORMAL:
            - semantic logs go to stdout,
            - optionally also to ``user_log_path`` if provided,
            - debug logging is effectively disabled.
        - ``"notebook"`` / MODE_NOTEBOOK:
            - same behavior as ``"normal"``, but configured in a
              Jupyter-friendly way: handlers are cleared before reconfiguring
              to avoid duplicate messages when cells are re-run.

        Any other value (string or int) is rejected by
        :func:`verify_log_mode` and results in a :class:`ValueError`.

    user_log_path : str or None, optional
        Path to an additional log file for semantic logs. If provided, a
        per-run file handler is attached to the semantic logger so that
        high-level events (e.g. training progress) are recorded both to
        stdout and to this file. The parent directory is created if it does
        not exist. If ``None`` (default), semantic logs are only sent to
        stdout.

    verbose : bool, optional
        Controls the minimum level of messages emitted to stdout in non-debug
        modes. If ``True`` (default), semantic messages are logged at level
        ``INFO`` and above. If ``False``, only warnings and errors are sent
        to stdout (semantic file logging, if configured, still records at
        ``INFO``).

    Notes
    -----
    - This function should typically be called **once** at the start of a
      script or notebook, before other modules obtain loggers via
      ``logging.getLogger("frame_theo.semantic")``.
    - The function **mutates global logging state** (handlers, levels) for
      the two named loggers; it does not return logger objects. Library code
      should always acquire loggers by name rather than calling this
      function directly.
    - In debug mode, both semantic and debug loggers share the same handlers
      so that all messages are collected into a single debug log file and
      mirrored to stdout.
    """
    
    # ------------------------------------------------

    # Ensure mode is correct
    if mode not in LOGGING_MODES:
        output = (
            "[LOGGING CONFIGURATION] | Invalid logging mode\n"
            "{} dictionary : {}\n"
            "Passed value : {}\n"
            "Invalid passed {} value\n".format("logging mode", LOGGING_MODES, mode, type(mode))
        )
        print(output)
        raise ValueError(output)

    # Ensure log dir exists if any file handler will be used
    if user_log_path is None:
        usable_path = Path(
                os.path.abspath(
                os.path.join(DEFAULT_PATHS_DICT["log"], LOG_FILE_NAME + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".log")
            )
        )
    else:
        usable_path = Path(user_log_path)
    
    # print(f'************ LOIGGING {user_log_path}')
    # raise SystemExit(1)

    # Base formatters
    debug_fmt = (
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(module)s.%(funcName)s:%(lineno)d | %(message)s"
    )
    semantic_fmt = "%(asctime)s | %(levelname)s | %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"

    debug_formatter = logging.Formatter(debug_fmt, datefmt=date_fmt)
    semantic_formatter = logging.Formatter(semantic_fmt, datefmt=date_fmt)

    # Get the package name 
    if __package__ is None:
        print("[LOGGING CONFIGURATION] | This module is not part of a package.")
        raise ValueError("[LOGGING CONFIGURATION] | This module is not part of a package.")
    if not __name__.startswith(__package__ + '.'):
        # Handle cases where __name__ is not a submodule (e.g., "__main__")
        package_name = __name__.split('.')[0]
    package_name = __package__.split('.')[0]

    # Get loggers
    debug_logger = logging.getLogger(f"{package_name}.debug")
    semantic_logger = logging.getLogger(f"{package_name}.semantic")

    # Jupyter-safe: always clear handlers before reconfiguring
    debug_logger.handlers.clear()
    semantic_logger.handlers.clear()

    debug_logger.propagate = False
    semantic_logger.propagate = False

    # --- MODE: DEBUG ---
    if mode == "debug" or mode == LOGGING_MODE_DEBUG:
        debug_logger.setLevel(logging.DEBUG)
        semantic_logger.setLevel(logging.DEBUG)  # semantic also goes to debug file/stdout

        debug_file_handler = logging.FileHandler(
            usable_path, mode="a", encoding="utf-8"
        )
        debug_file_handler.setFormatter(debug_formatter)
        debug_file_handler.setLevel(logging.DEBUG)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(debug_formatter)
        console_handler.setLevel(logging.DEBUG)

        debug_logger.addHandler(debug_file_handler)
        debug_logger.addHandler(console_handler)

        # semantic uses same handlers (or you can give it its own)
        semantic_logger.addHandler(debug_file_handler)
        semantic_logger.addHandler(console_handler)

        return

    # --- MODE: NORMAL / NOTEBOOK ---
    # Debug logger off (or high threshold)
    debug_logger.setLevel(logging.WARNING)

    # Semantic logger active at INFO by default
    semantic_logger.setLevel(logging.INFO)

    # Console for semantic
    semantic_console = logging.StreamHandler(sys.stdout)
    semantic_console.setFormatter(semantic_formatter)
    semantic_console.setLevel(semantic_logger.level)
    semantic_logger.addHandler(semantic_console)

    # Optional per-run semantic file
    if user_log_path is not None:
        semantic_file = logging.FileHandler(usable_path, mode="a", encoding="utf-8")
        semantic_file.setFormatter(semantic_formatter)
        semantic_file.setLevel(logging.INFO)
        semantic_logger.addHandler(semantic_file)
