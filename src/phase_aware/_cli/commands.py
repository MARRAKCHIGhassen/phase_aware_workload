# -*- coding: utf-8 -*-
"""
the main high level guiding functions.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import argparse

from typing import Optional

# Import custom libraries
from .._config.io import load_yaml
from .._config.exec_modes import identify_config_mode, validate_config_file
from .._config.io import fill_missing_defaults, inject_cli_args, uniformize_paths, resolve_artifact_paths
from .._config.config import configure
from .._config.launcher import dispatch

from .._cli.logging import log_initial_small_summary

from ..constants import EXEC_MODE_CAMPAIGN, EXEC_MODE_EXPERIMENT, EXEC_MODE_STUDY, EXEC_MODE_UNDEFINED

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# LOGGERS
# ---------------------------------------------------------------------

debug_logger: Optional[logging.Logger] = None
semantic_logger: Optional[logging.Logger] = None

# -------------------------------------------------------------------------------------------------------------------

# -- launch_config
def launch_config(args: argparse.Namespace) -> None:
    """
    Handler for --config (Single generic config run).
    """

    # ------------------------------------------------

    print("Launching configuration mode...")

    # 1. Load configuration file
    print('[CONFIG MODE] | Configuration | Loading configuration file...')
    cfg, _ = load_yaml(args.config)
    
    # 2. Identify configuration mode
    print('[CONFIG MODE] | Configuration | Identifying configuration mode...')
    ctype = identify_config_mode(cfg)
    if ctype == EXEC_MODE_UNDEFINED:
        raise ValueError(f"[CONFIG MODE] | Configuration | Unknown configuration format for file: {args.config}")

    # 3. Validate the file content
    print('[CONFIG MODE] | Configuration | Validate the file content...')
    validate_config_file(cfg, ctype)

    # 4. Fill missing values with defaults
    print('[CONFIG MODE] | Configuration | Filling missing values with defaults...')
    fill_missing_defaults(cfg, ctype)

    # 5. Override configuration using command-line arguments
    print('[CONFIG MODE] | Configuration | Overriding configuration using command-line arguments...')
    inject_cli_args(cfg, args, ctype)

    # 6. Uniformize the paths
    print('[CONFIG MODE] | Configuration | Uniformizing the paths...')
    uniformize_paths(cfg, ctype)

    # # 7. Resolve Artifacts (Collapse to root if seperate=False)
    # print('[CONFIG MODE] | Configuration | Resolving artifact structure...')
    # resolve_artifact_paths(cfg, ctype)

    # 8. Configure
    print('[CONFIG MODE] | Configuration | Configure')
    payloads = configure(cfg, ctype)
    print(payloads)
    
# -- launch_campaign
def launch_campaign(args: argparse.Namespace) -> None:
    """
    Handler for --cmpaign (Full Campaign).
    """

    # ------------------------------------------------

    print("Launching campaign mode...")

    # 1. Load configuration file
    print('[CAMPAIGN MODE] | Configuration | Loading configuration file...')
    cfg, _ = load_yaml(args.campaign)

    # 2. Validate the file content
    print('[CAMPAIGN MODE] | Configuration | Validate the file content...')
    validate_config_file(cfg, EXEC_MODE_CAMPAIGN)

    # 3. Fill missing values with defaults
    print('[CAMPAIGN MODE] | Configuration | Filling missing values with defaults...')
    fill_missing_defaults(cfg, EXEC_MODE_CAMPAIGN)

    # 4. Override configuration using command-line arguments
    print('[CAMPAIGN MODE] | Configuration | Overriding configuration using command-line arguments...')
    inject_cli_args(cfg, args, EXEC_MODE_CAMPAIGN)

    # 5. Uniformize the paths
    print('[CAMPAIGN MODE] | Configuration | Uniformizing the paths...')
    uniformize_paths(cfg, EXEC_MODE_CAMPAIGN)

    # # 6. Resolve Artifacts (Collapse to root if seperate=False)
    # print('[CAMPAIGN MODE] | Configuration | Resolving artifact structure...')
    # resolve_artifact_paths(cfg, EXEC_MODE_CAMPAIGN)

    # 7. Configure
    print('[CAMPAIGN MODE] | Configuration | Configure')
    payloads = configure(cfg, EXEC_MODE_CAMPAIGN)
    print(payloads)

    # 8. Print small summary
    log_initial_small_summary(payloads)

    # 9. Launch based on the execution paradigm
    print('[CAMPAIGN MODE] | Launch | Dispatching...')
    dispatch(payloads, cfg.get('dispatch', "parallel"), cfg.get('globals', {}).get('execution', {}).get('num_workers', 4))

# -- launch_study
def launch_study(args: argparse.Namespace) -> None:
    """
    Handler for --study (Single Study).
    """

    # ------------------------------------------------

    print("Launching study mode...")

    # 1. Load configuration file
    print('[STUDY MODE] | Configuration | Loading configuration file...')
    cfg, _ = load_yaml(args.study)
    
    # 2. Validate the file content
    print('[STUDY MODE] | Configuration | Validate the file content...')
    validate_config_file(cfg, EXEC_MODE_STUDY)

    # 3. Fill missing values with defaults
    print('[STUDY MODE] | Configuration | Filling missing values with defaults...')
    fill_missing_defaults(cfg, EXEC_MODE_STUDY)

    # 4. Override configuration using command-line arguments
    print('[STUDY MODE] | Configuration | Overriding configuration using command-line arguments...')
    inject_cli_args(cfg, args, EXEC_MODE_STUDY)

    # 5. Uniformize the paths
    print('[STUDY MODE] | Configuration | Uniformizing the paths...')
    uniformize_paths(cfg, EXEC_MODE_STUDY)

    # # 6. Resolve Artifacts (Collapse to root if seperate=False)
    # print('[STUDY MODE] | Configuration | Resolving artifact structure...')
    # resolve_artifact_paths(cfg, EXEC_MODE_STUDY)

    # 7. Configure
    print('[STUDY MODE] | Configuration | Configure')
    payloads = configure(cfg, EXEC_MODE_STUDY)
    print(payloads)

    # 8. Print small summary
    log_initial_small_summary(payloads)

    # 9. Launch based on the execution paradigm
    print('[STUDY MODE] | Launch | Dispatching...')
    dispatch(payloads, cfg.get('dispatch', "parallel"), cfg.get('overrides', {}).get('execution', {}).get('num_workers', 4))

# -- launch_exp
def launch_exp(args: argparse.Namespace) -> None:
    """
    Handler for --exp (Atomic Experiment).
    """

    # ------------------------------------------------

    print("Launching experiment mode...")

    # 1. Load configuration file
    print('[EXPERIMENT MODE] | Configuration | Loading configuration file...')
    cfg, _ = load_yaml(args.exp)
    
    # 2. Validate the file content
    print('[EXPERIMENT MODE] | Configuration | Validate the file content...')
    validate_config_file(cfg, EXEC_MODE_EXPERIMENT)

    # 3. Fill missing values with defaults
    print('[EXPERIMENT MODE] | Configuration | Filling missing values with defaults...')
    fill_missing_defaults(cfg, EXEC_MODE_EXPERIMENT)

    # 4. Override configuration using command-line arguments
    print('[EXPERIMENT MODE] | Configuration | Overriding configuration using command-line arguments...')
    inject_cli_args(cfg, args, EXEC_MODE_EXPERIMENT)

    # 5. Uniformize the paths
    print('[EXPERIMENT MODE] | Configuration | Uniformizing the paths...')
    uniformize_paths(cfg, EXEC_MODE_EXPERIMENT)

    # # 6. Resolve Artifacts (Collapse to root if seperate=False)
    # print('[EXPERIMENT MODE] | Configuration | Resolving artifact structure...')
    # resolve_artifact_paths(cfg, EXEC_MODE_EXPERIMENT)

    # 7. Configure
    print('[EXPERIMENT MODE] | Configuration | Configure')
    payloads = configure(cfg, EXEC_MODE_EXPERIMENT)
    print(payloads)

    # 8. Print small summary
    log_initial_small_summary(payloads)

    # 9. Launch based on the execution paradigm
    print('[EXPERIMENT MODE] | Launch | Dispatching...')
    dispatch(payloads, cfg.get('dispatch', "parallel"), cfg.get('execution', {}).get('num_workers', 4))

