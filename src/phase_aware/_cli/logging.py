# -*- coding: utf-8 -*-
"""
contains the execution summary. contains one unique function.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import warnings
import argparse

from pprint import pformat
from typing import List, Dict, Any

# Import custom libraries

# -------------------------------------------------------------------------------------------------------------------

# -- log_args_by_group
def log_args_by_group(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """
    Print parsed arguments, grouped by their argument group in argparse.

    Args:
        args: Parsed arguments (from `parser.parse_args()`).
        parser: The ArgumentParser instance.
    """
    for group in parser._action_groups:
        if group.title in ("positional arguments", "optional arguments"):
            continue  # Skip default groups

        print(f"\n{group.title}")
        print("-" * 40)
        for action in group._group_actions:
            arg_name = action.dest
            value = getattr(args, arg_name, "Not provided")
            print(f"{action.option_strings[0]:>20}: {value}")

# -------------------------------------------------------------------------------------------------------------------

# -- log_initial_small_summary
def log_initial_small_summary(payloads: List[Dict[str, Any]]) -> None:
    """
    Log a concise summary before dispatching
    """

    # ------------------------------------------------
    
    # 
    if not payloads:
        print("[INITIAL SMALL SUMMARY] | No experiments to summarize.")
        warnings.warn("No experiments to summarize.")
        return

    # Get elements
    metas = []
    for payload in payloads:
        meta = payload.get("meta")
        if not meta or not isinstance (meta, dict):
            print("[INITIAL SMALL SUMMARY] | No meta information to summarize.")
            warnings.warn("No meta information  to summarize.")
            return
        metas.append(meta)
    project_name = set([meta.get("project_name") for meta in metas])
    if len(project_name) > 1:
        print("[INITIAL SMALL SUMMARY] | Found mixed project names.")
        warnings.warn("Found mixed project names.")
        return
    author = set([meta.get("author") for meta in metas])
    project_description = set([meta.get("project_description") for meta in metas])
    if len(project_description) > 1:
        print("[INITIAL SMALL SUMMARY] | Found mixed project descriptions, considering the first only.")
        warnings.warn("Found mixed project descriptions, considering the first only.")
        return
    study_name = set([meta.get("study_name") for meta in metas])
    if len(study_name) > 1:
        print("[INITIAL SMALL SUMMARY] | Found mixed study names.")
        warnings.warn("Found mixed study names.")
        return

    # Construct return
    print("---------------------------------------------------------")
    print(f"--- CAMPAIGN SUMMARY: {project_name} -------------------")
    print(f"--- Queued experiments: {len(payloads)} ----------------")
    print(f"--- STUDY NAME: {study_name} ---------------------------")
    print(f"--- AUTHOR: {author} -----------------------------------")
    print(f"--- PROJECT DESCRIPTION: {list(project_description)[0]}")

# -- log_summary
def log_summary(payload: Dict[str, Any], logger: logging.Logger) -> None:
    """
    Log a concise summary of the planned experiments. [SHOULD BE IMPROVED TO TAKE INTO CONSIDERATION THE COMPAIGN, STUDY, AND EXPERIMENT]
    Is not used in the case of configuration.
    """

    # ------------------------------------------------

    if logger is None:
        # Fallback to print if no logger is provided
        def log_info(msg: str) -> None:
            print(msg)
    else:
        # Use the provided logger
        def log_info(msg: str) -> None:
            logger.info(msg)
    
    # Log title
    log_info(f"\n{'=' * 80}")
    log_info(f"{payload.get('meta', {}).get('project_name', 'Unknown').center(80)}")
    log_info(f"{'=' * 80}\n")

    # Log meta section
    log_info(f"{'-' * 80}")
    log_info(f"{'META'.center(80)}")
    log_info(f"{'-' * 80}")
    log_info(pformat(payload.get("meta", {}), indent=2, width=80))
    log_info("")

    # Log execution section
    log_info(f"{'-' * 80}")
    log_info(f"{'EXECUTION CONTEXT'.center(80)}")
    log_info(f"{'-' * 80}")
    log_info(pformat(payload.get("execution", {}), indent=2, width=80))
    log_info("")

    # Log paths section
    log_info(f"{'-' * 80}")
    log_info(f"{'PATHS'.center(80)}")
    log_info(f"{'-' * 80}")
    log_info(pformat(payload.get("paths", {}), indent=2, width=80))
    log_info("")

    # Log core section (flexible for any nested structure)
    log_info(f"{'-' * 80}")
    log_info(f"{'CORE COMPOSITION'.center(80)}")
    log_info(f"{'-' * 80}")
    log_info(pformat(payload.get("core", {}), indent=2, width=80))
    log_info("")