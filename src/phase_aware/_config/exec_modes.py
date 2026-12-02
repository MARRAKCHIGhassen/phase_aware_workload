# -*- coding: utf-8 -*-
"""
"""

# Importing Global Libraries
from __future__ import annotations

from typing import Dict, Any

# Import custom libraries
from ..constants import (
    EXEC_MODE_UNDEFINED,
    EXEC_MODE_CAMPAIGN,
    EXEC_MODE_STUDY,
    EXEC_MODE_EXPERIMENT,
)

# -------------------------------------------------------------------------------------------------------------------

# -- identify_config_mode
def identify_config_mode(cfg: Dict[str, Any]) -> str:
    """
    Determines the file type based on structural signatures.
    """
    
    # ------------------------------------------------

    meta = cfg.get('meta', {})
    keys = set(cfg.keys())

    # 1. Campaign: (meta, globals, studies) + meta.project
    if {'meta', 'globals', 'studies'}.issubset(keys) and 'project' in meta:
        print('[IDENTIFY CONFIG MODE] | Successfully identified as Campaign.')
        return EXEC_MODE_CAMPAIGN

    # 2. Study: (meta, template, grid) + meta.project + meta.name
    # Note: 'overrides' is required for validation but not for detection per your rules.
    if {'meta', 'template', 'grid'}.issubset(keys) and 'project' in meta and 'name' in meta:
        print('[IDENTIFY CONFIG MODE] | Successfully identified as Study.')
        return EXEC_MODE_STUDY

    # 3. Experiment: (meta, core) + meta.project + meta.study_name + meta.exp_id
    if {'meta', 'core'}.issubset(keys) and 'project' in meta and 'study_name' in meta and 'exp_id' in meta:
        print('[IDENTIFY CONFIG MODE] | Successfully identified as Experiment.')
        return EXEC_MODE_EXPERIMENT

    print('[IDENTIFY CONFIG MODE] | Error: Unknown configuration format.')
    return EXEC_MODE_UNDEFINED

# -------------------------------------------------------------------------------------------------------------------

# -- validate_common_requirements
def validate_common_requirements(cfg: Dict[str, Any], execution_parent: Dict[str, Any], paths_parent: Dict[str, Any]) -> None:
    """
    Validates rules common to all file types:
    - meta.project exists
    - execution.seeds exists
    - paths.root_output exists
    """

    # ------------------------------------------------

    if not cfg.get('meta', {}).get('project'):
        raise ValueError("[VALIDATE COMMUN REQ] | Field 'meta.project' cannot be null.")

    # Validate Execution
    if 'execution' not in execution_parent:
        raise ValueError("[VALIDATE COMMUN REQ] | Missing 'execution' section in the expected hierarchy.")
    if not execution_parent['execution'].get('seeds'):
        raise ValueError("[VALIDATE COMMUN REQ] | Field 'execution.seeds' cannot be null/empty.")

    # Validate Paths
    if 'paths' not in paths_parent:
        raise ValueError("[VALIDATE COMMUN REQ] | Missing 'paths' section in the expected hierarchy.")
    if not paths_parent['paths'].get('root_output'):
        raise ValueError("[VALIDATE COMMUN REQ] | Field 'paths.root_output' cannot be null.")

# -- validate_campaign_structure
def validate_campaign_structure(cfg: Dict[str, Any]) -> None:
    """
    """

    # ------------------------------------------------

    # Campaign: Execution/Paths are under 'globals'
    if 'globals' not in cfg:
        raise ValueError("[VALIDATE CAMPAIGN REQ] | Campaign file must contain 'globals' section.")
    
    validate_common_requirements(cfg, cfg['globals'], cfg['globals'])
    
    if 'studies' not in cfg:
        raise ValueError("[VALIDATE CAMPAIGN REQ] | Campaign file must contain 'studies' section (can be empty list).")

# -- validate_study_structure
def validate_study_structure(cfg: Dict[str, Any]) -> None:
    """
    """

    # ------------------------------------------------

    # Study: Execution/Paths are under 'overrides'
    if not cfg.get('meta', {}).get('name'):
        raise ValueError("[VALIDATE STUDY REQ] | Study file must have 'meta.name'.")
    
    if 'overrides' not in cfg:
        raise ValueError("[VALIDATE STUDY REQ] | Study file must contain 'overrides' section.")
        
    validate_common_requirements(cfg, cfg['overrides'], cfg['overrides'])

    # Check for 'template' key existence (value can be None, but key must exist)
    if 'template' not in cfg:
         raise ValueError("[VALIDATE STUDY REQ] | Study file must contain 'template' section (value can be null).")

    # Check for 'grid' key existence (value can be None, but key must exist)
    if 'grid' not in cfg:
         raise ValueError("[VALIDATE STUDY REQ] | Study file must contain 'grid' section (value can be null).")

# -- validate_experiment_structure
def validate_experiment_structure(cfg: Dict[str, Any]) -> None:
    """
    Validates rules common to all file types:
    - meta.project exists
    - execution.seeds exists
    - paths.root_output exists
    """

    # ------------------------------------------------

    # Experiment: Execution/Paths are at root
    meta = cfg.get('meta', {})
    if not meta.get('study_name') or not meta.get('exp_id'):
        raise ValueError("[VALIDATE EXP REQ] | Experiment file must have 'meta.study_id' and 'meta.exp_id'.")

    validate_common_requirements(cfg, cfg, cfg)

    if 'core' not in cfg:
        raise ValueError("[VALIDATE EXP REQ] | Experiment file must contain 'core' section.")

# -- validate_config_file
def validate_config_file(cfg: Dict[str, Any], ctype: str) -> None:
    """
    """

    # ------------------------------------------------

    # 1. Validate the config file
    try:        
        if ctype == EXEC_MODE_CAMPAIGN:
            validate_campaign_structure(cfg)
            print("[VALIDATE CONFIG STRUCT] | CAMPAIGN structure valid.")
            
        elif ctype == EXEC_MODE_STUDY:
            validate_study_structure(cfg)
            print("[VALIDATE CONFIG STRUCT] | Atomic Experiment structure valid.")

        elif ctype == EXEC_MODE_EXPERIMENT:
            validate_experiment_structure(cfg)
            print("[VALIDATE CONFIG STRUCT] | Atomic Experiment structure valid.")
            
        elif ctype == EXEC_MODE_UNDEFINED:
            print(f"[VALIDATE CONFIG STRUCT] | Error: Incorrect configuration format")
            raise SystemExit(1)
        
    except Exception:
        import traceback
        traceback.print_exc()
        raise SystemExit(1)
    
    print("[VALIDATE CONFIG STRUCT] | Config file validated successfully.")