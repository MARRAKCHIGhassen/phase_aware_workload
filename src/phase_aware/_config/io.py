# -*- coding: utf-8 -*-
"""
"""

# Importing Global Libraries
from __future__ import annotations

import copy
import os

import yaml
import argparse

from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from pprint import pformat

# Import custom libraries
from .defaults import DEFAULT_EXECUTION_DICT, DEFAULT_PATHS_DICT
from ..utils.utils import deep_merge

from ..constants import (
    EXEC_MODE_CAMPAIGN,
    EXEC_MODE_STUDY,
    EXEC_MODE_EXPERIMENT,
)

# -------------------------------------------------------------------------------------------------------------------

# -- get_system_root
def get_system_root(config: Dict[str, Any], file_type: str) -> Optional[Dict[str, Any]]:
    """
    Locates the dictionary containing 'execution' and 'paths' based on file type.
    """
    
    # ------------------------------------------------

    if file_type == EXEC_MODE_CAMPAIGN:
        return config.setdefault('globals', {})
    elif file_type == EXEC_MODE_STUDY:
        return config.setdefault('overrides', {})
    elif file_type == EXEC_MODE_EXPERIMENT:
        return config
    return None

# -------------------------------------------------------------------------------------------------------------------

# -- load_yaml
def load_yaml(path: str) -> Tuple[Dict[str, Any], Path]:
    """
    """

    # ------------------------------------------------

    # 1. Load configuration file
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"[LOAD YAML] | Config file not found: {p}")
    with open(path, 'r') as f:
        config = yaml.safe_load(f) or {}
        print('[LOAD YAML] | Config file loaded successfully.')
    return config, p

# -- save_yaml
def save_yaml(config: Dict, path: Path):
    """
    """

    # ------------------------------------------------

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        yaml.dump(config, f, sort_keys=False)
        print('[SAVE YAML] | Config file saved successfully.')

# -------------------------------------------------------------------------------------------------------------------

# -- fill_missing_defaults
def fill_missing_defaults(config: Dict[str, Any], file_type: str):
    """
    Merges defaults into the specific execution/paths sections.
    """
    
    # ------------------------------------------------

    # 1. Identify Target Section
    print('[FILL MISSING DEFAULTS] | Identifying target section...')
    target_root = get_system_root(config, file_type)
    if target_root is None:
        return

    # 2. Create the defaults dict
    defaults = {
        "execution": DEFAULT_EXECUTION_DICT,
        "paths": DEFAULT_PATHS_DICT,
    }
    print(f"[FILL MISSING DEFAULTS] | Using defaults : {pformat(defaults)}")

    # 2. Merge 'execution'
    print('[FILL MISSING DEFAULTS] | Merging execution...')
    if 'execution' in defaults:
        if 'execution' not in target_root: target_root['execution'] = {}
        print(f"[FILL MISSING DEFAULTS] | Found passed execution values : {pformat(target_root['execution'])}")
        # We want Defaults to fill holes, not overwrite existing.
        # So we merge Existing INTO Defaults, then assign back
        # Or standard: merge Defaults INTO Existing (if using setdefault logic).
        # Standard pattern for "defaults filling holes":
        temp = copy.deepcopy(defaults['execution'])
        target_root['execution'] = deep_merge(temp, target_root['execution']) # Existing overrides defaults
    
    # 3. Merge 'paths'
    print('[FILL MISSING DEFAULTS] | Merging paths...')
    if 'paths' in defaults:
        if 'paths' not in target_root: target_root['paths'] = {}
        print(f"[FILL MISSING DEFAULTS] | Found passed paths values : {pformat(target_root['paths'])}")
        temp = copy.deepcopy(defaults['paths'])
        deep_merge(temp, target_root['paths'])
        target_root['paths'] = temp
    
    print(
        "[FILL MISSING DEFAULTS] | Successfully filled missing defaults.\n"
        f"  > Established execution values: {pformat(target_root['execution'])}\n"
        f"  > Established paths values: {pformat(target_root['paths'])}"
    )

# -------------------------------------------------------------------------------------------------------------------

# -- set_by_path
def set_by_path(target_dict: Dict[str, Any], path: str, value: Any) -> Any:
    """
    Sets a value in a nested dictionary using dot-notation.
    If 'value' is a string, it attempts to infer type using YAML safe_load.
    """
    
    # ------------------------------------------------

    keys = path.split('.')
    current = target_dict
    
    # Traverse to the parent dict
    for i, key in enumerate(keys[:-1]):
        if key not in current:
            current[key] = {}
        current = current[key]
        if not isinstance(current, dict):
            raise TypeError(f"Cannot set '{path}': segment '{keys[i]}' is not a dict.")

    # Type Inference (Robust)
    if isinstance(value, str):
        try:
            # YAML handles '1e-4', 'true', '[1, 2]', etc.
            parsed_value = yaml.safe_load(value)
        except (yaml.YAMLError, ValueError):
            parsed_value = value
    else:
        parsed_value = value

    # Set the value
    current[keys[-1]] = parsed_value
    return parsed_value

# -- inject_cli_args
def inject_cli_args(config: Dict[str, Any], args: argparse.Namespace, file_type: str) -> Dict[str, Any]:
    """
    Merges explicit CLI flags into the config with strict precedence logic.
    """
    
    # ------------------------------------------------

    # 1. Locate the System Section (globals/overrides/root)
    print('[INJECT CLI ARGS] | Locating target section...')
    system_root = get_system_root(config, file_type)
    if not system_root:
        return config

    # Ensure sections exist
    if 'execution' not in system_root: system_root['execution'] = {}
    if 'paths' not in system_root: system_root['paths'] = {}

    # 2. Define the Mapping
    #    Format: 'cli_dest_name': ['section', 'key']
    print('[INJECT CLI ARGS] | Defining mapping...')
    ARG_MAPPING = {
        # -- Paths --
        'root_output': ['paths', 'root_output'],
        'log':         ['paths', 'log'],
        'results':     ['paths', 'results'],
        'run':         ['paths', 'run'],
        'data':        ['paths', 'data'],
        'models':      ['paths', 'models'],
        'plots':       ['paths', 'plots'],

        # -- Execution (Standard) --
        'seeds':        ['execution', 'seeds'],
        'num_workers':  ['execution', 'num_workers'],
        'dispatch':     ['execution', 'dispatch'],
        'run_cuda':     ['execution', 'cuda'],  # Boolean

        # -- Execution (I/O Flags) --
        # MOVED FROM 'io' TO 'execution' AS REQUESTED
        'save_loss':        ['execution', 'save_loss'],        # Boolean
        'save_metrics':     ['execution', 'save_metrics'],     # Boolean
        'save_checkpoints': ['execution', 'save_checkpoints'], # Boolean
        'save_plots':       ['execution', 'save_plots'],       # Boolean
        'save_every':       ['execution', 'save_every'],
        'log_mode':         ['execution', 'log_mode'],
        'log_interval':     ['execution', 'log_interval'],
    }
    # List of boolean flags that act as "Enablers" (Store True)
    # If the user does not type them, we do NOT overwrite the config with False.
    BOOLEAN_FLAGS = {
        'run_cuda', 
        'save_loss', 
        'save_metrics', 
        'save_checkpoints', 
        'save_plots'
    }

    # 2. Loop over the fixed arguments
    print('[INJECT CLI ARGS] | Looping over fixed arguments...')
    for cli_dest, path_list in ARG_MAPPING.items():
        # Check if argument exists in parser namespace
        if not hasattr(args, cli_dest):
            continue

        val = getattr(args, cli_dest)
        section, key = path_list

        # LOGIC A: Boolean Flags (Only inject if True)
        if cli_dest in BOOLEAN_FLAGS:
            if val is True:
                # Ensure section exists
                if section not in system_root:
                    system_root[section] = {}
                system_root[section][key] = True
        
        # LOGIC B: Value Arguments (Only inject if not None)
        elif val is not None:
            # Ensure section exists
            if section not in system_root:
                system_root[section] = {}
            system_root[section][key] = val

    # 4. Handle "Set" Overrides (The final overwrite)
    print('[INJECT CLI ARGS] | Looping over dynamic arguments...')
    if args.set:
        print(f"Applying {len(args.set)} custom overrides...")
        for item in args.set:
            if '=' not in item:
                print(f"[Warning] Invalid set format: {item}")
                continue
                
            key, val = item.split('=', 1)
            
            # Use your helper here!
            # It handles the type inference and deep setting perfectly.
            try:
                set_by_path(config, key, val)
            except TypeError as e:
                print(f"[Error] {e}")

    return config

# -------------------------------------------------------------------------------------------------------------------

# -- uniformize_paths
def uniformize_paths(config: Dict[str, Any], file_type: str, base_dir: Path = Path.cwd()) -> None:
    """
    In-place update of paths to absolute strings.
    """

    # ------------------------------------------------

    # Locate the paths section based on type
    print('[UNIFORMIZE PATHS] | Locating target section...')
    target_root = get_system_root(config, file_type)    
    if not target_root:
        raise ValueError("No root is identified.")
    # Access the 'paths' sub-dictionary
    paths = target_root.get('paths')
    if not paths:
        raise ValueError("No paths section is identified.")

    # Manage seperability of paths
    print('[UNIFORMIZE PATHS] | Managing seperability of paths...')
    if not paths.get('seperate', False):
        print(f"[UNIFORMIZE PATHS] | Seperate set to false. Unifying paths to root_output.")
        for k in paths.keys():
            if k == "seperate" or k == "data": continue
            paths[k] = paths["root_output"]
    else:
        print(
            f"[UNIFORMIZE PATHS] | Managing dependencies: \n"
            f"  > run path redirected to root_output\n"
            f"  > log path redirected to root_output"
        )
        paths["run"] = paths["root_output"]
        paths["log"] = paths["root_output"]
    
    # Uniformizing all paths
    print('[UNIFORMIZE PATHS] | Resolving paths...')
    for key, val in paths.items():
        if not isinstance(val, str) or not val.strip():
            continue    # Skip the seperate information
        
        # If it's already absolute, resolve() keeps it. 
        # If relative, it appends to base_dir (usually cwd).
        # We use os.path.expanduser to handle "~"
        full_path = Path(os.path.expanduser(val))
        if not full_path.is_absolute():
            full_path = Path(os.path.join(base_dir, full_path))
        
        # Update with the string version of the absolute path
        paths[key] = str(full_path.resolve())
    
    print(
        "[UNIFORMIZE PATHS] | Resolved paths to : \n"
        f"  > {pformat(paths)}"
    )

# -------------------------------------------------------------------------------------------------------------------

def resolve_artifact_paths(config: Dict[str, Any], file_type: str):
    """
    Applies the specific logic for 'seperate' paths vs root_output.
    Should be called AFTER uniformize_paths (so everything is absolute).
    """
    
    # ------------------------------------------------

    # 1. Locate the paths section
    print('[RESOLVE ARTIFACT PATHS] | Locating target section...')
    paths_section = get_system_root(config, file_type)
    if not paths_section:
        return
    # Access the 'paths' sub-dictionary
    paths_section = paths_section.get('paths')
    if not paths_section:
        return

    root = paths_section.get('root_output')
    seperate = paths_section.get('seperate', False) # Boolean
    if not root:
        return

    # 2. Iterate over all possible path keys (excluding root and data)
    # defined in your defaults or schema
    print('[RESOLVE ARTIFACT PATHS] | Iterating over all possible path keys...')
    artifact_keys = ['results', 'run', 'models', 'plots', 'log']
    for key in artifact_keys:
        current_val = paths_section.get(key)

        # 1. If Not Null
        if current_val is not None:
            if seperate:
                # "If not null and seperate value is true, we keep it as it is"
                continue
            else:
                # "If not null and seperate value is false... we assign it the value of the root"
                # (Logic Check: Only if different from root, to avoid redundant writes)
                if current_val != root:
                    paths_section[key] = root
        
        # 2. If Null
        else:
            if seperate:
                # "If null and seperate is true, we assign it a subdirectory under root path"
                # Since keys are simple names ('results'), this creates 'root/results'
                paths_section[key] = str(Path(root) / key)
            else:
                # "If null and sepererate is false, we assign it the value of the root"
                paths_section[key] = root
            
