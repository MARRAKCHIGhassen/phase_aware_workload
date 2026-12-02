# -*- coding: utf-8 -*-
"""
"""

# Importing Global Libraries
from __future__ import annotations

import copy
import itertools
import os

from pathlib import Path
from typing import Dict, Any, List
from pprint import pformat

# Import custom libraries
from .io import save_yaml, set_by_path
from ..utils.utils import ensure_path_suffix
from ..constants import CAMPAIGN_FILE_NAME, EXP_FILE_NAME, STUDY_FILE_NAME
from ..constants import EXEC_MODE_CAMPAIGN, EXEC_MODE_STUDY, EXEC_MODE_EXPERIMENT

# -------------------------------------------------------------------------------------------------------------------

# -- expand_grid
def expand_grid(study: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Combines the 'template' with every combination defined in 'grid'.
    Returns a list of complete, atomic run configurations.
    Always called when the full study template is given (not the study as part of campaign)
    """
    
    # ------------------------------------------------

    # 1. Extract important information
    print("[EXPAND GRID] | Extracting information...")
    template = study.get("template", {})
    grid = study.get("grid", {})    
    # If no grid, return the template as a single experiment
    if not grid:
        return [
            {
                "exp_id": "000",
                "core": copy.deepcopy(template),
                "grid_params": {}
            }
        ]
    
    # 2. Create the combinations
    #   Extract keys and list-values
    #       grid = {"optimizer.lr": [0.1, 0.01], "models.main.dropout": [0.0, 0.5]}
    print("[EXPAND GRID] | Creating combinations...")
    keys = list(grid.keys())
    values = list(grid.values())
    #   Cartesian Product
    #       combinations = [(0.1, 0.0), (0.1, 0.5), (0.01, 0.0), (0.01, 0.5)]
    combinations = list(itertools.product(*values))
    
    # 3. Construct the different payloads
    print("[EXPAND GRID] | Constructing payloads...")
    atomic_configs = []
    for i, combo in enumerate(combinations):
        # Initialization
        atom = {"exp_id":None, "grid_params":{}, "core":{}}
        # Deep copy to avoid pollution
        atom["core"] = copy.deepcopy(template)
        atom["exp_id"] = str(f"{i:03d}")
        # Inject Hyperparams (Dot-notation resolver)
        for k, v in zip(keys, combo):
            set_by_path(atom["core"], k, v)
            # Store choice in meta for easy analysis later
            atom["grid_params"][k] = v
        # Append to payload
        atomic_configs.append(atom)
    
    print(f"[EXPAND GRID] | Successfully created {len(atomic_configs)} experiments.")
    return atomic_configs

# -------------------------------------------------------------------------------------------------------------------

# -- prepare_exp
def prepare_exp(exp:Dict[str, Any], standalone: bool = False) -> List[Dict[str, Any]]:
    """
    Entry point to prepare experiment.
    We should have been here only if the main pipeline of validation is already
    executed.
    """

    # ------------------------------------------------

    # 1. Extract important information
    exp_id_str = str(exp.get("meta", {}).get("exp_id"))
    if exp_id_str is None:  # Simple verifiction, potentially not needed since verifications are done
        raise ValueError("[PREPARE EXPERIMENT] | ERROR: meta.exp_id is missing.")
    study_name = str(exp.get("meta", {}).get("study_name"))
    if study_name is None: # Simple verifiction, potentially not needed since verifications are done
        raise ValueError("[PREPARE STUDY] | ERROR: meta.name missing.")
    project_name = exp.get("meta", {}).get("project")
    if project_name is None: # Simple verifiction, potentially not needed since verifications are done
        raise ValueError("[PREPARE STUDY] | ERROR: meta.project missing.")    
    print(f"[PREPARE EXPERIMENT] | Initializing experiment: {exp_id_str}...")

    # 2. Setup Experiment Root
    # Geth paths
    exp_paths = exp.get('paths', {})
    if not exp_paths:
        raise ValueError("[PREPARE EXPERIMENT] | ERROR: paths is not defined.")
    # Update paths
    log_msg = (
        "[PREPARE EXPERIMENT] \n" +
        f"------- Experiment: {exp_id_str}\n"
    )
    for name, path in exp_paths.items():
        if not path:
            continue
        if not isinstance(path, str): 
            continue
        if name == "data":
            log_msg += f"- {name}: {path} (Static)\n"
            continue
        path = ensure_path_suffix(path, exp_id_str, study_name, project_name)
        exp_paths[name] = os.path.abspath(path)
    print(f"[PREPARE EXPERIMENT] | ----- Experiment: {exp_id_str} ----- Updated paths : {pformat(exp_paths)}...")
    # raise SystemExit(1)
    for name, path in exp_paths.items():
        if not path:
            continue
        if not isinstance(path, str): 
            continue
        if name == "data":
            continue
        os.makedirs(exp_paths[name], exist_ok=True)
        # Prepare log
        log_msg += f"- {name}: {exp_paths[name]}\n"
    # Update local;
    exp_dir = exp_paths.get('root_output')
    print(log_msg)

    # 3. Save Experiment (Preservation)
    yaml_path = Path(os.path.join(exp_dir, EXP_FILE_NAME))
    print(f"[PREPARE EXPERIMENT] | Saving experiment Plan to {yaml_path}...")
    save_yaml(exp, yaml_path)

    print(f"[PREPARE EXPERIMENT] | Saved experiment : {pformat(exp)}...")
    print("##########")

    # Expand seeds
    seeded_experiments_payloads = []
    for seed in exp["execution"]["seeds"]:
        # Copy
        seed_exp = copy.deepcopy(exp)
        # Set the seed
        seed_exp["execution"]["seeds"] = seed
        # 2. Setup Experiment Root
        seed_exp_paths = seed_exp.get('paths', {})
        # Update paths
        log_msg = (
            "[PREPARE EXPERIMENT] \n" +
            f"------- Experiment: {exp_id_str} -- SEED = {seed}\n"
        )
        for name, path in seed_exp_paths.items():
            if not path:
                continue
            if not isinstance(path, str): 
                continue
            if name == "data":
                log_msg += f"- {name}: {path} (Static)\n"
                continue
            path = ensure_path_suffix(path, f"seed_{seed}", exp_id_str, study_name)
            seed_exp_paths[name] = os.path.abspath(path)
        print(f"[PREPARE EXPERIMENT] | ----- Experiment: {exp_id_str} -- SEED = {seed} ----- Updated seeded paths : {pformat(seed_exp_paths)}...")
        # raise SystemExit(1)
        for name, path in seed_exp_paths.items():
            if not path:
                continue
            if not isinstance(path, str): 
                continue
            if name == "data":
                continue
            os.makedirs(seed_exp_paths[name], exist_ok=True)
            # Prepare log
            log_msg += f"- {name}: {seed_exp_paths[name]}\n"
        print(log_msg)

        seeded_experiments_payloads.append(seed_exp)

    # print(f"[PREPARE CAMPAIGN] | Successfully created {pformat(seeded_experiments_payloads[:int(len(seeded_experiments_payloads)/5 if len(seeded_experiments_payloads) > 5 else 1)])} studies.")
    # raise SystemExit(1)
    print(f"[PREPARE STUDY] | Successfully created {len(seeded_experiments_payloads)} experiments.")
    return seeded_experiments_payloads

# -- prepare_study
def prepare_study(study:Dict[str, Any], standalone: bool = False) -> List[Dict[str, Any]]:
    """
    Entry point to prepare study.
    We should have been here only if the main pipeline of validation is already
    executed.
    """

    # ------------------------------------------------

    # 1. Extract important information
    study_id_str = str(study.get("meta", {}).get("name"))
    if study_id_str is None: # Simple verifiction, potentially not needed since verifications are done
        raise ValueError("[PREPARE STUDY] | ERROR: meta.name missing.")
    project_name = study.get("meta", {}).get("project")
    if project_name is None: # Simple verifiction, potentially not needed since verifications are done
        raise ValueError("[PREPARE STUDY] | ERROR: meta.project missing.")
    print(f"[PREPARE STUDY] | Initializing study: {study_id_str}...")

    # 2. Setup Study Root
    # Geth paths
    study_paths = study.get('overrides', {}).get('paths', {})
    if not study_paths:
        raise ValueError("[PREPARE STUDY] | ERROR: paths is not defined in overrides.")
    # Update paths
    log_msg = (
        "[PREPARE STUDY] \n" +
        f"------- Study: {study_id_str}\n"
    )
    for name, path in study_paths.items():
        if not path:
            continue
        if not isinstance(path, str): 
            continue
        if name == "data":
            log_msg += f"- {name}: {path} (Static)\n"
            continue
        path = ensure_path_suffix(path, study_id_str, project_name)
        study_paths[name] = os.path.abspath(path)
    print(f"[PREPARE STUDY] | Updated paths : {pformat(study_paths)}...")
    # raise SystemExit(1)
    for name, path in study_paths.items():
        if not path:
            continue
        if not isinstance(path, str): 
            continue
        if name == "data":
            continue
        os.makedirs(study_paths[name], exist_ok=True)
        # Prepare log
        log_msg += f"- {name}: {study_paths[name]}\n"
    # Update local
    study_dir = study_paths.get('root_output')
    print(log_msg)

    # 3. Save Experiment (Preservation)
    yaml_path = Path(os.path.join(study_dir, STUDY_FILE_NAME))
    print(f"[PREPARE STUDY] | Saving study Plan to {yaml_path}...")
    save_yaml(study, yaml_path)

    print(f"[PREPARE STUDY] | Saved study : {pformat(study)}...")

    # 4. Expand Grid -> Atoms (Templates + Grid Values)
    # Note: 'study' here is the raw dictionary from the YAML, so it has 'template' and 'grid'
    partial_atoms = expand_grid(study)

    # 5. Setup experiments Root
    print(f"[PREPARE STUDY] | Setting up experiments...")
    # Creating base copy
    meta = study.get("meta", {})
    execution = study.get("overrides", {}).get("execution", {})
    paths = study.get("overrides", {}).get("paths", {})
    base_exp = {
        "meta": copy.deepcopy(meta),
        "execution": copy.deepcopy(execution),
        "paths": copy.deepcopy(paths),
        "core": {} 
    }
    study_payloads = []
    for atom in partial_atoms:
        # 1. Extract important information
        #   ATOM
        exp_id = atom.get("exp_id", {})
        if exp_id is None:  # Simple verifiction, potentially not needed since verifications are done
            raise ValueError("[PREPARE STUDY] | ERROR: meta.exp_id is missing.")
        core = atom.get("core", {})
        grid_params = atom.get("grid_params", {})

        # 2. Construct the experiment
        # Deep copy to avoid pollution
        exp = copy.deepcopy(base_exp)
        exp["core"] = copy.deepcopy(core)
        # Update the meta
        exp["meta"]["study_name"] = exp.get("meta", {}).get("name", None)
        if exp["meta"]["study_name"] is None: # Additional verification should not be happening
            raise ValueError(f"[PREPARE STUDY] | ERROR: meta.name missing. Atom = {atom}")
        del exp["meta"]["name"]
        exp["meta"]["study_description"] = exp.get("meta", {}).get("description", None)
        if exp["meta"]["study_description"] is None: # Additional verification should not be happening
            raise ValueError(f"[PREPARE STUDY] | ERROR: meta.description missing. Atom = {atom}")
        del exp["meta"]["description"]
        exp["meta"]["exp_id"] = exp_id
        exp["grid_params"] = copy.deepcopy(grid_params)

        # 3. Prepare
        experiment_payloads = prepare_exp(exp, standalone=False)

        study_payloads.extend(experiment_payloads)
    
    # print(f"[PREPARE CAMPAIGN] | Successfully created {pformat(study_payloads[:int(len(study_payloads)/5 if len(study_payloads) > 5 else 1)])} studies.")
    # raise SystemExit(1)
    print(f"[PREPARE STUDY] | Successfully created {len(study_payloads)} experiments.")
    return study_payloads

# -- prepare_campaign
def prepare_campaign(campaign:Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Entry point to prepare campaign.
    We should have been here only if the main pipeline of validation is already
    executed.
    """

    # ------------------------------------------------

    # 1. Extract important information
    project_name = str(campaign.get("meta", {}).get("project"))
    if project_name is None: # Simple verifiction, potentially not needed since verifications are done
        raise ValueError("[PREPARE CAMPAIGN] | ERROR: meta.project missing.")
    print(f"[PREPARE CAMPAIGN] | Initializing Campaign: {project_name}...")
    
    # 2. Setup Campaign Root
    # Geth paths
    campaign_paths = campaign.get('globals', {}).get('paths', {})
    if not campaign_paths:
        raise ValueError("[PREPARE CAMPAIGN] | ERROR: paths is not defined in globals.")
    # Update paths
    log_msg = (
        "[PREPARE CAMPAIGN] \n" +
        f"------- Campaign: {project_name}\n"
    )
    for name, path in campaign_paths.items():
        if not path:
            continue
        if not isinstance(path, str): 
            continue
        if name == "data":
            log_msg += f"- {name}: {path} (Static)\n"
            continue
        path = ensure_path_suffix(path, project_name)
        campaign_paths[name] = os.path.abspath(path)
    print(f"[PREPARE CAMPAIGN] | Updated paths : {pformat(campaign_paths)}...")
    # raise SystemExit(1)
    for name, path in campaign_paths.items():
        if not path:
            continue
        if not isinstance(path, str): 
            continue
        if name == "data":
            continue
        os.makedirs(campaign_paths[name], exist_ok=True)
        # Prepare log
        log_msg += f"- {name}: {campaign_paths[name]}\n"
    # Update local
    campaign_dir = campaign_paths.get('root_output')
    print(log_msg)

    # 3. Save Campaign (Preservation)
    yaml_path = Path(os.path.join(campaign_dir, CAMPAIGN_FILE_NAME))
    print(f"[PREPARE CAMPAIGN] | Saving campaign Plan to {yaml_path}...")
    save_yaml(campaign, yaml_path)

    print(f"[PREPARE CAMPAIGN] | Saved campaign : {pformat(campaign)}...")

    # 4. Generate All Studies
    print(f"[PREPARE CAMPAIGN] | Generating all studies...")
    studies = campaign.get("studies")
    if studies is None: # Simple verifiction, potentially not needed since verifications are done
        raise ValueError("[PREPARE CAMPAIGN] | ERROR: studies missing.")
    # Creating base copy
    globals = campaign.get("globals", {})
    campaign_payloads = []
    for study in studies:
        # 0. Initialization
        # Keep independent version
        study = copy.deepcopy(study)
        # Create meta and overrides structures
        study["meta"] = {}
        study["overrides"] = {}

        # 1. Extract important information
        project_description = str(campaign.get("meta", {}).get("description"))
        if project_description is None: # Simple verifiction, potentially not needed since verifications are done
            raise ValueError("[PREPARE CAMPAIGN] | ERROR: meta.description missing.")
        
        # 2. Updates
        # Update the meta
        study["meta"]["name"] = study["name"]
        del study["name"]
        study["meta"]["description"] = study["description"]
        del study["description"]
        study["meta"]["project"] = project_name
        study["meta"]["project_description"] = project_description
        # Update overrides
        study["overrides"] = copy.deepcopy(globals)

        # 3. Prepare
        study_payloads = prepare_study(study, standalone=False)

        campaign_payloads.extend(study_payloads)
    
    # print(f"[PREPARE CAMPAIGN] | Successfully created {pformat(campaign_payloads[:int(len(campaign_payloads)/5 if len(campaign_payloads) > 5 else 1)])} studies.")
    # raise SystemExit(1)
    print(f"[PREPARE CAMPAIGN] | Successfully created {len(campaign_payloads)} experiments.")
    return campaign_payloads

# -------------------------------------------------------------------------------------------------------------------

# -- configure
def configure(cfg:Dict[str, Any], ctype:str) -> List[Dict[str, Any]]:
    """
    Entry point for configuration processing.
    """
    
    # ------------------------------------------------

    # Determine the root directory context based on the input file location
    # or the current working directory.
    if ctype == EXEC_MODE_CAMPAIGN:
        return prepare_campaign(cfg)
        
    if ctype == EXEC_MODE_STUDY:
        return prepare_study(cfg, standalone=True)
    
    if ctype == EXEC_MODE_EXPERIMENT:
        return prepare_exp(cfg, standalone=True)

    raise ValueError(
            f"Error: Unknown configuration format '{ctype}'"
        )
