# -*- coding: utf-8 -*-
"""
"""

# Importing Global Libraries
from __future__ import annotations

import datetime

import glob
import os
import traceback
import logging
import json
import copy
from unittest import result

from matplotlib.font_manager import json_dump
import numpy as np

import torch
from torch.utils.data import DataLoader

from typing import Dict, Any, List, Optional
from pathlib import Path

# Import custom libraries
from .builders import build_core_components, build_generic
from .registry import KIND_PATTERN
from .factory import get_factory

from .._cli.logging import log_summary
from .._config.logging import configure_logging
from ..utils._internal.package_manager import instantiate_loggers_in_package
from ..utils.utils import set_seeds
from ..constants import LOG_FILE_NAME, RESULTS_FILE_NAME

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# LOGGERS
# ---------------------------------------------------------------------

debug_logger = logging.getLogger(f"{__name__.split('.')[0]}.debug")
semantic_logger = logging.getLogger(f"{__name__.split('.')[0]}.semantic")

# -------------------------------------------------------------------------------------------------------------------

# -- _aggregate_results
def _aggregate_results(results: Dict[int, Dict[str, float]], run_dir: Path):
    """
    Calculates Mean +/- Std for the experiment.
    """
    
    # ------------------------------------------------

    if not results:
        return

    summary = {}
    first_key = list(results.keys())[0]
    metric_keys = list(results[first_key].keys())
    
    for k in metric_keys:
        values = [results[seed][k] for seed in results]
        summary[k] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "raw": values
        }
        
    final_report = {"summary": summary, "seeds": results}
    with open(os.path.join(run_dir, RESULTS_FILE_NAME), "w") as f:
        json.dump(final_report, f, indent=4)

def get_absolute_gpu_index(relative_index: int) -> int:
    """
    Maps a relative PyTorch device index (e.g., 0) to the absolute system GPU ID.
    
    Args:
        relative_index (int): The index used in your script (e.g., 0 for 'cuda:0').
        
    Returns:
        int: The physical ID of the GPU on the node (e.g., 7).
    """
    # 1. Get the list of visible devices from the environment
    # If the variable is unset, PyTorch sees ALL devices, so relative == absolute.
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    
    if cvd is None:
        return relative_index
    
    # 2. Parse the string "0,3,7" into a list of integers [0, 3, 7]
    # Filter out empty strings to handle cases like "0,1,"
    visible_devices = [int(x) for x in cvd.split(',') if x.strip()]
    
    # 3. Map relative to absolute
    if relative_index >= len(visible_devices):
        raise ValueError(f"Relative index {relative_index} is out of bounds for CUDA_VISIBLE_DEVICES={cvd}")
        
    return visible_devices[relative_index]

# -- _get_attempt_status
def _get_attempt_status(attempt_dir: str) -> str:
    """Reads the status.json sentinel file."""
    status_path = os.path.join(attempt_dir, "status.json")
    if not os.path.exists(status_path):
        return "UNKNOWN" 
    try:
        with open(status_path, 'r') as f:
            data = json.load(f)
            return data.get("status", "UNKNOWN")
    except:
        return "CORRUPT"

# -- _resolve_auto_recovery_path
def _resolve_auto_recovery_path(base_dir: str, mode: str) -> str:
    """
    State-Based Path Resolution (The Sentinel Logic).
    """
    os.makedirs(base_dir, exist_ok=True)
    
    # 1. Scan existing attempts
    existing_dirs = glob.glob(os.path.join(base_dir, "attempt_*"))
    indices = []
    for d in existing_dirs:
        try:
            idx = int(os.path.basename(d).split('_')[-1])
            indices.append(idx)
        except ValueError:
            continue
            
    last_idx = max(indices) if indices else 0
    
    # 2. Logic Engine
    if last_idx == 0:
        target_idx = 1
    else:
        last_attempt_dir = os.path.join(base_dir, f"attempt_{last_idx}")
        last_status = _get_attempt_status(last_attempt_dir)
        
        if mode == 'train':
            # FAILED -> Resume Same Attempt
            if last_status == "FAILED":
                target_idx = last_idx
            # COMPLETED -> New Attempt
            elif last_status == "COMPLETED":
                target_idx = 999999999999
            # RUNNING/UNKNOWN -> New Attempt
            else:
                target_idx = last_idx + 1
        else:
            # Test Mode: Always attach to the latest
            target_idx = last_idx

    # 3. Path Construction
    attempt_dir = f"attempt_{target_idx}"
    
    print(f"[RESOLVER] Mode: {mode.upper()} | Last Status ({last_idx}): {last_status if last_idx else 'None'}")
    print(f"[RESOLVER] -> attempt_{target_idx}")
        
    return attempt_dir

# -- _write_status
def _write_status(run_dir: str, status: str, error: Optional[str] = None):
    """Updates the sentinel file."""
    data = {
        "status": status,
        "timestamp": str(datetime.datetime.now()),
        "error": str(error) if error else None
    }
    with open(os.path.join(run_dir, "status.json"), 'w') as f:
        json.dump(data, f, indent=4)

# -- _prepare_dataloaders
def _prepare_dataloaders(data_components: Dict[str, Any], data_configs: Dict[str, Any], phases_config: Dict[str, Any]) -> Dict[str, Dict[str, DataLoader]]:
    """
    Wraps Datasets (from Builder) into DataLoaders (using Config).
    """
    loaders: Dict[str, Dict[str, DataLoader]] = {}
    
    # if 'batch_size' not in training_cfg:
    #     phase_cfg = config.get('core', {}).get('phases', {}).get('training', {})
    #     training_cfg['batch_size'] = phase_cfg.get('batch_size', 1)
    # batch_size = training_cfg.get('batch_size', 1)

    # is_parallel = exec_cfg.get('dispatch') == "parallel"
    # num_workers = 0 if is_parallel else exec_cfg.get('num_workers', 0)
    # num_workers = exec_cfg.get('num_workers', 0)
    
    # # 3. Performance Tuning Flags
    # pin_memory = torch.cuda.is_available()

    # # persistent_workers requires num_workers > 0 to work
    # use_persistent = exec_cfg.get('persistent_workers', True)
    # # persistent = use_persistent if num_workers > 0 else False
    # persistent = False

    # # prefetch_factor requires num_workers > 0 to work
    # prefetch = exec_cfg.get('prefetch_factor', 2) if num_workers > 0 else None

    # raise SystemExit
    
    debug_logger.info(f"[PREPARE DATALOADERS] | Preparing data {len(data_components.keys())} datasets into dataloaders...")
    semantic_logger.info(f"[PREPARE DATALOADERS] | Preparing data {len(data_components.keys())} datasets into dataloaders...")
    print(f"[PREPARE DATALOADERS] | Preparing data {len(data_components.keys())} datasets into dataloaders...")
    inter_loaders: Dict[str, Dict[str, DataLoader]] = {}
    for data_role, data in data_components.items():
        d_cfg = data_configs.get(data_role, {}).get('params', {}) # Assuming params holds it, or check parent
        # Fallback: Check if 'splits' was at the top level of the dataset config in 'core'
        if 'splits' not in d_cfg:
            d_cfg = data_configs.get(data_role, {})
        splits = d_cfg.get('splits', None)
        if not splits:
            debug_logger.warning(f"[PREPARE DATALOADERS] | No specified splits for {data.get('id', data.get('type', 'UNKNOWN'))}. Considering 'train' as default...")
            semantic_logger.warning(f"[PREPARE DATALOADERS] | No specified splits for {data.get('id', data.get('type', 'UNKNOWN'))}. Considering 'train' as default...")
            print(f"[PREPARE DATALOADERS] | No specified splits for {data.get('id', data.get('type', 'UNKNOWN'))}. Considering 'train' as default...")
            splits = ['train']
        splits_loaders: Dict[str, DataLoader] = {}
        for sp in splits:
            shuffle = (sp == 'train')
            drop_last = (sp == 'train')
            if hasattr(data, 'build_split'):
                dataset_instance = data.build_split(sp) # Returns 'train', 'val', or 'test' set
            else:
                dataset_instance = data
            phase_params = phases_config.get(sp, {}) 
            if isinstance(phase_params, dict):
                batch_size = phase_params.get('batch_size', 1)
            else:
                batch_size = 1
            splits_loaders[sp] = DataLoader(
                dataset_instance,
                batch_size=batch_size,
                shuffle=shuffle,
                pin_memory=torch.cuda.is_available(),
                drop_last=drop_last,
            )
        inter_loaders[data_role] = splits_loaders

    # Flattening loaders
    loaders["train"] = {
        data_role: data_loader
        for data_role, splits_loaders in inter_loaders.items()
        for phase, data_loader in splits_loaders.items()
        if phase == 'train'
    }
    loaders["val"] = {
        data_role: data_loader
        for data_role, splits_loaders in inter_loaders.items()
        for phase, data_loader in splits_loaders.items()
        if phase == 'val'
    }
    loaders["test"] = {
        data_role: data_loader
        for data_role, splits_loaders in inter_loaders.items()
        for phase, data_loader in splits_loaders.items()
        if phase == 'test'
    }

    semantic_logger.info(f"[PREPARE DATALOADERS] | Successfully prepared {len(loaders.keys())} data loaders")
    semantic_logger.info(f"[PREPARE DATALOADERS] | Successfully prepared {len(loaders.keys())} data loaders")
    print(f"[PREPARE DATALOADERS] | Successfully prepared {len(loaders.keys())} data loaders")

    return loaders

# -------------------------------------------------------------------------------------------------------------------

# -- run_atomic_experiment
def run_atomic_experiment(cfg: Dict[str, Any]):
    """
    The Core Execution Logic.
    Input: A resolved dictionary (The Atomic Config).
    Output: Writes logs and JSON results to disk.
    """

    # ------------------------------------------------

    # 1. Get main data
    meta = cfg.get('meta', {})
    execution = cfg.get('execution', {})
    paths = cfg.get('paths', {})
    core = cfg.get('core', {})
    if not meta or not execution or not paths or not core:
        output = (
            f"[RUNNER] | ERROR: found sections : \n"
            f"meta = {meta} \n"
            f"execution = {execution} \n"
            f"paths = {paths} \n"
            f"core = {core}."
        )
        semantic_logger.error(output)
        debug_logger.error(output)
        print(output)
        raise ValueError

    # 2. Automatically inject 'paths.data' into dataset params if 'root' is missing.
    global_data_root = paths.get("data")
    if global_data_root and "data" in core:
        for role, dataset_cfg in core["data"].items():
            # Ensure 'params' dict exists
            if "params" not in dataset_cfg:
                dataset_cfg["params"] = {}
            # Check if 'root' is missing or None
            if not dataset_cfg["params"].get("root"):
                debug_logger.info(f"[RUNNER] | Auto-injecting global data root into Data[{role}]: {global_data_root}")
                dataset_cfg["params"]["root"] = global_data_root

    # 3. Get sensible data
    seed = cfg.get('execution', {}).get('seeds', 42)
    pattern_id = cfg.get('core', {}).get('pattern', None)
    if not pattern_id:
        debug_logger.error(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | ERROR: pattern {pattern_id}is not defined in core")
        semantic_logger.error(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | ERROR: pattern {pattern_id}is not defined in core")
        raise ValueError("[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | ERROR: log mode is not defined in execution.")
    

    # 4. Start Experiment
    debug_logger.info(f"****** [RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Starting experiment {cfg['meta']['exp_id']} with seed {seed} ******")
    semantic_logger.info(f"****** [RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Starting experiment {cfg['meta']['exp_id']} with seed {seed} ******")
    set_seeds(seed)

    # 3. Sentinel: Mark as RUNNING
    _write_status(paths['run'], "RUNNING")

    try:
        # --- WEIGHT INJECTION LOGIC ---
        # Pop 'weights' param from config to avoid Builder crash
        weights_map = {}
        if 'models' in core:
            for role, model_cfg in core['models'].items():
                params = model_cfg.get('params', {})
                if 'weights' in params:
                    weights_map[role] = params.pop('weights')
                    debug_logger.info(f"[RUNNER] Extracted weights for '{role}': {weights_map[role]}")
                    semantic_logger.info(f"[RUNNER] Extracted weights for '{role}': {weights_map[role]}")

        # 1. Build Static Components (Models, Optimizers, Losses, Datasets)
        #    (Note: Optimizers are built here, but they need to be linked to 
        #     model parameters. builders.py handles this dependency.)
        debug_logger.info(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Building static components...")
        semantic_logger.info(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Building static components...")
        components = build_core_components(cfg['core'])
        
        # 2. Prepare DataLoaders
        #    (Wraps the datasets from components['data'])
        debug_logger.info(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Preparing data loaders {components['data']}..")
        semantic_logger.info(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Preparing data loaders {components['data']}...")
        dataloaders = _prepare_dataloaders(components['data'], core.get('data', {}), core.get('phases', {}))
        
        # FIX: Pass 'paths' as 'all_paths' to avoid collision with 'components["data"]'
        # We merge dataloaders into components for the pattern to use
        components['data'] = dataloaders

        # Re-attach weights to model instances
        for role, path in weights_map.items():
            if role in components['models']:
                components['models'][role].initial_checkpoint = path
        
        # 3. Instantiate Pattern
        debug_logger.info(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Instantiating pattern {pattern_id}...")
        semantic_logger.info(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Instantiating pattern {pattern_id}...")
        pattern = build_generic(
            KIND_PATTERN,
            {"id": pattern_id},
            all_paths=paths,
            **components,
            # **paths,
            **core.get('phases', {})
        )

        # #    We get the factory for the requested pattern ID
        # pattern_factory = get_factory(KIND_PATTERN, pattern_id)
        # # SAFE KWARGS HANDLING:
        # # Separate the training config to avoid collision on 'max_epochs' 
        # # if passed both explicitly and inside **kwargs.
        # train_cfg = copy.deepcopy(core.get('training', {}))
        # #    We pass ALL components + Config params to the pattern
        # #    The pattern_builder logic in supervised_pattern.py filters what it needs
        
        # pattern = pattern_factory(
        #     variant_id=pattern_id, # 'denoising_standard'
        #     all_paths=useful_paths,
        #     **components, # models, optimizers, losses, metrics
        #     **train_cfg   # Remaining params (lr, patience, etc)
        # )
        
        # # 4. Execute Fit
        # #    We assume standard naming 'train' / 'val' from the Dataset Builder
        # train_loader = dataloaders.get('train')
        # val_loader = dataloaders.get('val')
        # # Verification
        # if not train_loader:
        #     raise ValueError("No 'train' loader found in data components.")
        
        # 4. Run
        if core.get('phases', {}).get('train', {}):
            debug_logger.info(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Starting train loop")
            semantic_logger.info(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Starting train loop")
            # Check if we need to pass a resume path (only if FAILED status was detected)
            # We infer this by checking if the folder already has a last.pth and we are in the same folder
            resume_path = os.path.join(paths['models'], "last.pth")
            pattern.fit(
                dataloaders["train"],
                dataloaders["val"] if core.get('phases', {}).get('val', {}) else None,
                resume_from=resume_path if os.path.exists(resume_path) else None
            )
        
        # 5. Execute Test (if available)
        test_metrics = {}
        if core.get('phases', {}).get('test', {}):
            debug_logger.info(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Starting test loop")
            semantic_logger.info(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Starting test loop")
            test_metrics = pattern.test(
                dataloaders["test"],
            )
        
        # Store primary result (e.g. best validation score or test score)
        # Use Best Score from pattern state
        final_score = pattern.best_score
        results = {
            "best_score": final_score,
            **test_metrics
        }
        with open(os.path.join(cfg['paths']['results'], RESULTS_FILE_NAME), "w") as final_score_json:
            json.dump(results, final_score_json)
        # results[seed] = {
        #     "best_score": final_score,
        #     **test_metrics
        # }

        # 8. Sentinel: Mark as COMPLETED
        _write_status(paths['run'], "COMPLETED")

        semantic_logger.info(f"[RUNNER] | Exp: {cfg['meta']['exp_id']} - Seed: {seed} | Completed. Score: {final_score}")
    
    except torch.cuda.OutOfMemoryError:
        raise

    except Exception as e:
        # 9. Sentinel: Mark as FAILED
        _write_status(paths['run'], "FAILED", error=str(e))

        debug_logger.error(f"FATAL ERROR SEED {seed}: {traceback.format_exc()}")
        semantic_logger.error(f"FATAL ERROR SEED {seed}: {traceback.format_exc()}")
        print(f"  [!] Exp: {cfg['meta']['exp_id']} - Seed: {seed} |  Failed. See last seed log file")
    # finally:
    #     # Cleanup
    #     # for role_data_loader in dataloaders.values():
    #     #     for loader in role_data_loader.values():
    #     #         if hasattr(loader, "_iterator"):
    #     #             loader._iterator = None
    #     torch.cuda.empty_cache()
    
    # _aggregate_results(results, config['paths']['run'])
    # debug_logger.info(f"[RUNNER] Finished {config['meta']['exp_id']}. Report: {config['paths']['run']}/{RESULTS_FILE_NAME}")
    # semantic_logger.info(f"[RUNNER] Finished {config['meta']['exp_id']}. Report: {config['paths']['run']}/{RESULTS_FILE_NAME}")
    # print(f"[RUNNER] Finished {config['meta']['exp_id']}. Report: {config['paths']['run']}/{RESULTS_FILE_NAME}")
    
    debug_logger.info(f"[RUNNER] Finished {cfg['meta']['exp_id']}. Report: {cfg['paths']['results']}/{RESULTS_FILE_NAME}")
    semantic_logger.info(f"[RUNNER] Finished {cfg['meta']['exp_id']}. Report: {cfg['paths']['results']}/{RESULTS_FILE_NAME}")
    print(f"[RUNNER] Finished {cfg['meta']['exp_id']}. Report: {cfg['paths']['results']}/{RESULTS_FILE_NAME}")

# -------------------------------------------------------------------------------------------------------------------

# -- run_worker_wrapper
def run_worker_wrapper(job_id, device, gpu_index, cfg, results_queue=None):
    """
    Helper to catch exceptions in threads.
    """
    
    # ------------------------------------------------

    try:
        # print("***********************************")
        # print("GOT CFG ON RUN")
        # print(cfg)
        # print("***********************************")
        
        # --- 1. STATE-BASED PATH RESOLUTION ---
        phases = cfg.get('core', {}).get('phases', {})
        mode = 'train' if phases.get('train') else 'test'
        base_run_dir = cfg['paths']['run']
        # Resolves based on 'status.json' of previous attempts
        attempt_dir = _resolve_auto_recovery_path(base_run_dir, mode=mode)
        # Case of having already launched
        if attempt_dir.split('_')[1] == str(999999999999) :
            print(f"[WORKER WRAPPER] | Job {job_id} was already completed. Skipping.")
            if results_queue:
                results_queue.put({'job_id': job_id, 'status': 'ALREADY LAUNCHED'})
            return
        # Update Config Paths
        print("[WORKER WRAPPER] | Updating paths with attempt_dir...")
        for path_ in ['root_output', 'run', 'results', 'log', 'models', 'plots']:
            cfg['paths'][path_] = os.path.join(cfg['paths'][path_], attempt_dir)
            os.makedirs(cfg['paths'][path_], exist_ok=True)
            print(f"[WORKER WRAPPER] | -> {path_} = {cfg['paths']['root_output']}")
        
        # --- 2. LOG CONFIGURATION ---
        # Get the information
        mode = cfg.get('execution', {}).get('log_mode', None)
        if not mode:
            raise ValueError("[WORKER WRAPPER] | ERROR: log mode is not defined in execution.")
        # print("GOT MODE ---> ")
        # print(mode)
        log_path = cfg.get('paths', {}).get('log', None)
        if not log_path:
            raise ValueError("[WORKER WRAPPER] | ERROR: log path is not defined in paths.")
        # print("GOT LOG PATH ---> ")
        # print(log_path)
        # Configure the log
        configure_logging(
            mode = mode,
            user_log_path = os.path.abspath(
                os.path.join(log_path, LOG_FILE_NAME + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".log")
            )
        )
        # Update the module's logs
        global debug_logger
        global semantic_logger
        debug_logger = logging.getLogger(f"{__name__.split('.')[0]}.debug")
        semantic_logger = logging.getLogger(f"{__name__.split('.')[0]}.semantic")
        # Update the logs of core
        instantiate_loggers_in_package(__name__.split('.')[0])
        
        # --- 2. LOG EXECUTION SUMMARY ---
        log_summary(cfg, semantic_logger)
        
        # --- 3. SET GPU ---
        if device == 'cuda':
            torch.cuda.set_device(gpu_index)
            absolute_gpu_idx = get_absolute_gpu_index(gpu_index)
            print(f"[WORKER WRAPPER] | Sending {'job' + str(job_id) if results_queue else ''} to GPU {absolute_gpu_idx}")
            semantic_logger.info(f"[WORKER WRAPPER] | Sending {'job' + str(job_id) if results_queue else ''} to GPU {absolute_gpu_idx}")
        else:
            print(f"[WORKER WRAPPER] | Sending {'job' + str(job_id) if results_queue else ''}  to CPU")
            semantic_logger.info(f"[WORKER WRAPPER] | Sending {'job' + str(job_id) if results_queue else ''}  to CPU")
        
        # --- 4. RUNNING ---
        run_atomic_experiment(cfg)

        # --- 5. REPORT SUCCESS ---
        if results_queue:
            results_queue.put({'job_id': job_id, 'status': 'OK'})

    # --- A. TORCH OOM ERROR ---
    except torch.cuda.OutOfMemoryError:
        # Clean
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        # Print message
        absolute_gpu_idx = get_absolute_gpu_index(gpu_index)
        warn_msg = f"[WORKER {job_id}] | ⚠️ OOM Detected on GPU {absolute_gpu_idx}. Requesting Re-Queue."
        print(warn_msg)
        semantic_logger.error(warn_msg)
        # Tell Launcher to retry
        if results_queue:
            results_queue.put({'job_id': job_id, 'status': 'OOM'})

    # --- B. OTHER ERROR ---
    except Exception as e:
        # Print message
        warn_msg = f"[WORKER WRAPPER] | Worker Crash: {e}"
        print(warn_msg)
        semantic_logger.error(warn_msg)
        traceback.print_exc()
        # Tell Launcher to NOT retry
        if results_queue:
            results_queue.put({'job_id': job_id, 'status': 'ERR', 'msg': str(e)})
