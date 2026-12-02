# -*- coding: utf-8 -*-
"""
"""

# Importing Global Libraries
from __future__ import annotations

import multiprocessing
import multiprocessing.pool
import multiprocessing.synchronize
import time
import traceback
import psutil
import torch.multiprocessing as mp
from typing import List, Dict, Any

import os
# ==============================================================================
# CRITICAL FIXES: PREVENT DATALOADER DEADLOCKS & CRASHES
# ==============================================================================
# 1. Fix MKL Crash (which you already have)
os.environ['MKL_THREADING_LAYER'] = 'GNU'

# 2. Fix OpenCV Deadlock (The cause of your current hang)
# This prevents cv2 from trying to spawn threads inside the worker processes.
os.environ['CV_NUM_THREADS'] = '0'

# 3. Fix General Multiprocessing Contention
# Good practice to prevent other libraries from over-subscribing threads.
os.environ['OMP_NUM_THREADS'] = '1'

# Import custom libraries
# from .defaults import DEFAULT_NBR_WORKERS, DEFAULT_DISPATCH

from ..core.run import run_worker_wrapper
from collections import deque
from ..core.registry import (
    KIND_DATA, KIND_MODEL, KIND_OPTIM, KIND_LOSS, 
    KIND_METRIC, KIND_PROFILER, KIND_PLOT
)
from ..core.registry import is_valid_element, resolve_element_from_variant
from ..core.factory import get_factory

import torch
from torch.utils.data import DataLoader

# -------------------------------------------------------------------------------------------------------------------

# # -- measure_canary_usage
# def measure_canary_usage(device, models_names, datasets, **heaviest_params):
#     """
#     Runs a single dummy pass to measure PEAK memory usage.
#     Returns: (cpu_mb, gpu_mb)
#     """
#     print("[MESURE CANARY USAGE] | Launching Canary to measure memory footprint...")

#     # We must run this in a subprocess to strictly isolate the measurement
#     # otherwise the main process memory stays dirty.
#     print("[MESURE CANARY USAGE] | Getting context and queue...")
#     ctx = mp.get_context('spawn')
#     queue = ctx.Queue()

#     def _canary_worker(q, mod, dat, dev, par):
#         try:
#             mod.to(dev)
#             dat_loader = DataLoader(dat, batch_size=par['batch_size'])
#             batch = next(iter(dat_loader)).to(dev)
            
#             # Reset peak stats
#             if dev.type == 'cuda': torch.cuda.reset_peak_memory_stats()
            
#             with torch.no_grad():
#                 _ = mod(batch)
                
#             # Measure
#             gpu_peak = torch.cuda.max_memory_allocated() / 1024**2 if dev.type == 'cuda' else 0
#             # Rough CPU estimate (this is harder to get perfectly in python, but RSS is a proxy)
#             import psutil
#             cpu_rss = psutil.Process(os.getpid()).memory_info().rss / 1024**2
            
#             q.put((cpu_rss, gpu_peak))
#         except Exception as e:
#             q.put(e)
            
#     def _canary_worker(q, mod, dat, dev, par):
#         try:
#             mod.to(dev)
#             dat_loader = DataLoader(dat, batch_size=par['batch_size'])
#             batch = next(iter(dat_loader)).to(dev)
            
#             # Reset peak stats
#             if dev.type == 'cuda': torch.cuda.reset_peak_memory_stats()
            
#             with torch.no_grad():
#                 _ = mod(batch)
                
#             # Measure
#             gpu_peak = torch.cuda.max_memory_allocated() / 1024**2 if dev.type == 'cuda' else 0
#             # Rough CPU estimate (this is harder to get perfectly in python, but RSS is a proxy)
#             import psutil
#             cpu_rss = psutil.Process(os.getpid()).memory_info().rss / 1024**2
            
#             q.put((cpu_rss, gpu_peak))
#         except Exception as e:
#             q.put(e)

#     # Testing over all elements
#     print("[MESURE CANARY USAGE] | Testing over all elements...")
#     results = []
#     cpu_rss_list = []
#     gpu_peak_list = []
#     for model_name in models_names:
#         get_factory(KIND_MODEL, model_name)(variant_id=model_name, **heaviest_params)
#         p = ctx.Process(target=_canary_worker, args=(queue, model, dataset, device, heaviest_params))
#         p.start()
#         res = queue.get()
#         p.join()

#         if isinstance(res, Exception):
#             raise res
#         cpu_rss_list.append(res[0])
#         gpu_peak_list.append(res[0])

#     return results

# # -- ensure_path_suffix
# def determine_safe_workers(device, cpu_per_job_mb, gpu_per_job_mb):
#     """
#     Ensures a path ends with the specified suffix hierarchy without duplication.
#     """

#     # 1. Get Limits
#     # CPU: Total RAM * 0.85 (Safety)
#     print("[DETERMINE SAFE WORKERS] | Getting limits...")
#     import psutil
#     total_ram = psutil.virtual_memory().total / 1024**2
#     safe_ram = total_ram * 0.85
    
#     # GPU: Total VRAM * 0.90
#     print("[DETERMINE SAFE WORKERS] | Getting limits...")
#     if device.type == 'cuda':
#         total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**2
#         safe_vram = total_vram * 0.90
#     else:
#         safe_vram = float('inf')

#     # 2. Get SLURM/CPU constraints
#     print("[DETERMINE SAFE WORKERS] | Getting constraints...")
#     if hasattr(os, 'sched_getaffinity'):
#         available_cpus = len(os.sched_getaffinity(0))
#     else:
#         available_cpus = os.cpu_count()

#     # 3. Calculate Bottlenecks
#     print("[DETERMINE SAFE WORKERS] | Calculating bottlenecks...")
#     max_by_cpu_ram = int(safe_ram // cpu_per_job_mb)
#     max_by_vram = int(safe_vram // gpu_per_job_mb) if gpu_per_job_mb > 0 else 9999
    
#     # The limit is the Minimum of all constraints
#     print("[DETERMINE SAFE WORKERS] | Determining suggested workers...")
#     suggested = min(available_cpus, max_by_cpu_ram, max_by_vram) # type: ignore
    
#     # Hard Guardrail: Always at least 1, never more than available CPUs
#     print("[DETERMINE SAFE WORKERS] | Hard Guardrail: Always at least 1, never more than available CPUs...")
#     suggested = max(1, min(suggested, available_cpus)) # type: ignore
    
#     print(f"   -> [DETERMINE SAFE WORKERS] | Resources: RAM={safe_ram:.0f}MB, VRAM={safe_vram:.0f}MB, CPUs={available_cpus}")
#     print(f"   -> [DETERMINE SAFE WORKERS] | Canary Cost: RAM={cpu_per_job_mb:.0f}MB, VRAM={gpu_per_job_mb:.0f}MB")
#     print(f"   -> [DETERMINE SAFE WORKERS] | Safe Worker Count: {suggested}")
    
#     return suggested

# -------------------------------------------------------------------------------------------------------------------

def dispatch(
        payloads: List[Dict[str, Any]],
        dispatch_mode: str = "parallel",
        workers: int = 4,
) -> None:
    """
    The Command Entry Point.
    """
    
    # ------------------------------------------------

    if not payloads:
        print("[DISPATCH] | No experiments to dispatch.")
        return

    # Ensure workers is at least 1 if not specified
    num_procs = workers if workers and workers > 0 else 1
    
    # Find the used device
    device = 'cuda' if payloads[0]['execution']['cuda'] else 'cpu'
    print(f"[DISPATCH] | Using device: {device}")

    # --- SEQUENTIAL MODE ---
    if dispatch_mode == "sequential" or num_procs == 1:
        print(f"[DISPATCH] | Sequential Mode: Debugging on 1 process.")
        for pl in payloads:
            run_worker_wrapper(0, device, 0, pl)
        print(f"[DISPATCH] | Sequential runs complete.")
        return


    # --- PARALLEL MODE ---
    print(f"[DISPATCH] | Dispatching {len(payloads)} units ...")
    # 1. Convert jobs to a Deque for dynamic re-ordering
    # Structure: (job_id, payload, retry_count)
    all_jobs_queue = deque()
    job_registry = {} # To look up payload by ID if needed
    for i, payload in enumerate(payloads):
        job_info = {
            'id': i,
            'payload': payload,
            'retries': 0
        }
        all_jobs_queue.append(job_info)
        job_registry[i] = job_info
    print(f"[DISPATCH] | Dispatching {len(all_jobs_queue)} jobs with Dynamic Re-Queueing...")

    # Pool configuration
    print("[DISPATCH] | Configuring parallel pool...")
    ctx = mp.get_context('spawn')
    results_queue = ctx.Queue()
    active_procs = {} # Map: pid -> (job_id, process_object)

    # Dynamic Loop
    # Keep going as long as there is work in the queue OR work currently running
    print("[DISPATCH] | Launching workers...")
    while len(all_jobs_queue) > 0 or len(active_procs) > 0:
        # Fill pool
        while len(active_procs) < workers and len(all_jobs_queue) > 0:
            job = all_jobs_queue.popleft()

            # Sanity Check: Don't retry forever
            if job['retries'] > 5:
                print(f"[DISPATCH] | Job {job['id']} failed OOM 3 times. Dropping.")
                continue

            # Assign GPU
            device_count = torch.cuda.device_count()
            if device_count > 0:
                gpu_id = (job['id'] + job['retries']) % device_count
            else:
                # Fallback to CPU or raise a clearer error
                print("[DISPATCH] | WARNING: No GPUs found. Defaulting to CPU (ID 0) logic, but this may fail later.")
                gpu_id = 0
            
            p = ctx.Process(
                target=run_worker_wrapper, 
                args=(job['id'], device, gpu_id, job['payload'], results_queue)
            )
            p.start()
            active_procs[p.pid] = (job['id'], p)
            print(f"[DISPATCH] | Launched Job {job['id']} on GPU {gpu_id} (Attempt {job['retries']+1})")
        
        # B. CHECK RESULTS (Non-blocking)
        while not results_queue.empty():
            res = results_queue.get()
            jid = res['job_id']
            
            if res['status'] == 'OK':
                print(f"[DISPATCH] | Job {jid} Finished Success.")
            
            elif res['status'] == 'OOM':
                # THE MAGIC: Put it back in the queue
                job_info = job_registry[jid]
                job_info['retries'] += 1
                
                print(f"[DISPATCH] | Job {jid} OOM'd. Re-queueing at back of line...")
                # Add to back: It will wait for other jobs to finish before trying again
                all_jobs_queue.append(job_info) 
                
                # If we OOM, wait a bit to let other jobs finish and free memory
                time.sleep(5.0)

            elif res['status'] == 'ERR':
                print(f"[DISPATCH] | Job {jid} Failed with Code Error: {res['msg']}")
            
        # C. CLEANUP ZOMBIES
        pids_to_remove = []
        for pid, (jid, p) in active_procs.items():
            if not p.is_alive():
                # The process is dead.
                # We clean it up here to be sure.
                pids_to_remove.append(pid)
                p.join() # Cleanly close the process handle
        for pid in pids_to_remove:
            del active_procs[pid]

        # D. CPU Idle Check
        time.sleep(0.1) # Prevent CPU spin

    print(f"[DISPATCH] | All parallel runs complete.")

    # # 2. Pick the "heaviest" param configuration (largest batch size) for safety
    # heaviest_params = {}
    # heaviest_params['batch_size'] = max(
    #     [
    #         payload.get('core', {}).get('phases', {}).get(phase, {}).get('batch_size', 0)
    #         for payload in payloads
    #         for phase in ['training', 'validation', 'test']
    #     ]
    # )
    # _ = ['gate_hidden_channels', 'base_channels', 'J', 'L', 'depth']
    # for param in _:
    #     heaviest_params[param] = max(
    #         [
    #             model.get('params', {}).get(param, 0)
    #             for payload in payloads
    #             for _, model in payload.get('core', {}).get('models', {})
    #         ]
    #     )
    # print(f"[DISPATCH] | Using heaviest param: {heaviest_params}")

    # # 3. Get the used elements
    # # 3.A. Datasets
    # _ = []
    # used_datasets = []
    # for payload in payloads:
    #     for _, dataset in payload.get('core', {}).get('data', {}):
    #         requested_id = dataset.get('id', dataset.get('type', None))
    #         if not is_valid_element(KIND_DATA, requested_id):
    #             requested_id = resolve_element_from_variant(KIND_DATA, requested_id)
    #         if not requested_id:
    #             raise ValueError(f"Unknown {KIND_DATA} ID: '{requested_id}'. Not an Element or Variant.")
    #         _.append(requested_id)
    # for requested_id in set(_):
    #     used_datasets.append(
    #         get_factory(KIND_DATA, requested_id)(variant_id=requested_id, **heaviest_params)
    #     )
    # # 3.B. Models
    # _ = []
    # used_models = []
    # for payload in payloads:
    #     for _, model in payload.get('core', {}).get('models', {}):
    #         requested_id = dataset.get('id', model.get('type', None))
    #         if not is_valid_element(KIND_MODEL, requested_id):
    #             requested_id = resolve_element_from_variant(KIND_MODEL, requested_id)
    #         if not requested_id:
    #             raise ValueError(f"Unknown {KIND_MODEL} ID: '{requested_id}'. Not an Element or Variant.")
    #         _.append(requested_id)

    # print(f"[DISPATCH] | Using used {len(used_datasets)} datasets: {used_datasets}")
    # print(f"[DISPATCH] | Using used {len(used_models)} models: {used_models}")

    # # 2.E. Canary Check (The Guardrail)
    # cpu_cost, gpu_cost = measure_canary_usage(device, used_models, used_datasets, heaviest_params)
    # print(f"[DISPATCH] | CPU Cost: {cpu_cost}, GPU Cost: {gpu_cost}")

    # # 2.F Get the number of procs to use
    # print("[DISPATCH] | Determining number of workers...")
    # num_procs = determine_safe_workers(device, cpu_cost, gpu_cost)
    # print(f"[DISPATCH] | Parallel Mode: Utilizing {num_procs} processes (Spawn Context).")


# class NoDaemonProcess(multiprocessing.Process):
#     """
#     A specific Process subclass that forces the daemon attribute to False.
#     This allows the process to spawn its own children (nested multiprocessing).
#     """
#     def _get_daemon(self):
#         return False
#     def _set_daemon(self, value):
#         raise AttributeError("Cannot set daemon attribute of NoDaemonProcess, it is always False.")
    
#     daemon: bool = property(_get_daemon, _set_daemon) # type: ignore
# class NoDaemonPool(multiprocessing.pool.Pool):
#     """
#     A custom Pool that uses NoDaemonProcess instead of the standard Process.
#     """
#     def Process(self, *args, **kwds):
#         proc = super(NoDaemonPool, self).Process(*args, **kwds)
#         proc.__class__ = NoDaemonProcess
#         return proc

# # -- dispatch
# def dispatch(
#         payloads: List[Dict[str, Any]],
#         dispatch_mode: str = "parallel",
#         workers: int = 4,
# ) -> None:
#     """
#     The Command Entry Point.
#     """
        
#     # ------------------------------------------------

#     # 
#     if not payloads:
#         print("[DISPATCH] | No experiments to dispatch.")
#         return

#     # Ensure workers is at least 1 if not specified
#     num_procs = workers if workers and workers > 0 else 1
    
#     if dispatch_mode == "sequential" or num_procs == 1:
#         print(f"[DISPATCH] | Sequential Mode: Debugging on 1 process.")
#         # Sequential
#         for pl in payloads:
#             run_worker_wrapper(pl)
#     else:
#         # 2. DISPATCH EXECUTION
#         print(f"[DISPATCH] | Dispatching {len(payloads)} Tactical Units...")
#         print(f"[DISPATCH] | Parallel Mode: Utilizing {num_procs} processes.")
#         # Parallel: Using 'spawn' is safer for CUDA/Multiprocessing stability
#         with NoDaemonPool(processes=num_procs) as pool:
#             pool.map(run_worker_wrapper, payloads)

#     print(f"{dispatch_mode} runs complete.")

# def run_with_semaphore(payload: Dict[str, Any], semaphore: multiprocessing.synchronize.Semaphore):
#     """
#     Top-level wrapper function. 
#     It MUST be defined at the module level (not inside 'dispatch') to be picklable 
#     by the 'spawn' multiprocessing context.
#     """
#     try:
#         run_worker_wrapper(payload)
#     except Exception as e:
#         print(f"CRITICAL WORKER FAILURE: {e}")
#         traceback.print_exc()
#     finally:
#         # Vital: Release the slot so the next job can start
#         semaphore.release()

# def dispatch(
#         payloads: List[Dict[str, Any]],
#         dispatch_mode: str = "parallel",
#         workers: int = 4,
# ) -> None:
#     """
#     The Command Entry Point.
#     """
    
#     # ------------------------------------------------

#     if not payloads:
#         print("[DISPATCH] | No experiments to dispatch.")
#         return

#     # Ensure workers is at least 1 if not specified
#     num_procs = workers if workers and workers > 0 else 1
    
#     if dispatch_mode == "sequential" or num_procs == 1:
#         print(f"[DISPATCH] | Sequential Mode: Debugging on 1 process.")
#         for pl in payloads:
#             run_worker_wrapper(pl)
#     else:
#         # 2. DISPATCH EXECUTION
#         print(f"[DISPATCH] | Dispatching {len(payloads)} Tactical Units...")
#         print(f"[DISPATCH] | Parallel Mode: Utilizing {num_procs} processes (Spawn Context).")
        
#         # We use the 'spawn' context explicitly to avoid Deadlocks/Zombies caused by 'fork'
#         # when CUDA or Locks are involved.
#         ctx = multiprocessing.get_context("spawn")
        
#         # We use a Semaphore to limit the number of active processes to 'workers'
#         semaphore = ctx.Semaphore(num_procs)
#         processes = []

#         for pl in payloads:
#             # Acquire a slot (blocks if we have reached the limit)
#             semaphore.acquire()
            
#             p = ctx.Process(target=run_with_semaphore, args=(pl, semaphore))
#             # Standard Processes are NOT daemons by default, so they can spawn 
#             # their own children (DataLoaders) safely.
#             p.start()
#             processes.append(p)

#         # Wait for all processes to finish
#         for p in processes:
#             p.join()

#     print(f"{dispatch_mode} runs complete.")

# # -- dispatch
# def dispatch(
#         payloads: List[Dict[str, Any]],
#         dispatch_mode: str = "parallel",
#         workers: int = 4,
# ) -> None:
#     """
#     The Command Entry Point.
#     """
        
#     # ------------------------------------------------

#     # 
#     if not payloads:
#         print("[DISPATCH] | No experiments to dispatch.")
#         return

#     # Ensure workers is at least 1 if not specified
#     num_procs = workers if workers and workers > 0 else 1
    
#     if dispatch_mode == "sequential" or num_procs == 1:
#         print(f"[DISPATCH] | Sequential Mode: Debugging on 1 process.")
#         # Sequential
#         for pl in payloads:
#             run_worker_wrapper(pl)
#     else:
#         # 2. DISPATCH EXECUTION
#         print(f"[DISPATCH] | Dispatching {len(payloads)} Tactical Units...")
#         print(f"[DISPATCH] | Parallel Mode: Utilizing {num_procs} processes.")
#         # Parallel: Using 'spawn' is safer for CUDA/Multiprocessing stability
#         import multiprocessing
#         ctx = multiprocessing.get_context('spawn')
#         with ctx.Pool(num_procs) as p:
#             p.map(run_worker_wrapper, payloads)

#     print(f"{dispatch_mode} runs complete.")
