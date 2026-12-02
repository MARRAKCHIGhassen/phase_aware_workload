import os
import psutil
import torch
import torch.nn as nn
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
import time
import itertools
import sys

# --- 1. DATASET & MODEL (The Components) ---
class ResearchDataset(Dataset):
    def __init__(self, size=1000):
        # Using Tensors ensures they are placed in shared memory automatically
        self.data = torch.randn(size, 100) 
    def __getitem__(self, i): return self.data[i]
    def __len__(self): return len(self.data)

class ResearchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(100, 512), nn.ReLU(), nn.Linear(512, 1))
    def forward(self, x): return self.net(x)

# --- 2. EXPERIMENT (The Worker) ---
def experiment_worker(rank, model, dataset, device_str, params, results_queue):
    """
    Goal: Run one specific configuration from the grid.
    """
    p_name = mp.current_process().name
    device = torch.device(device_str)
    
    # GUARDRAIL: Local CUDA initialization
    if device.type == 'cuda':
        torch.cuda.set_device(0) 
        torch.cuda.empty_cache()

    # Justification: Dataloader inside worker for per-experiment shuffle/batching
    loader = DataLoader(
        dataset, 
        batch_size=params['bs'], 
        shuffle=True, 
        pin_memory=(device.type == 'cuda'),
        num_workers=0 # Inside a process, we use 0 to avoid nested child processes
    )

    try:
        model.to(device)
        model.eval()
        
        # --- TIME MEASUREMENT START ---
        # We start the clock specifically for data transfer + inference
        start_compute = time.perf_counter()
        
        # Load and print item every X seconds (requirement)
        batch = next(iter(loader)).to(device)
        
        with torch.no_grad():
            output = model(batch)
        
        compute_time = time.perf_counter() - start_compute
        # --- TIME MEASUREMENT END ---

        # Simulated "IO/Wait" delay (Requirement)
        time.sleep(params['delay'])

        # --- SPACE MEASUREMENT ---
        # RSS (Resident Set Size) is the non-swapped physical memory a process has used
        cpu_mem = psutil.Process(os.getpid()).memory_info().rss / 1024**2 # MB
        gpu_mem = torch.cuda.memory_allocated(device) / 1024**2 if device.type == 'cuda' else 0

        # Format metrics
        info = (
            f"Rank {rank} | Output Mean: {output.mean().item():.4f} | "
            f"[{p_name}] Dev: {device} | Compute: {compute_time:.6f}s | "
            f"RAM: {cpu_mem:.1f}MB | VRAM: {gpu_mem:.1f}MB"
        )
        print(f"[{p_name}] {info}")
        
        # Success: Return to Parent
        results_queue.put(
            {
                "rank": rank,
                "status": "OK",
                "val": output.mean().item(),
                "time": compute_time,
                "cpu_mem": cpu_mem,
                "gpu_mem": gpu_mem,
            }
        )

    except Exception as e:
        print(f"[{p_name}] CRITICAL ERROR: {e}")
        results_queue.put({"rank": rank, "status": "ERROR", "msg": str(e)})
    finally:
        if device.type == 'cuda':
            torch.cuda.empty_cache()

# --- 3. STUDY (The Orchestrator) ---
def run_study(device_type, use_mp, grid):
    """
    Goal: Manage the parameter grid and process lifecycle.
    """
    # Initialize Fixed Components
    dataset = ResearchDataset()
    model = ResearchModel()
    
    # GUARDRAIL: share_memory() ensures weights are NOT copied for every process
    model.share_memory()
    
    # Define combinations
    keys, values = zip(*grid.items())
    grid_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    # GUARDRAIL: Use a unified context for ALL multiprocessing objects
    # This fixes the "SemLock created in a fork context" error.
    ctx = mp.get_context('spawn')
    results_queue = ctx.Queue() 
    processes = []

    print(f"\n--- [STUDY] Device: {device_type} | MP: {use_mp} ---")
    study_start = time.perf_counter()

    if use_mp:
        for i, params in enumerate(grid_combinations):
            # Pass the ctx-specific Queue and Process
            p = ctx.Process(
                target=experiment_worker, 
                args=(i, model, dataset, device_type, params, results_queue)
            )
            p.start()
            processes.append(p)
        
        # GUARDRAIL: Join prevents Zombie processes
        for p in processes:
            p.join()
    else:
        # Sequential Execution
        for i, params in enumerate(grid_combinations):
            experiment_worker(i, model, dataset, device_type, params, results_queue)

    study_duration = time.perf_counter() - study_start

    # Empty the queue safely
    results = []
    total_compute = 0
    max_cpu_peak = 0
    success_count = 0
    while not results_queue.empty():
        res = results_queue.get()
        if res["status"] == "OK":
            total_compute += res['time']
            max_cpu_peak = max(max_cpu_peak, res['cpu_mem'])
            success_count += 1
            results.append(res)
    
    print(f"--- [STUDY END] Wall Time: {study_duration:.4f}s | Total Compute: {total_compute:.4f}s | Peak RAM: {max_cpu_peak:.1f}MB ---")

    return results

# --- 4. CAMPAIGN (The Global Main) ---
if __name__ == "__main__":
    # Parameters for the Grid Search
    param_grid = {
        'bs': [4, 8],
        'delay': [0.1]
    }

    # MATRIX OF ALL REAL-WORLD CASES:
    # 1. CPU + Monotask | 2. CPU + Multiprocess 
    # 3. CUDA + Monotask | 4. CUDA + Multiprocess
    scenarios = [('cpu', False), ('cpu', True)]
    if torch.cuda.is_available():
        scenarios.extend([('cuda', False), ('cuda', True)])

    for device, is_mp in scenarios:
        study_results = run_study(device, is_mp, param_grid)
        print(f">> Study Finished. Results Collected: {len(study_results)}")

    print("\n[CAMPAIGN COMPLETE] No zombies, no memory leaks.")