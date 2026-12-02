import torch
import json
import os
from pathlib import Path

# Update this to your pilot run results folder
RESULTS_DIR = Path("./results/Real_Experiment_Pilot/Grid_001/seed_1001")

def verify_real_metrics():
    print(f"Checking results in: {RESULTS_DIR}")
    
    # 1. Find the latest validation result
    result_files = sorted(list(RESULTS_DIR.glob("*val_results*.json")))
    if not result_files:
        print("❌ No results found. Ensure your pattern is calling save_metric_results.")
        return

    latest_file = result_files[-1]
    with open(latest_file, 'r') as f:
        data = json.load(f)
        print(f"\n--- Metrics from {latest_file.name} ---")
        
        # Check for presence and sanity of new metrics
        expected_keys = ["psnr", "ssim", "sparsity_hoyer", "energy_decay"]
        for key in data:
            val = data[key]
            status = "✅" if val is not None and not torch.isnan(torch.tensor(val)) else "❌"
            print(f"{status} {key}: {val}")

    # 2. Check Aggregation
    summary_path = RESULTS_DIR.parent / "final_results.json"
    if summary_path.exists():
        with open(summary_path, 'r') as f:
            summary = json.load(f)
            print("\n--- Aggregation Check ---")
            print(f"Seeds aggregated: {list(summary['seeds'].keys())}")
    else:
        print("\n❌ Aggregated final_results.json missing.")

if __name__ == "__main__":
    verify_real_metrics()