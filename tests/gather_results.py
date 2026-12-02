import torch
import json
import os
import matplotlib.pyplot as plt
from pathlib import Path

# --- CONFIGURATION ---
BASE_PATH = Path("./checkpoints/DeepOps_Ultimate_Stress/Grid_Scaling/000")
RESULTS_PATH = Path("./results/DeepOps_Ultimate_Stress/Grid_Scaling/000")
SUMMARY_FILE = Path("./run_info/DeepOps_Ultimate_Stress/Grid_Scaling/000/final_results.json")

def verify_and_plot():
    seeds = [d.name for d in BASE_PATH.iterdir() if d.is_dir() and d.name.startswith("seed")]
    print(f"Found {len(seeds)} seeds. Starting verification...\n")

    # 1. Checkpoint Integrity Check
    print("--- 1. CHECKPOINT INTEGRITY ---")
    for seed in seeds:
        ckpt_path = BASE_PATH / seed / "last.pth"
        try:
            # Attempt to load the file to ensure it's not truncated
            data = torch.load(ckpt_path, map_location="cpu")
            print(f"✅ {seed}: last.pth is valid. (Epoch: {data['epoch']})")
        except Exception as e:
            print(f"❌ {seed}: last.pth is CORRUPT or truncated. Error: {e}")

    # 2. Final Results Summary
    print("\n--- 2. AGGREGATED SUMMARY ---")
    if SUMMARY_FILE.exists():
        with open(SUMMARY_FILE, 'r') as f:
            summary = json.load(f)
            # Printing the mean/std aggregated by run.py
            print(json.dumps(summary.get("summary", {}), indent=2))
    else:
        print("❌ final_results.json not found. Aggregation failed.")

    # 3. Plotting History (MSE vs MAE)
    print("\n--- 3. PLOTTING HISTORY ---")
    plt.figure(figsize=(12, 5))
    
    for i, seed in enumerate(seeds):
        # Gather all epoch result files
        seed_res_dir = RESULTS_PATH / seed
        # print(f"seed_res_dir = {seed_res_dir} | fpind files {[x[2] for x in os.walk(seed_res_dir)]}")
        val_files = sorted(list(seed_res_dir.glob("*val_results.json")))
        # print(f"seed = {seed} | val_files = {val_files}")
        epochs = []
        mse_loss = []
        mae_val = []

        for f in val_files:
            with open(f, 'r') as json_file:
                res = json.load(json_file)
                # print(res)
                # extract epoch number from filename 'val_results_ep001.json'
                epoch_int = int(f.stem.split('epoch')[-1].split('_')[0])
                epochs.append(epoch_int)
                mse_loss.append(res["loss"]) # MSE is the primary loss
                mae_val.append(res["val_mae"]) # MAE is the metric

        print(f"losses = {mse_loss}")
        print(f"mae = {mae_val}")
        plt.subplot(1, 2, 1)
        plt.plot(epochs, mse_loss, label=f"{seed} (MSE)")
        plt.title("Validation MSE (Loss)")
        plt.xlabel("Epoch")
        
        plt.subplot(1, 2, 2)
        plt.plot(epochs, mae_val, label=f"{seed} (MAE)")
        plt.title("Validation MAE (Metric)")
        plt.xlabel("Epoch")

    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    verify_and_plot()