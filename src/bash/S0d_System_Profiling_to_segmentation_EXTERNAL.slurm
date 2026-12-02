#!/bin/bash

#SBATCH --job-name=S0d_System_Profiling_to_segmentation_EXTERNAL
#SBATCH --output=slurm_logs/S0d_System_Profiling_to_segmentation_EXTERNAL/%x-%j.out
#SBATCH --error=slurm_logs/S0d_System_Profiling_to_segmentation_EXTERNAL/%x-%j.err
#SBATCH --mail-user=ghassen.marrakchi@lipn.univ-paris13.fr
#SBATCH --mail-type=BEGUIN,FAIL,END
#SBATCH --nodes=1                      # Force all 4 GPUs on one node (crucial for mp.spawn)
#SBATCH --ntasks=1                     # Run 1 Manager script (Python handles the 4 workers)
#SBATCH --cpus-per-task=20             # 5 cores × 4 workers
#SBATCH --gpus=2                       # Allocates 2 GPUs
#SBATCH --partition=GPU-A100

# 1. Environment
module purge
# Use the exact module path you provided in your upload
module load /softs/modules/cuda/12.8.1_570.124.06 

# 2. Setup Logs
mkdir -p slurm_logs  # Prevents 'directory not found' errors

# 3. Navigate to Project Root (CRITICAL)
# Ensure we are in the folder containing 'setup.py' or 'pyproject.toml'
cd /nfs/homes/ghassen.marrakchi/Scripts/phase_aware_final

# 4. ACTIVATE ENVIRONMENT (The Step You Wanted)
source /nfs/homes/ghassen.marrakchi/Environments/ENV-Phase_Scat/bin/activate
# unset CUDA_VISIBLE_DEVICES

# 5. Force Re-Install
# echo "--- Ensuring Package is Installed ---"
# pip install -e .[dev] --no-deps

# 6. Debug Prints (Verify it worked)
echo "--- Debug Info ---"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"
echo "Active Python: $(which python)"
pip list | grep phase_aware
echo "------------------"

# 7. Run Script
# -u is MANDATORY to see python logs in real-time
# We use 'python' directly, NOT 'srun', because your script manages the multiprocessing.
start=$(date +%s)
python -u -m phase_aware \
    --study ../../Runs/Phase_Aware_Scattering_2026/S0d_System_Profiling_to_segmentation_EXTERNAL/Study.yaml
end=$(date +%s)
echo "Execution time: $((end - start)) seconds"