#!/bin/bash

# Stop on error (optional, remove if you want to keep going even if one fails)
# set -e 

echo "Launching all Slurm jobs..."


sbatch src/bash/S5b_D_Denoising_Orientation_Sensitivity.slurm
# sbatch src/bash/S1d_Segmentation_Wavelets_Baseline.slurm
# sbatch src/bash/S1a_FINE_TUNE_Denoising_Baseline.slurm
# sbatch src/bash/S1b_FINE_TUNE_Segmentation_Baseline.slurm
# sbatch src/bash/S1b_TRAIN_Segmentation_Baseline.slurm











# # --- Group 0: Profiling ---
# sbatch src/bash/S0a_System_Profiling_to_denoising.slurm
# sbatch src/bash/S0b_System_Profiling_to_segmentation.slurm
# sbatch src/bash/S0c_System_Profiling_to_denoising_EXTERNAL.slurm
# sbatch src/bash/S0d_System_Profiling_to_segmentation_EXTERNAL.slurm

# # --- Group 1: Baselines ---
# sbatch src/bash/S1a_FINE_TUNE_Denoising_Baseline.slurm
# sbatch src/bash/S1a_TEST_Denoising_Baseline.slurm
# # sbatch src/bash/S1b_FINE_TUNE_Segmentation_Baseline.slurm
# # sbatch src/bash/S1b_TRAIN_Segmentation_Baseline.slurm
# sbatch src/bash/S1c_Denoising_Wavelets_Baseline.slurm
# # sbatch src/bash/S1d_Segmentation_Wavelets_Baseline.slurm

# # --- Group 2: Ablation ---
# sbatch src/bash/S2a_Denoising_Scattering_Internal_Ablation.slurm
# # sbatch src/bash/S2b_Segmentation_Scattering_Internal_Ablation.slurm

# # --- Group 3: Structure Shuffling ---
# sbatch src/bash/S3a_Denoising_Structure_Shuffling.slurm
# # sbatch src/bash/S3b_Segmentation_Structure_Shuffling.slurm

# # --- Group 4: Regularization ---
# sbatch src/bash/S4a_Denoising_Phase_Regularization.slurm
# sbatch src/bash/S4b_Segmentation_Phase_Regularization.slurm

# # --- Group 5: Sensitivity Studies ---
# sbatch src/bash/S5a_D_Denoising_Scale_Sensitivity.slurm
# sbatch src/bash/S5a_S_Segmentation_Scale_Sensitivity.slurm
# sbatch src/bash/S5b_D_Denoising_Orientation_Sensitivity.slurm
# sbatch src/bash/S5b_S_Segmentation_Orientation_Sensitivity.slurm
# sbatch src/bash/S5c_D_Denoising_Slant_Sensitivity.slurm
# sbatch src/bash/S5c_S_Segmentation_Slant_Sensitivity.slurm
# sbatch src/bash/S5d_D_Denoising_Capacity_Sensitivity.slurm
# sbatch src/bash/S5d_S_Segmentation_Capacity_Sensitivity.slurm
# sbatch src/bash/S5e_D_Denoising_Gating_Sensitivity.slurm
# sbatch src/bash/S5e_S_Segmentation_Gating_Sensitivity.slurm

# # --- Group 6: Data Efficiency ---
# sbatch src/bash/S6a_Denoising_Data_Efficiency.slurm
# sbatch src/bash/S6b_Segmentation_Data_Efficiency.slurm

# # --- Group 8: Robustness & Stability ---
# # sbatch src/bash/S8a_Denoising_Robustness.slurm
# # sbatch src/bash/S8b_Denoising_Stability.slurm

echo "All jobs submitted successfully!"