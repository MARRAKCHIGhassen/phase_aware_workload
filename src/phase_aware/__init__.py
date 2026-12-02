# -*- coding: utf-8 -*-
"""
End-to-end experimental framework for phase-aware, scattering-inspired
encoder–decoder architectures with DT-CWT backbones.

This project implements and evaluates a family of U-Net–style models that:
    1) Replace standard CNN encoders with scattering-inspired wavelet encoders
        (wavelet + modulus + scale-dependent smoothing) to better control
        invariance and spatial localization.
    2) Use the Dual-Tree Complex Wavelet Transform (DT-CWT) as an
        approximately invertible multiscale backbone for down- and up-sampling,
        instead of non-invertible pooling/strided convolutions.
    3) Introduce phase-aware skip connections: complex wavelet coefficients are
        decomposed into magnitude and phase, which are used to gate decoder
        features and explicitly exploit geometric information encoded in phase.
    4) Optionally regularize phase fields (smoothness and cross-scale alignment)
        to encourage coherent, interpretable phase structures.

The framework supports:
    - Denoising experiments on BSD400/BSD68 (grayscale, Gaussian noise).
    - Segmentation experiments on ISIC 2018 (RGB, lesion masks).
    - A full ablation ladder:
        * U-Net baseline (M1)
        * Canonical scattering encoder (M2)
        * Scattering-inspired encoder without DT-CWT (M3)
        * Scattering-inspired + DT-CWT with real skips (M4)
        * Scattering-inspired + DT-CWT with magnitude-only skips (M5)
        * Scattering-inspired + DT-CWT with phase-aware gating (M6, main model)
    - Phase shuffling ablations (M7a/b/c) to test the importance of spatially
    aligned phase and magnitude.
    - Phase-regularized variants (M8) to study the impact of explicit
    phase-aware regularization.
    - Wavelet baselines (DT-CWT U-Net, DWT Wavelet U-Net) and external SOTA
    models (DnCNN, SwinIR for denoising; TransUNet, SwinUnet for segmentation).
    - Robustness and inductive-bias studies:
        * Performance across noise levels (σ = 15, 25, 50).
        * Rotation robustness at test time.
        * Low-data regimes (varying train subset fractions).
        * Hyperparameter sensitivity (number of scales J, base_channels, gating
        kernel size).

Training protocol (implied by the configuration):
    - Optimizer: Adam with standard betas for all models.
    - Fixed epoch budgets per task (e.g., 200 epochs for denoising,
    100–150 for segmentation).
    - For each (model, learning rate, seed) triple:
        * Train for the full epoch budget.
        * Track validation PSNR (denoising) or Dice (segmentation) at each epoch.
        * Keep the checkpoint with the best validation metric.
    - For each model family, select the learning rate that yields the best
    validation performance and report test metrics at that setting.
    - All main results are averaged over multiple random seeds to report
    mean ± standard deviation.

The goal of this implementation is to provide a reproducible, configurable
platform for:
    - Comparing scattering-inspired, DT-CWT–based encoder–decoders to strong
    CNN and wavelet baselines.
    - Isolating the roles of invariance (scattering structure), invertibility
    (DT-CWT pooling), and phase (phase-aware gating) via systematic ablations.
    - Generating the quantitative tables and qualitative visualizations
    required for our ICML/NeurIPS submission.
"""

# -------------------------------------------------------------------------------------------------------------------

_PACKAGE_NAME = __name__

# -------------------------------------------------------------------------------------------------------------------

# __all__ = []
