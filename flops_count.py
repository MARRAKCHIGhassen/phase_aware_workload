import torch
import torch.nn as nn
import time
from typing import Tuple, Dict, Any

import os
import yaml

import numpy as np
import matplotlib.pyplot as plt

from pprint import pprint

from phase_aware.core.models.phase_aware_unet import PhaseAwareUNetFactory
from phase_aware.core.models.external_models import SOTAFactory

CAMPAIGN_NAME = "Phase_Aware_Scattering_2026"

CAMPAIGN_DIR_NAME = f"{CAMPAIGN_NAME}"

# Print
number_ast = max((21*2 + 2 + 8) - len(f"DIR : {CAMPAIGN_DIR_NAME}"), 0)//2
print("********************* CAMPAIGN *********************")
print("{0} {1} {2}".format(
    ''.join(['*' for _ in range(number_ast)]),
    CAMPAIGN_NAME,
    ''.join(['*' for _ in range(number_ast)]),
))
print("{0} {1} {2}".format(
    ''.join(['*' for _ in range(number_ast)]),
    f"DIR : {CAMPAIGN_DIR_NAME}",
    ''.join(['*' for _ in range(number_ast)]),
))
print("****************************************************")

# Global roots
ROOT_FOLDER = os.path.join('..', '..')

# Globals
RUNS_FOLDER = os.path.join(ROOT_FOLDER, "Runs")
RESULTS_FOLDER = os.path.join(ROOT_FOLDER, "Results")
PLOTS_FOLDER = os.path.join(ROOT_FOLDER, "Plots")
MODELS_FOLDER = os.path.join(ROOT_FOLDER, "Models")
ANALYSIS_FOLDER = os.path.join(ROOT_FOLDER, "Analysis")

# Campaign roots
CAMPAIGN_RUNS_FOLDER = os.path.join(RUNS_FOLDER, CAMPAIGN_DIR_NAME)
CAMPAIGN_RESULTS_FOLDER = os.path.join(RESULTS_FOLDER, CAMPAIGN_DIR_NAME)
CAMPAIGN_PLOTS_FOLDER = os.path.join(PLOTS_FOLDER, CAMPAIGN_DIR_NAME)
CAMPAIGN_MODELS_FOLDER = os.path.join(MODELS_FOLDER, CAMPAIGN_DIR_NAME)
CAMPAIGN_ANALYSIS_FOLDER = os.path.join(ANALYSIS_FOLDER, CAMPAIGN_DIR_NAME)


# Seed
SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED)

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Plots
plt.rcParams.update({"figure.dpi": 110, "figure.figsize": (10, 4), "axes.grid": True})

print("$$$$$$$$$$$$$$$ STATUS $$$$$$$$$$$$$$$")
print(f"$$ \t> Seed={SEED}")
print(f"$$ \t> Device={DEVICE} {'- CUDA ACTIVATED' if torch.cuda.is_available() else ''}")
print(f"$$ \t> Torch Toolkit={torch.__version__}")
print(f"$$ \t> Cuda={torch.version.cuda}") if torch.cuda.is_available() else None
print("$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$")

# You will need to install this: pip install thop
try:
    from thop import profile as thop_profile
    HAS_THOP = True
except ImportError:
    HAS_THOP = False

from fvcore.nn import FlopCountAnalysis

class ModelProfiler:
    def __init__(self, input_shape: Tuple[int, ...]=(1, 128, 128), device: str = "cuda"):
        self.input_shape = input_shape
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
    def run(self, model: nn.Module) -> Dict[str, Any]:
        model = model.to(self.device).eval()
        dummy = torch.randn((1, *self.input_shape), device=self.device)
        results = {}

        # 1. STATIC STUFF (Parameters)
        results["total_params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
        
        # 2. COMPUTATIONAL STUFF (FLOPs/MACs)
        if HAS_THOP:
            # thop returns (macs, params)
            macs, _ = thop_profile(model, inputs=(dummy,), verbose=False)
            results["gmacs"] = macs / 1e9
            # Note: 1 MAC (Multiply-Accumulate) is roughly 2 FLOPs
            results["gflops_approx"] = (macs * 2) / 1e9 
        else:
            results["gmacs"] = "thop not installed"

        
        flops = FlopCountAnalysis(model, dummy).total()
        results["gflops_fvcore"] = flops / 1e9

        # 3. DYNAMIC STUFF (Latency & Memory)
        # Warmup
        for _ in range(10):
            with torch.no_grad():
                _ = model(dummy)

        if self.device.type == 'cuda':
            torch.cuda.synchronize()
            start_time = time.perf_counter()
            with torch.no_grad():
                for _ in range(100): # Increased to 100 for better stats
                    _ = model(dummy)
            torch.cuda.synchronize()
            end_time = time.perf_counter()
            
            results["latency_ms"] = ((end_time - start_time) * 1000) / 100.0
            results["peak_memory_mb"] = torch.cuda.max_memory_allocated(self.device) / (1024**2)
        else:
            start_time = time.perf_counter()
            with torch.no_grad():
                for _ in range(100):
                    _ = model(dummy)
            end_time = time.perf_counter()
            results["latency_ms"] = ((end_time - start_time) * 1000) / 100.0
            results["peak_memory_mb"] = 0.0

        # 4. ARCHITECTURAL STUFF (Throughput & Sparsity)
        results["throughput_fps"] = 1000.0 / results["latency_ms"]
        
        with torch.no_grad():
            out = model(dummy)
            if isinstance(out, dict): out = next(iter(out.values()))
            results["activation_sparsity"] = (out.abs() < 1e-6).float().mean().item()

        return results
        
print("# ======= M6 ==============")
YAML_FILE_PATH = os.path.abspath(os.path.join(
    CAMPAIGN_RUNS_FOLDER,
    "S2a_Denoising_Scattering_Internal_Ablation",
    "016",
    "Experiment.yaml",
))
with open(YAML_FILE_PATH) as stream:
    try:
        yaml_file = yaml.safe_load(stream)
        pprint(yaml_file)
    except yaml.YAMLError as exc:
        pprint(exc)
        
WEIGHT_PATH = os.path.abspath(os.path.join(
    "S2a_Denoising_Scattering_Internal_Ablation",
    "016",
    "seed_0",
    "attempt_2",
    'epoch200_global005000.pth'
))
print(WEIGHT_PATH)

CONFIG = yaml_file['core']['models']['main']['params']
pprint(CONFIG)

model_init = PhaseAwareUNetFactory(variant_id="phase_aware_u_net_standard", **CONFIG)
model_init.to(DEVICE)
print(model_init)

# 2. Instantiate the Profiler
profiler = ModelProfiler(device=DEVICE)

# 4. Run the profiling suite
stats = profiler.run(model_init)

# 5. Print the results in a clean format
print("\n--- Model Profiling Report ---")
for key, value in stats.items():
    if isinstance(value, float):
        print(f"{key:25}: {value:>10.4f}")
    else:
        print(f"{key:25}: {str(value):>10}")

print("# ======= DNCNN ==============")
YAML_FILE_PATH = os.path.abspath(os.path.join(
    CAMPAIGN_RUNS_FOLDER,
    "S1a_TEST_Denoising_Baseline",
    "000",
    "Experiment.yaml",
))
with open(YAML_FILE_PATH) as stream:
    try:
        yaml_file = yaml.safe_load(stream)
        pprint(yaml_file)
    except yaml.YAMLError as exc:
        pprint(exc)
        
WEIGHT_PATH = os.path.abspath(os.path.join(
    "S1a_TEST_Denoising_Baseline",
    "000",
    "seed_0",
    "attempt_2",
    'epoch200_global005000.pth'
))
print(WEIGHT_PATH)

CONFIG = yaml_file['core']['models']['main']['params']
pprint(CONFIG)

model_init = SOTAFactory(variant_id="dn_cnn", **CONFIG)
model_init.to(DEVICE)
print(model_init)

# 2. Instantiate the Profiler
profiler = ModelProfiler(device=DEVICE)

# 4. Run the profiling suite
stats = profiler.run(model_init)

# 5. Print the results in a clean format
print("\n--- Model Profiling Report ---")
for key, value in stats.items():
    if isinstance(value, float):
        print(f"{key:25}: {value:>10.4f}")
    else:
        print(f"{key:25}: {str(value):>10}")
        
print("# ======= DSWN ==============")
YAML_FILE_PATH = os.path.abspath(os.path.join(
    CAMPAIGN_RUNS_FOLDER,
    "S1c_Denoising_Wavelets_Baseline",
    "000",
    "Experiment.yaml",
))
with open(YAML_FILE_PATH) as stream:
    try:
        yaml_file = yaml.safe_load(stream)
        pprint(yaml_file)
    except yaml.YAMLError as exc:
        pprint(exc)
        
WEIGHT_PATH = os.path.abspath(os.path.join(
    "S1c_Denoising_Wavelets_Baseline",
    "000",
    "seed_0",
    "attempt_3",
    'epoch200_global005000.pth'
))
print(WEIGHT_PATH)

CONFIG = yaml_file['core']['models']['main']['params']
pprint(CONFIG)

model_init = SOTAFactory(variant_id="dswn", **CONFIG)
model_init.to(DEVICE)
print(model_init)

# 2. Instantiate the Profiler
profiler = ModelProfiler(device=DEVICE)

# 4. Run the profiling suite
stats = profiler.run(model_init)

# 5. Print the results in a clean format
print("\n--- Model Profiling Report ---")
for key, value in stats.items():
    if isinstance(value, float):
        print(f"{key:25}: {value:>10.4f}")
    else:
        print(f"{key:25}: {str(value):>10}")
