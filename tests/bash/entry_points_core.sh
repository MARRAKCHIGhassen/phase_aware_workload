#!/usr/bin/env bash
set -eu  # no pipefail for dash/older bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "[DEBUG] SCRIPT_DIR   = ${SCRIPT_DIR}"
echo "[DEBUG] PROJECT_ROOT = ${PROJECT_ROOT}"

cd "$PROJECT_ROOT"
echo "[DEBUG] PWD          = $(pwd)"
ls configs || echo "[DEBUG] configs/ NOT FOUND"

echo "==[ ENV CHECK ]=============================="
python - << 'EOF'
import sys, torch
print("Python:", sys.version)
print("Torch:", torch.__version__, "CUDA:", torch.cuda.is_available())
EOF
echo

echo "==[ 1. Import sanity ]======================="
python - << 'EOF'
import phase_aware
from phase_aware._cli import parser, commands
from phase_aware._config import config as cfg_mod, io as io_mod, launcher
from phase_aware.core import builders, run, registry
print("OK: core modules import")
EOF
echo

echo "==[ 2. CLI parsing only ]===================="
python - << 'EOF'
from phase_aware._cli.parser import parse_args
args = parse_args(["--master", "configs/debug-phase-aware.yaml", "--workers", "1"])
print("Parsed args:", args)
EOF
echo

echo "==[ 3. Config load + prepare_* ]============="
python - << 'EOF'
from phase_aware._config.io import load_yaml
from phase_aware._config.config import expand_grid, core_exp_construct
from phase_aware._config.modes import MODE_MASTER
from pathlib import Path

cfg, ctype, p = load_yaml("configs/debug-phase-aware.yaml")
print("Config type:", ctype)
if ctype != MODE_MASTER:
    raise SystemExit("Expected a MASTER config for this test.")

# MASTER structure: {meta, defaults, studies:[{template,grid,...}], paths/execution...}
study = cfg["studies"][0]
atoms = expand_grid(study)
print("Number of atomic templates in first study:", len(atoms))

context = cfg["defaults"]
root_dir = Path(cfg.get("paths", {}).get("exec_root", ".")) / cfg["meta"]["project"]
atom0 = atoms[0]
final0 = core_exp_construct(0, atom0, context, root_dir)
print("Atomic config keys:", final0.keys())
print("Atomic meta:", final0.get("meta", {}))
print("Atomic paths:", final0.get("paths", {}))
EOF
echo

echo "==[ 4. Build core components (no train) ]===="
python - << 'EOF'
from phase_aware._config.io import load_yaml
from phase_aware._config.config import expand_grid, core_exp_construct
from phase_aware.core.builders import build_core_components
from pathlib import Path

cfg, ctype, p = load_yaml("configs/debug-phase-aware.yaml")
study = cfg["studies"][0]
atoms = expand_grid(study)
context = cfg["defaults"]
root_dir = Path(cfg.get("paths", {}).get("exec_root", ".")) / cfg["meta"]["project"]
atom0 = atoms[0]
final0 = core_exp_construct(0, atom0, context, root_dir)

core_cfg = final0["core"]
components = build_core_components(core_cfg)
print("Built keys:", list(components.keys()))
print("Data splits:", list(components["data"].keys()))
print("Models:", list(components["models"].keys()))
print("Losses:", list(components["losses"].keys()))
print("Optimizers:", list(components["optimizers"].keys()))
print("Metrics:", list(components["metrics"].keys()))
EOF
echo

echo "==[ 5. One mini-iteration run ]=============="
python - << 'EOF'
from copy import deepcopy
from pathlib import Path
from phase_aware._config.io import load_yaml
from phase_aware._config.config import expand_grid, core_exp_construct
from phase_aware.core.run import run_atomic_experiment

cfg, ctype, p = load_yaml("configs/debug-phase-aware.yaml")
study = cfg["studies"][0]
atoms = expand_grid(study)
context = cfg["defaults"]
root_dir = Path(cfg.get("paths", {}).get("exec_root", ".")) / cfg["meta"]["project"]
atom0 = atoms[0]
final0 = core_exp_construct(0, atom0, context, root_dir)

cfg_small = deepcopy(final0)
cfg_small["core"]["training"]["epochs"] = 1
cfg_small.setdefault("execution", {})
cfg_small["execution"]["seeds"] = [0]

print("Running one tiny atomic experiment in:", cfg_small["paths"]["run_dir"])
run_atomic_experiment(cfg_small)
EOF
echo


echo "All core entry-point tests completed."
