#!/bin/bash
# phase_aware_studies.sh

# set -Eeuo pipefail

echo "=========================================================="
echo "🚀 LAUNCHING CAMPAIGN"
echo "   - Config: phase_aware.yaml"
echo "   - Execution: Module Mode (python -m cloud_launcher)"
echo "=========================================================="

# 1. Get the directory where the script actually lives
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# 2. CRITICAL: Add 'src' to PYTHONPATH
# This allows Python to resolve 'cloud_launcher' as a package
if [ -z "$PYTHONPATH" ]; then
    export PYTHONPATH="${SCRIPT_DIR}/src"
else
    export PYTHONPATH="$PYTHONPATH:${SCRIPT_DIR}/src"
fi

# 3. CONFIGURATION
DIR_1="${SCRIPT_DIR}/../../Runs/"

# Other directories to compare against dir_1
OTHER_DIRS=(
  "$(pwd)/../../Runs/"
  "$(pwd)/../../Results/"
  "$(pwd)/../../Models/"
  "$(pwd)/../../Plots/"
)

# Command to run per subdirectory (example)
RUN_CMD_TEMPLATE=(
  python
  -m
  cloud_launcher
  --study
  "__YAML__"
)

# FUNCTIONS
count_subdirs() {
  local dir="$1"
  find "$dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l
}

fatal() {
  echo "ERROR: $1" >&2
  exit 1
}

warn() {
  echo "WARNING: $1" >&2
}

info() {
  echo "INFO: $1"
}

find_yaml() {
  local dir="$1"
  mapfile -t yamls < <(find "$dir" -maxdepth 1 -type f \( -name "*.yml" -o -name "*.yaml" \))

  if [[ "${#yamls[@]}" -eq 0 ]]; then
    return 1
  elif [[ "${#yamls[@]}" -gt 1 ]]; then
    echo "MULTIPLE"
    return 2
  else
    echo "${yamls[0]}"
    return 0
  fi
}

run_with_yaml() {
  local yaml="$1"
  local cmd=()

  for arg in "${RUN_CMD_TEMPLATE[@]}"; do
    if [[ "$arg" == "__YAML__" ]]; then
      cmd+=("$yaml")
    else
      cmd+=("$arg")
    fi
  done

  echo "INFO: Running: ${cmd[*]}"
  "${cmd[@]}" 2>&1 | tee -a "$(pwd)/output_phase_aware_study.log"
}

# 4. Verify Runs/ exists
if [[ ! -d "$DIR_1" ]]; then
  fatal "Directory '$DIR_1' does not exist."
fi
info "Directory '$DIR_1' exists."

# 5. Initial subdir check
subdir_count_initial=$(count_subdirs "$DIR_1")
if [[ "$subdir_count_initial" -eq 0 ]]; then
  info "No subdirectories found — launching configuration."
  sh $(pwd)/phase_aware_config.sh

else
  info "All or some of the studies are already initialized."
fi

# 6. Post-configuration checks
subdir_count_final=$(count_subdirs "$DIR_1")
if [[ "$subdir_count_final" -eq 0 ]]; then
  fatal "Configuration failed: '$DIR_1' still has no subdirectories."
fi

info "'$DIR_1' has $subdir_count_final subdirectories."

# 7. Check other directories
for dir in "${OTHER_DIRS[@]}"; do
  if [[ ! -d "$dir" ]]; then
    warn "Directory '$dir' does not exist — skipping."
    continue
  fi

  count=$(count_subdirs "$dir")

  if [[ "$count" -eq 0 ]]; then
    warn "Directory '$dir' has no subdirectories."
    continue
  fi

  if [[ "$count" -ne "$subdir_count_final" ]]; then
    fatal "Mismatch: '$dir' has $count subdirs, expected $subdir_count_final."
  fi

  info "'$dir' matches expected subdirectory count."
done

info "Full successful configuration."

# 8. Loop over dir_1 subdirectories and run command
for subdir in "$DIR_1"/*/; do
  [[ -d "$subdir" ]] || continue

  yaml_file=$(find_yaml "$subdir")
  rc=$?

  if [[ $rc -eq 1 ]]; then
    warn "No YAML file found in '$subdir' — skipping."
    continue
  elif [[ $rc -eq 2 ]]; then
    fatal "Multiple YAML files found in '$subdir'."
  fi

  info "Processing '$subdir' with YAML file '$yaml_file'"
  run_with_yaml "$yaml_file"
done

info "All tasks completed successfully."
