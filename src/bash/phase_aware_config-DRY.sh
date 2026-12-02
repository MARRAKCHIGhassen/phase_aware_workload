#!/bin/bash
# phase_aware_config.sh

echo "=========================================================="
echo "🚀 LAUNCHING STRESS CAMPAIGN"
echo "   - Config: phase_aware.yaml"
echo "   - Execution: Module Mode (python -m cloud_launcher)"
echo "=========================================================="

# 2. CRITICAL: Add 'src' to PYTHONPATH
# This allows Python to resolve 'cloud_launcher' as a package
export PYTHONPATH=$PYTHONPATH:$(pwd)/src

# 3. Execute using the existing __main__.py
# The -m flag tells Python to run the library as a script, 
# resolving the relative imports correctly.
python -m cloud_launcher --config $(pwd)/configs/phase_aware-dry.yaml 2>&1 | tee -a $(pwd)/output_phase_aware_config.log

# 4. Verify Results
if [ -d "$(pwd)../Runs/Phase_Aware_Scattering_2026/" ]; then
    echo ""
    echo "[OK] Campaign Runs folder configuration suceeseded."
else
    echo ""
    echo "[FAIL] Campaign Runs folder configuration failed."
    exit 1
fi
if [ -d "$(pwd)../Results/Phase_Aware_Scattering_2026/" ]; then
    echo ""
    echo "[OK] Campaign Results folder configuration suceeseded."
else
    echo ""
    echo "[FAIL] Campaign Results folder configuration failed."
    exit 1
fi
if [ -d "$(pwd)../Models/Phase_Aware_Scattering_2026/" ]; then
    echo ""
    echo "[OK] Campaign Models folder configuration suceeseded."
else
    echo ""
    echo "[FAIL] Campaign Models folder configuration failed."
    exit 1
fi
if [ -d "$(pwd)../Plots/Phase_Aware_Scattering_2026/" ]; then
    echo ""
    echo "[OK] Campaign Plots folder configuration suceeseded."
else
    echo ""
    echo "[FAIL] Campaign Plots folder configuration failed."
    exit 1
fi
if [ -d "$(pwd)../Data/" ]; then
    echo ""
    echo "[OK] Data folder exists."
else
    echo ""
    echo "[FAIL] Data folder doesn't exist."
    exit 1
fi
