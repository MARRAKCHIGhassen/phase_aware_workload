#!/bin/bash
# run_campaign.sh

# 1. Cleanup previous outputs
rm -rf ./tests_output

echo "=========================================================="
echo "🚀 LAUNCHING STRESS CAMPAIGN"
echo "   - Config: stress_campaign.yaml"
echo "   - Execution: Module Mode (python -m cloud_launcher)"
echo "=========================================================="

# 2. CRITICAL: Add 'src' to PYTHONPATH
# This allows Python to resolve 'cloud_launcher' as a package
export PYTHONPATH=$PYTHONPATH:$(pwd)/src

# 3. Execute using the existing __main__.py
# The -m flag tells Python to run the library as a script, 
# resolving the relative imports correctly.
python -m cloud_launcher --campaign tests/stress_campaign.yaml 2>&1 | tee -a output_stress_campaign

# 4. Verify Results
if [ -d "./tests_output/DeepOps_Ultimate_Stress/Grid_Scaling" ]; then
    echo ""
    echo "✅ Campaign Finished Successfully."
    
    # Check folder separation (Verification)
    SEED_DIR=$(find ./tests_output -type d -name "seed_1001" | head -n 1)
    if [ -n "$SEED_DIR" ]; then
        echo "📂 Verifying Separation in: $SEED_DIR"
        if [ -d "$SEED_DIR/checkpoints" ] && [ -d "$SEED_DIR/logs" ]; then
            echo "   [OK] 'checkpoints/' found."
            echo "   [OK] 'logs/' found."
        else
            echo "   [FAIL] Sub-directories missing."
        fi
    fi
else
    echo ""
    echo "❌ Execution Failed. Check error logs above."
    exit 1
fi