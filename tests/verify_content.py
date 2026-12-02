# tests/verify_content.py
import sys
import os
import yaml

def check(condition, message):
    if condition:
        print(f"✅ {message}")
    else:
        print(f"❌ {message}")
        sys.exit(1)

# 1. Load the generated Experiment 000 (Should have lr=0.01)
exp_0_path = "test_outputs/VerificationProject/Study_Alpha/000/Experiment.yaml"
if not os.path.exists(exp_0_path):
    print(f"❌ File not found: {exp_0_path}")
    sys.exit(1)

with open(exp_0_path, 'r') as f:
    exp0 = yaml.safe_load(f)

# 2. Verify Inheritance (Campaign Global -> Experiment)
# In test_campaign.yaml, we set num_workers: 1 in globals
check(exp0['execution']['num_workers'] == 1, "Inheritance: num_workers == 1")
check(exp0['execution']['dispatch'] == "external", "Inheritance: dispatch == external")

# 3. Verify Grid Injection (Grid -> Experiment)
# Exp 000 should have the first value in the grid: lr=0.01
lr_0 = exp0['core']['training']['optimizer']['lr']
check(lr_0 == 0.01, f"Grid Injection: Exp 000 lr is {lr_0} (Expected 0.01)")

# 4. Verify Metadata
check(exp0['meta']['study_name'] == "Study_Alpha", "Metadata: study_name correct")

# 5. Verify Path Resolution
# The 'run' path should match the experiment folder
expected_run_path = os.path.abspath("test_outputs/VerificationProject/Study_Alpha/000")
check(exp0['paths']['run'] == expected_run_path, "Paths: run path matches absolute folder")

# 6. Check Exp 001 (Should have lr=0.001)
exp_1_path = "test_outputs/VerificationProject/Study_Alpha/001/Experiment.yaml"
with open(exp_1_path, 'r') as f:
    exp1 = yaml.safe_load(f)
lr_1 = exp1['core']['training']['optimizer']['lr']
check(lr_1 == 0.001, f"Grid Injection: Exp 001 lr is {lr_1} (Expected 0.001)")

print("\nContent Verification Passed!")