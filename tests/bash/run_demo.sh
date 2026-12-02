#!/bin/bash

# Colors for nice output
GREEN='\033[0;32m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

echo -e "${CYAN}=================================================${NC}"
echo -e "${CYAN}   🚀 STARTING CLOUD LAUNCHER DEMO               ${NC}"
echo -e "${CYAN}=================================================${NC}"

# 1. Cleanup previous runs (optional)
echo -e "\n${GREEN}[1] Cleaning up ./test_outputs directory...${NC}"
rm -rf ./test_outputs

# 2. Run the Experiment
echo -e "\n${GREEN}[2] Launching Experiment (Python)...${NC}"
# We pipe stderr to stdout so we see errors immediately
python ./tests/cloud_launcher/main.py --exp ./tests/demo.yaml 

# Check if python failed
if [ $? -ne 0 ]; then
    echo -e "\n${RED}❌ Execution Failed! Check the logs above.${NC}"
    exit 1
fi

# 3. Locate Results
# The structure is defined in your paths: root/Project/Study/ExpID
RESULT_DIR="./test_outputs/DeepOps_Demo/FirstRun/test_001"
RESULT_FILE="$RESULT_DIR/final_results.json"

echo -e "\n${CYAN}=================================================${NC}"
echo -e "${CYAN}   📊 DEMO RESULTS                               ${NC}"
echo -e "${CYAN}=================================================${NC}"

if [ -f "$RESULT_FILE" ]; then
    echo -e "${GREEN}Found Results at: $RESULT_FILE${NC}"
    echo -e "Content:"
    cat "$RESULT_FILE"
else
    echo -e "⚠️  Results file not found. Did the training finish?"
    # List directory to help debug
    ls -R ./test_outputs
fi

echo -e "\n${CYAN}=================================================${NC}"
echo -e "${GREEN}✅ Demo Complete.${NC}"