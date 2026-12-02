import argparse
import os
import json
import glob
import matplotlib.pyplot as plt

argparser = argparse.ArgumentParser()
argparser.add_argument("--path", type=str, required=True)
args = argparser.parse_args()

# Step 1: Find and sort the files
train_files = sorted(glob.glob(os.path.abspath(os.path.join(args.path, "*_train_results.json"))))
val_files = sorted(glob.glob(os.path.abspath(os.path.join(args.path, "*_val_results.json"))))

# Step 2: Read the "loss" values
train_losses = []
val_losses = []

for file in train_files:
    with open(file, 'r') as f:
        data = json.load(f)
        train_losses.append(data.get("loss"))

for file in val_files:
    with open(file, 'r') as f:
        data = json.load(f)
        val_losses.append(data.get("loss"))

with open(os.path.abspath(os.path.join(args.path, "final_results.json")), 'r') as f:
    data = json.load(f)
    final_result_loss = data.get("loss")
    final_result_best_score = data.get("best_score")

with open(os.path.abspath(os.path.join(args.path, "test_results.json")), 'r') as f:
    data = json.load(f)
    test_result_loss = data.get("loss")

# Step 3: Print the lists
print("Final result loss:", final_result_loss)
print("Final result best score:", final_result_best_score)
print("Test result loss:", test_result_loss)
print("Train Losses:", train_losses)
print("Validation Losses:", val_losses)


# Step 4: Create and show plots
plt.figure(figsize=(10, 5))

plt.subplot(1, 1, 1)
plt.plot(train_losses, label="Train", color="blue")
plt.plot(val_losses, label="Validation", color="orange")
plt.title("Validation Loss")
plt.xlabel("File Index")
plt.ylabel("Loss | Train and Validation")
plt.legend()

# plt.subplot(1, 2, 2)
# plt.plot(test_losses)
# plt.title("Test Loss")
# plt.xlabel("File Index")
# plt.ylabel("Loss")

plt.tight_layout()
plt.show()
