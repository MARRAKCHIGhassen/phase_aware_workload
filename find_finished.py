import argparse
import os
import json
import glob
import matplotlib.pyplot as plt

# Step 1: Find and sort the files
def collect_statuses(root_dir):
    completed = []
    not_completed = []

    for current_dir, _, files in os.walk(root_dir):
        if "status.json" in files:
            status_path = os.path.join(current_dir, "status.json")

            try:
                with open(status_path, "r") as f:
                    data = json.load(f)
                    status = data.get("status")
            except (json.JSONDecodeError, OSError):
                # If file can't be read or parsed, treat as not completed
                status = None

            # Relative path starting from root_dir
            relative_path = os.path.relpath(status_path, root_dir)

            if status == "COMPLETED":
                completed.append(relative_path)
            else:
                not_completed.append(relative_path)

    return completed, not_completed

if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--path", type=str, required=True)
    args = argparser.parse_args()

    completed_list, other_list = collect_statuses(args.path)

    print("COMPLETED:")
    for path in completed_list:
        print(path)

    print("\nNOT COMPLETED:")
    for path in other_list:
        print(path)