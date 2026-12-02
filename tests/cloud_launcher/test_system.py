# tests/integration/test_system.py
import unittest
import sys
import os
import shutil
import tempfile
import yaml
import argparse
from unittest.mock import patch

# Ensure src is in python path
sys.path.insert(0, os.path.abspath("src"))

from cloud_launcher._cli import commands
from cloud_launcher.constants import RESULTS_FILE_NAME

class TestSystem(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.config_path = os.path.join(self.test_dir, "exp.yaml")

        # A "Hello World" Configuration
        self.config = {
            "meta": {
                "project": "IntegrationTest",
                "study_name": "SanityCheck",
                "exp_id": "000"
            },
            "paths": {
                "root_output": self.test_dir
            },
            "execution": {
                "seeds": [123],
                "log_mode": "normal",
                "num_workers": 0,
                "dispatch": "sequential", 
                "cuda": False
            },
            "core": {
                "pattern": "supervised", 
                "data": {
                    "train": {"id": "synthetic", "params": {"size": 20}},
                    "val":   {"id": "synthetic", "params": {"size": 10}}
                },
                "models": {
                    "main": {"id": "mlp", "params": {"in_features": 10}}
                },
                "optimizer": {
                    "main": {"id": "adam", "params": {"lr": 0.01}}
                },
                "loss": {
                    "main": {"id": "mse", "params": {}}
                },
                "training": {
                    "max_epochs": 1
                }
            }
        }
        
        with open(self.config_path, 'w') as f:
            yaml.dump(self.config, f)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_launch_experiment_end_to_end(self):
        """
        Simulates: python main.py --exp exp.yaml
        """
        args = argparse.Namespace(
            exp=self.config_path,
            # Defaults usually handled by argparse
            root_output=None, log=None, results=None, run=None, data=None, models=None, plots=None,
            seeds=None, num_workers=None, dispatch=None, run_cuda=None, save_loss=None,
            save_metrics=None, save_checkpoints=None, save_plots=None, save_every=None,
            log_mode=None, log_interval=None, set=None
        )

        # FIX: Patch 'commands.dispatch', NOT 'launcher.dispatch'.
        # commands.py has already imported 'dispatch', so we must patch the name in that module.
        with patch("cloud_launcher._cli.commands.dispatch") as mock_dispatch:
            
            # Define side_effect to actually run the code (synchronously)
            # This allows us to verify artifacts without spawning separate processes
            from cloud_launcher.core.run import run_worker_wrapper
            def side_effect(payloads, mode, workers):
                print(f"[TEST SIDE EFFECT] Running {len(payloads)} payloads...")
                for p in payloads:
                    run_worker_wrapper(p)
            mock_dispatch.side_effect = side_effect

            # LAUNCH
            commands.launch_exp(args)

        # VERIFY ARTIFACTS
        # We search recursively because uniformize_paths might resolve symlinks or absolute paths
        found_results = False
        for root, dirs, files in os.walk(self.test_dir):
            if RESULTS_FILE_NAME in files:
                found_results = True
                break
        
        self.assertTrue(found_results, f"Results file ({RESULTS_FILE_NAME}) was not generated in {self.test_dir}")

if __name__ == "__main__":
    unittest.main()