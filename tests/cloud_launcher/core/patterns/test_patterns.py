# tests/unit/test_patterns.py
import unittest
from unittest.mock import MagicMock, patch
import sys
import os
import tempfile
import shutil
import torch
from typing import Any 


# 1. Setup Path
# Ensure 'src' is in python path so we can import cloud_launcher
sys.path.insert(0, os.path.abspath("src"))

# 2. Mock External Dependencies (Optional but recommended for speed/isolation)
# We mock 'torchmetrics' and 'tensorboard' to avoid needing them installed or writing huge logs
sys.modules["torchmetrics"] = MagicMock()
sys.modules["torch.utils.tensorboard"] = MagicMock()
sys.modules["torch.utils.tensorboard.writer"] = MagicMock()

# -------------------------------------------------------------------------
# CRITICAL: We do NOT mock 'cloud_launcher.utils._internal.core'.
# We use the REAL definition of ElementSpec so that isinstance() checks pass.
# -------------------------------------------------------------------------

# 3. Imports
# Adjust based on your exact structure
from cloud_launcher.core.patterns.supervised_pattern import SupervisedPattern

class TestPatterns(unittest.TestCase):
    """
    Unit tests for the Runtime Layer (Patterns).
    Simulates a training loop to ensure logic flow is correct.
    """

    def setUp(self):
        # Create a temporary directory for the run artifacts (logs, checkpoints)
        self.test_dir = tempfile.mkdtemp()
        
        # Simple Dummy Data (Batch Size 2, 5 features)
        self.dummy_input = torch.randn(2, 5)
        self.dummy_target = torch.randn(2, 1)
        # Loader yields a single batch
        self.dummy_loader = [(self.dummy_input, self.dummy_target)]

        # Dummy Model
        self.model = torch.nn.Linear(5, 1)
        
        # Dummy Loss
        self.loss_fn = torch.nn.MSELoss()
        
        # Dummy Optimizer
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)

    def tearDown(self):
        # Clean up the temp directory
        shutil.rmtree(self.test_dir)

    def test_supervised_lifecycle_flow(self):
        """
        Verifies that SupervisedPattern can run fit() and test() without crashing.
        """
        # 1. Instantiate Pattern
        pattern = SupervisedPattern(
            models=self.model, # Passing single model (will be wrapped in {'main': ...})
            loss=self.loss_fn,
            optimizer=self.optimizer,
            run_dir=self.test_dir,
            max_epochs=1,
            device="cpu", # Force CPU for testing
            metrics_train=MagicMock(), # Mock metrics
            metrics_val=MagicMock(),
            metrics_test=MagicMock()
        )

        # 2. Run FIT (Train + Val)
        # This calls: training_step -> validation_step -> save_checkpoint -> on_train_end
        try:
            pattern.fit(
                train_loader=self.dummy_loader,
                val_loader=self.dummy_loader
            )
        except Exception as e:
            self.fail(f"pattern.fit() raised an exception: {e}")

        # 3. Verify Artifacts Created
        # BasePattern should have created 'last.pth' and 'epoch001_global000001.pth'
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "last.pth")))

        # 4. Run TEST
        # This calls: test_step -> save_artifacts
        try:
            pattern.test(test_loader=self.dummy_loader)
        except Exception as e:
            self.fail(f"pattern.test() raised an exception: {e}")

        # 5. Verify Test Artifacts
        # Results json is saved at end of test
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "test_results.json")))

    def test_unpack_batch_dict_support(self):
        """
        Verifies that the pattern correctly handles Dictionary batches 
        (common in advanced datasets).
        """
        pattern = SupervisedPattern(
            models=self.model,
            loss=self.loss_fn,
            optimizer=self.optimizer,
            run_dir=self.test_dir,
            max_epochs=1,
            device="cpu"
        )

        # Mock Batch as Dictionary
        dict_batch = {
            "image": self.dummy_input,
            "label": self.dummy_target
        }

        # Check internal unpack method
        x, y = pattern._unpack_batch(dict_batch)
        self.assertTrue(torch.equal(x, self.dummy_input))
        
        # Explicit check to satisfy Static Analysis
        self.assertIsNotNone(y) 
        if y is not None:
            self.assertTrue(torch.equal(y, self.dummy_target))

    def test_forward_pass_multi_model(self):
        """
        Verifies logic for 'encoder' + 'head' model structure.
        """
        encoder = MagicMock(return_value="features")
        head = MagicMock(return_value="pred")
        
        models_dict: Any = {"encoder": encoder, "head": head}
        
        pattern = SupervisedPattern(
            models=models_dict,
            loss=self.loss_fn,
            run_dir=self.test_dir,
            max_epochs=1,
            device="cpu"
        )
        
        # Execute Forward
        out = pattern.forward_pass(self.dummy_input)
        
        # Verify
        encoder.assert_called_with(self.dummy_input)
        head.assert_called_with("features")
        self.assertEqual(out['pred'], "pred")
        self.assertEqual(out['features'], "features")

if __name__ == "__main__":
    unittest.main()