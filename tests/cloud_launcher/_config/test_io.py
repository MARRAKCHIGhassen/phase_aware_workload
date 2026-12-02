# tests/unit/test_io.py
import unittest
import sys
import os
import argparse
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure src is in python path
sys.path.insert(0, os.path.abspath("src"))

from cloud_launcher._config import io
from cloud_launcher.constants import (
    EXEC_MODE_CAMPAIGN,
    EXEC_MODE_STUDY,
    EXEC_MODE_EXPERIMENT,
)

class TestIO(unittest.TestCase):
    """
    Unit tests for io.py:
    1. System Root extraction
    2. CLI Argument Injection (The critical logic)
    3. Path Uniformization
    4. Artifact Path Resolution
    """

    def setUp(self):
        # Base configs
        self.cfg_camp = {'globals': {'execution': {}, 'paths': {}}}
        self.cfg_stud = {'overrides': {'execution': {}, 'paths': {}}}
        self.cfg_exp = {'execution': {}, 'paths': {}}

    # ------------------------------------------------------------------------
    # 1. GET SYSTEM ROOT
    # ------------------------------------------------------------------------
    def test_get_system_root(self):
        """Should return the correct nested dictionary based on file type."""
        # Campaign -> globals
        root = io.get_system_root(self.cfg_camp, EXEC_MODE_CAMPAIGN)
        self.assertIs(root, self.cfg_camp['globals'])
        
        # Study -> overrides
        root = io.get_system_root(self.cfg_stud, EXEC_MODE_STUDY)
        self.assertIs(root, self.cfg_stud['overrides'])
        
        # Experiment -> self
        root = io.get_system_root(self.cfg_exp, EXEC_MODE_EXPERIMENT)
        self.assertIs(root, self.cfg_exp)

    # ------------------------------------------------------------------------
    # 2. INJECT CLI ARGS
    # ------------------------------------------------------------------------
    def test_inject_cli_args_boolean(self):
        """Should inject boolean flags only if True (Enabler logic)."""
        # Scenario: YAML says False, CLI says True -> Result True
        cfg = {'execution': {'cuda': False, 'save_loss': False}}
        
        # Mock CLI args: --cuda (True), --save-loss default (None or False depending on parser)
        # Assuming parser defaults to None or we just pass explicit True
        mock_args = argparse.Namespace(
            run_cuda=True, 
            save_loss=False, # Should NOT overwrite existing False if logic is "Enabler"
            set=None
        )
        # We need to ensure the other attributes exist to avoid AttributeError in loop
        # Helper to attach defaults for all keys in io.ARG_MAPPING
        self._attach_defaults(mock_args)
        
        io.inject_cli_args(cfg, mock_args, EXEC_MODE_EXPERIMENT)
        
        self.assertTrue(cfg['execution']['cuda'], "CLI flag should enable cuda")
        self.assertFalse(cfg['execution']['save_loss'], "CLI False should not disable config if logic is Enabler")

    def test_inject_cli_args_values(self):
        """Should override values if provided in CLI."""
        cfg = {'execution': {'seeds': 42}}
        mock_args = argparse.Namespace(seeds=999, set=None)
        self._attach_defaults(mock_args)
        
        io.inject_cli_args(cfg, mock_args, EXEC_MODE_EXPERIMENT)
        self.assertEqual(cfg['execution']['seeds'], 999)

    def test_inject_cli_set_overrides(self):
        """Should handle --set key.subkey=value overrides."""
        cfg = {'core': {'training': {'lr': 0.01}}}
        mock_args = argparse.Namespace(
            set=['core.training.lr=0.005', 'new.field=test'], 
            # Attach others as None
            seeds=None
        )
        self._attach_defaults(mock_args)
        
        io.inject_cli_args(cfg, mock_args, EXEC_MODE_EXPERIMENT)
        
        # Check Update
        self.assertEqual(cfg['core']['training']['lr'], 0.005)
        # Check Creation
        self.assertEqual(cfg['new']['field'], 'test')

    def _attach_defaults(self, namespace):
        """Helper to prevent AttributeError for missing args in ARG_MAPPING."""
        # This list must match ARG_MAPPING in io.py
        attrs = [
            'root_output', 'log', 'results', 'run', 'data', 
            'models', 'plots', 'seeds', 'num_workers', 'dispatch', 'run_cuda', 
            'save_loss', 'save_metrics', 'save_checkpoints', 'save_plots', 
            'save_every', 'log_mode', 'log_interval'
        ]
        for a in attrs:
            if not hasattr(namespace, a):
                setattr(namespace, a, None)

    # ------------------------------------------------------------------------
    # 3. UNIFORMIZE PATHS
    # ------------------------------------------------------------------------
    def test_uniformize_paths(self):
        """Should convert relative paths to absolute using base_dir."""
        cfg = {'paths': {'data': './data', 'models': '/abs/path'}}
        base = Path('/home/user/project')
        
        io.uniformize_paths(cfg, EXEC_MODE_EXPERIMENT, base_dir=base)
        
        # Relative -> Absolute
        expected_data = str((base / 'data').resolve())
        self.assertEqual(cfg['paths']['data'], expected_data)
        
        # Absolute -> Unchanged (normalized)
        # Note: resolve() might resolve symlinks or '..', but /abs/path stays /abs/path on unix
        # We check if it starts with / (or driver on windows)
        self.assertTrue(Path(cfg['paths']['models']).is_absolute())

    # ------------------------------------------------------------------------
    # 4. RESOLVE ARTIFACT PATHS
    # ------------------------------------------------------------------------
    def test_resolve_artifacts_seperate_false(self):
        """If seperate=False, artifacts different from root should become root."""
        root = '/tmp/run_001'
        cfg = {'paths': {
            'root_output': root,
            'seperate': False,
            'results': '/tmp/default_results', # Should be overwritten
            'models': None # Should become root
        }}
        
        io.resolve_artifact_paths(cfg, EXEC_MODE_EXPERIMENT)
        
        self.assertEqual(cfg['paths']['results'], root)
        self.assertEqual(cfg['paths']['models'], root)

    def test_resolve_artifacts_seperate_true(self):
        """If seperate=True, keep existing or create subdirs."""
        root = '/tmp/run_001'
        cfg = {'paths': {
            'root_output': root,
            'seperate': True,
            'results': '/custom/loc', # Should keep
            'models': None # Should become root/models
        }}
        
        io.resolve_artifact_paths(cfg, EXEC_MODE_EXPERIMENT)
        
        self.assertEqual(cfg['paths']['results'], '/custom/loc')
        expected_models = str(Path(root) / 'models')
        self.assertEqual(cfg['paths']['models'], expected_models)

if __name__ == '__main__':
    unittest.main()