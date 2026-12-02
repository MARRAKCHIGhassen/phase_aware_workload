# tests/unit/test_exec_modes.py
import unittest
import sys
import os

# Ensure src is in python path
sys.path.insert(0, os.path.abspath("src"))

from cloud_launcher._config import exec_modes
from cloud_launcher.constants import (
    EXEC_MODE_CAMPAIGN,
    EXEC_MODE_STUDY,
    EXEC_MODE_EXPERIMENT,
    EXEC_MODE_UNDEFINED
)

class TestExecModes(unittest.TestCase):
    """
    Unit tests for exec_modes.py:
    1. Identification Logic (identify_config_mode)
    2. Validation Logic (validate_config_file and helpers)
    """

    def setUp(self):
        # Base templates to avoid repetition
        self.meta_campaign = {'project': 'TestProject'}
        self.meta_study = {'project': 'TestProject', 'name': 'TestStudy'}
        self.meta_exp = {'project': 'TestProject', 'study_name': 'S1', 'exp_id': 'E1'}

    # ------------------------------------------------------------------------
    # 1. IDENTIFICATION TESTS
    # ------------------------------------------------------------------------

    def test_identify_campaign_valid(self):
        """Should identify Campaign when meta.project, globals, and studies exist."""
        cfg = {
            'meta': self.meta_campaign,
            'globals': {},
            'studies': []
        }
        mode = exec_modes.identify_config_mode(cfg)
        self.assertEqual(mode, EXEC_MODE_CAMPAIGN)

    def test_identify_study_valid(self):
        """Should identify Study when meta.project, meta.name, template, and grid exist."""
        cfg = {
            'meta': self.meta_study,
            'template': {},
            'grid': {},
            # 'overrides' is not strictly required for ID, only for Validation
        }
        mode = exec_modes.identify_config_mode(cfg)
        self.assertEqual(mode, EXEC_MODE_STUDY)

    def test_identify_experiment_valid(self):
        """Should identify Experiment when meta.project/study_name/exp_id and core exist."""
        cfg = {
            'meta': self.meta_exp,
            'core': {}
        }
        mode = exec_modes.identify_config_mode(cfg)
        self.assertEqual(mode, EXEC_MODE_EXPERIMENT)

    def test_identify_undefined_missing_keys(self):
        """Should return UNDEFINED if required keys are missing."""
        # Case: Campaign missing 'studies'
        cfg = {'meta': self.meta_campaign, 'globals': {}} 
        self.assertEqual(exec_modes.identify_config_mode(cfg), EXEC_MODE_UNDEFINED)

        # Case: Study missing 'grid'
        cfg = {'meta': self.meta_study, 'template': {}} 
        self.assertEqual(exec_modes.identify_config_mode(cfg), EXEC_MODE_UNDEFINED)

    # ------------------------------------------------------------------------
    # 2. VALIDATION TESTS
    # ------------------------------------------------------------------------

    def test_validate_campaign_success(self):
        """Should pass for a valid campaign structure."""
        cfg = {
            'meta': self.meta_campaign,
            'globals': {
                'execution': {'seeds': [42]},
                'paths': {'root_output': '/tmp'}
            },
            'studies': []
        }
        try:
            exec_modes.validate_config_file(cfg, EXEC_MODE_CAMPAIGN)
        except SystemExit:
            self.fail("validate_config_file raised SystemExit on valid Campaign config.")

    def test_validate_campaign_failure(self):
        """Should SystemExit if campaign structure is invalid (e.g. missing globals)."""
        cfg = {
            'meta': self.meta_campaign,
            # Missing 'globals'
            'studies': []
        }
        # validate_config_file catches ValueError and raises SystemExit(1)
        with self.assertRaises(SystemExit) as cm:
            exec_modes.validate_config_file(cfg, EXEC_MODE_CAMPAIGN)
        self.assertEqual(cm.exception.code, 1)

    def test_validate_study_success(self):
        """Should pass for a valid study structure."""
        cfg = {
            'meta': self.meta_study,
            'overrides': {
                'execution': {'seeds': [42]},
                'paths': {'root_output': '/tmp'}
            },
            'template': {},
            'grid': {}
        }
        try:
            exec_modes.validate_config_file(cfg, EXEC_MODE_STUDY)
        except SystemExit:
            self.fail("validate_config_file raised SystemExit on valid Study config.")

    def test_validate_study_failure_missing_reqs(self):
        """Should SystemExit if study missing common reqs (e.g. root_output)."""
        cfg = {
            'meta': self.meta_study,
            'overrides': {
                'execution': {'seeds': [42]},
                'paths': {} # Missing root_output
            },
            'template': {},
            'grid': {}
        }
        with self.assertRaises(SystemExit):
            exec_modes.validate_config_file(cfg, EXEC_MODE_STUDY)

    def test_validate_experiment_success(self):
        """Should pass for a valid experiment structure."""
        cfg = {
            'meta': self.meta_exp,
            'execution': {'seeds': [42]},
            'paths': {'root_output': '/tmp'},
            'core': {}
        }
        try:
            exec_modes.validate_config_file(cfg, EXEC_MODE_EXPERIMENT)
        except SystemExit:
            self.fail("validate_config_file raised SystemExit on valid Experiment config.")

if __name__ == '__main__':
    unittest.main()