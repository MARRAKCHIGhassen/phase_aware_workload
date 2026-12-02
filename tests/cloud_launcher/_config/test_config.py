# tests/unit/test_config.py
import unittest
import sys
import os
import shutil
from unittest.mock import MagicMock, patch

# Ensure src is in python path
sys.path.insert(0, os.path.abspath("src"))

from cloud_launcher._config import config
from cloud_launcher.constants import (
    EXEC_MODE_CAMPAIGN,
    EXEC_MODE_STUDY,
    EXEC_MODE_EXPERIMENT
)

class TestConfig(unittest.TestCase):
    """
    Unit tests for config.py:
    1. Grid Expansion logic.
    2. Hierarchy/Inheritance logic (Campaign -> Study -> Exp).
    3. Directory setup (Mocks filesystem).
    """

    def setUp(self):
        # Template reflects the CONTENT of the 'core' section
        self.base_template = {
            'training': {'lr': 0.001, 'epochs': 10},
            'pattern': 'supervised'
        }

    # ------------------------------------------------------------------------
    # 1. EXPAND GRID
    # ------------------------------------------------------------------------
    def test_expand_grid_no_grid(self):
        """Should return a list of atoms even if grid is empty."""
        study_cfg = {
            'template': self.base_template,
            'grid': {},
            'meta': {'project': 'TestProj'}
        }
        atoms = config.expand_grid(study_cfg)
        
        # Verify
        self.assertEqual(len(atoms), 1)
        # Atom structure: {'exp_id':..., 'core':..., 'grid_params':...}
        self.assertEqual(atoms[0]['core']['training']['lr'], 0.001)
        # Verify automatic ID generation
        self.assertEqual(atoms[0]['exp_id'], "000")
        self.assertEqual(atoms[0]['grid_params'], {})

    def test_expand_grid_cartesian_product(self):
        """Should generate Cartesian product of grid parameters."""
        study_cfg = {
            'template': self.base_template,
            'grid': {
                'training.lr': [0.1, 0.01],    # 2 options
                'training.epochs': [10, 20]    # 2 options
            },
            'meta': {'project': 'TestProj'}
        }
        atoms = config.expand_grid(study_cfg)
        
        # 2x2 = 4 experiments
        self.assertEqual(len(atoms), 4)
        
        # Verify IDs are unique (At ROOT)
        ids = {a['exp_id'] for a in atoms}
        self.assertEqual(len(ids), 4)
        
        # Verify Injection: Check that values were actually updated in the 'core' dict
        lrs = {a['core']['training']['lr'] for a in atoms}
        self.assertEqual(lrs, {0.1, 0.01})

    # ------------------------------------------------------------------------
    # 2. PREPARE EXPERIMENT (Atomic)
    # ------------------------------------------------------------------------
    @patch('cloud_launcher._config.config.save_yaml')
    @patch('os.makedirs')
    def test_prepare_exp_creation(self, mock_makedirs, mock_save):
        """Should create run directory and save config."""
        exp = {
            'meta': {'exp_id': '000'},
            'paths': {
                'root_output': '/tmp/runs', # Base
                'run': '/tmp/runs',
                'log': '/tmp/logs'
            }
        }
        
        # Action
        result = config.prepare_exp(exp)
        
        # Verify Return
        self.assertEqual(len(result), 1)
        
        # Verify Directory Creation: Should append ID ('000') to root
        # Note: config.py joins path + exp_id
        expected_dir = os.path.abspath("/tmp/runs/000")
        mock_makedirs.assert_any_call(expected_dir, exist_ok=True)
        
        # Verify Preservation
        mock_save.assert_called_once()

    # ------------------------------------------------------------------------
    # 3. PREPARE STUDY (Inheritance)
    # ------------------------------------------------------------------------
    @patch('cloud_launcher._config.config.prepare_exp')
    @patch('cloud_launcher._config.config.save_yaml')
    @patch('os.makedirs')
    def test_prepare_study_inheritance(self, mock_makedirs, mock_save, mock_prep_exp):
        """Should process study, inherit overrides, and generate atoms."""
        # Allow **kwargs in the mock side_effect to handle 'standalone=False'
        mock_prep_exp.side_effect = lambda x, **kwargs: [x]

        study_cfg = {
            'meta': {'project': 'Proj', 'name': 'StudyA', 'description': 'desc'},
            # The 'overrides' come from the Campaign or Defaults
            'overrides': {
                'paths': {'root_output': '/tmp/Proj', 'run': '/tmp/Proj'}, 
                'execution': {'seeds': [1, 2, 3]}
            },
            'template': {'param': 'base'},
            'grid': {'param': ['v1', 'v2']} # 2 experiments            
        }
        
        # Action
        payloads = config.prepare_study(study_cfg)
        
        # Verify 1: Directory Creation (Project/Study)
        # config.py joins root_output + study_name
        expected_study_dir = os.path.abspath("/tmp/Proj/StudyA")
        mock_makedirs.assert_any_call(expected_study_dir, exist_ok=True)
        
        # Verify 2: Inheritance
        # The atomic experiments should have the 'execution' block from 'overrides'
        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[0]['execution']['seeds'], [1, 2, 3])
        
        # Verify 3: Meta Updates
        self.assertEqual(payloads[0]['meta']['study_name'], 'StudyA')
        
        # Verify 4: Grid Injection
        params = {p['core']['param'] for p in payloads}
        self.assertEqual(params, {'v1', 'v2'})

    # ------------------------------------------------------------------------
    # 4. PREPARE CAMPAIGN (Orchestration)
    # ------------------------------------------------------------------------
    @patch('cloud_launcher._config.config.prepare_study')
    @patch('cloud_launcher._config.config.save_yaml')
    @patch('os.makedirs')
    def test_prepare_campaign_flow(self, mock_makedirs, mock_save, mock_prep_study):
        """Should process campaign, inherit globals, and trigger studies."""
        # Allow **kwargs in the mock side_effect
        mock_prep_study.side_effect = lambda x, **kwargs: [{'mock': 'payload'}]

        campaign_cfg = {
            'meta': {'project': 'CampProj', 'description': 'desc'},
            'globals': {
                'paths': {'root_output': '/tmp', 'run': '/tmp'}, 
                'execution': {'cuda': True}
            },
            'studies': [
                {'name': 'S1', 'description': 'd1', 'template': {}, 'grid': {}},
                {'name': 'S2', 'description': 'd2', 'template': {}, 'grid': {}}
            ]
        }
        
        # Action
        payloads = config.prepare_campaign(campaign_cfg)
        
        # Verify 1: Directory Creation
        # config.py joins root_output + project_name
        expected_camp_dir = os.path.abspath("/tmp/CampProj")
        mock_makedirs.assert_any_call(expected_camp_dir, exist_ok=True)
        
        # Verify 2: Iteration
        self.assertEqual(mock_prep_study.call_count, 2)
        
        # Verify 3: Inheritance Check
        # The study passed to prepare_study should have 'overrides' populated with 'globals'
        call_args_study1 = mock_prep_study.call_args_list[0][0][0]
        self.assertEqual(call_args_study1['overrides']['execution']['cuda'], True)
        self.assertEqual(call_args_study1['meta']['project'], 'CampProj')
        
        # Verify 4: Aggregation
        self.assertEqual(len(payloads), 2) # 1 payload per study mock

if __name__ == '__main__':
    unittest.main()