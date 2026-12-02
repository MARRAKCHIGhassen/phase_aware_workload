import unittest
from unittest.mock import patch, MagicMock
from cloud_launcher.core import builders

class TestBuilders(unittest.TestCase):
    def setUp(self):
        # Atomic config block
        self.core_config = {
            "pattern": "supervised",
            "models": {"main": {"id": "my_model"}},
            "data": {"main": {"id": "my_dataset"}},
            "optimizer": {"main": {"id": "weight_decay_adam", "params": {"lr": 0.01}}},
            "loss": {"main": {"id": "my_loss"}}
        }

    @patch("cloud_launcher.core.builders.resolve_element_from_variant")
    @patch("cloud_launcher.core.builders.get_default_variant")
    @patch("cloud_launcher.core.builders.get_factory")
    @patch("cloud_launcher.core.builders.is_valid_element")
    def test_build_core_components_flow(self, mock_is_valid, mock_get_factory, mock_get_default, mock_resolve):
        """
        Integration test for the Universal Builder resolution.
        """
        # 1. Setup Validation: IDs are valid elements EXCEPT for the optimizer variant
        mock_is_valid.side_effect = lambda kind, eid: eid in ["my_model", "my_dataset", "my_loss"]
        
        # 2. Setup Resolution: Resolve weight_decay_adam to the 'adam' element
        mock_resolve.return_value = "adam" 
        
        # 3. Setup Model Mock
        mock_model_instance = MagicMock()
        fake_params = ["fake_param_1", "fake_param_2"]
        mock_model_instance.parameters.return_value = fake_params
        
        # 4. Setup Factory Dispatcher
        mock_optim_factory = MagicMock(return_value="built_optimizer")
        
        def factory_side_effect(kind, element_id):
            if kind == "optimizer":
                return mock_optim_factory
            if kind == "model":
                # Return a factory that returns our specific mock model
                return MagicMock(return_value=mock_model_instance)
            # Default for data and loss
            return MagicMock(return_value=MagicMock())
        
        mock_get_factory.side_effect = factory_side_effect
        mock_get_default.side_effect = lambda kind, eid: eid

        # 5. Execute the actual builder logic
        # This will now trigger the real build_models, build_data, etc.
        components = builders.build_core_components(self.core_config)

        # 6. Verify dependency injection and universal resolution
        # The optimizer factory (for 'adam') should have been called with the variant 'weight_decay_adam'
        mock_optim_factory.assert_called_with(
            lr=0.01,
            variant_id="weight_decay_adam",
            params=fake_params
        )
        
        # Verify the returned structure is correct
        self.assertEqual(components["models"]["main"], mock_model_instance)
        self.assertEqual(components["optimizers"]["main"], "built_optimizer")