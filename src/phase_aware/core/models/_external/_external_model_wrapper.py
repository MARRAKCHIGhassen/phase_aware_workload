# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: External Model Wrapper
======================================================================

This module provides a dynamic orchestration wrapper designed to interface with 
external State‑of‑the‑Art (SOTA) repositories. It manages runtime path 
resolution, dynamic module loading, and output standardization to ensure 
seamless integration of heterogeneous model architectures into the unified 
pipeline.
"""

# Importing Global Libraries
from __future__ import annotations

import logging
import sys
import os
import importlib
from typing import Dict

import torch
import torch.nn as nn

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# LOGGERS
# ---------------------------------------------------------------------

debug_logger = logging.getLogger(f"{__name__.split('.')[0]}.debug")
semantic_logger = logging.getLogger(f"{__name__.split('.')[0]}.semantic")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# IMPLEMENTATION
# ---------------------------------------------------------------------

# == ExternalModelWrapper ==
class ExternalModelWrapper(nn.Module):
    """
    Dynamic lifecycle manager for external neural network architectures.

    This wrapper facilitates the integration of third-party models by 
    automating the inclusion of repository directories in the Python search 
    path and performing runtime introspection to instantiate specific model 
    classes. It also acts as an interface adapter, standardizing diverse 
    output formats (tensors, lists, or varied dictionaries) into a consistent 
    dictionary-based API.

    Parameters
    ----------
    repo_name : str
        The GitHub-style repository handle (e.g., 'user/repo-name').
    import_path : str
        The dot-notation Python import path for the module containing 
        the target class.
    class_name : str
        The name of the class to be instantiated from the module.
    **model_kwargs : Any
        Dynamic keyword arguments passed directly to the model's 
        constructor.
    """

    # ===========

    # -- __init__
    def __init__(
        self, 
        repo_name: str, 
        import_path: str, 
        class_name: str, 
        **kwargs
    ):
        """
        Initializes the external model by resolving paths and importing modules.
        """
        # ------------------------------------------------
        super().__init__()
        
        # 1. Resolve Repo Path (e.g., /Run/ExternalRepos/TransUNet)
        repo_root = self._resolve_repo_path(repo_name)
        
        # Allow manual override of the source root via kwargs
        # Useful if the python files are deep inside (e.g. TransUNet/src/)
        source_dir = kwargs.get('source_dir', repo_root)
        
        # 2. Setup System Path
        # We must add the PARENT directory of the 'networks' folder to sys.path
        # so that 'import networks.vit_seg_modeling' works.
        if source_dir not in sys.path:
            debug_logger.info(f"Adding external source to sys.path: {source_dir}")
            print(f"Adding external source to sys.path: {source_dir}")
            sys.path.insert(0, source_dir)

        print(f"Attempting to load external model: {class_name} from {repo_name}")
        semantic_logger.info(f"Attempting to load external model: {class_name} from {repo_name}")
        debug_logger.debug(f"Import Path: {import_path} | Params: {list(kwargs.keys())}")
        print(f"Import Path: {import_path} | Params: {list(kwargs.keys())}")

        # 3. Dynamic Import
        try:
            debug_logger.debug(f"Attempting to import: {import_path}")
            module = importlib.import_module(import_path)
        except ModuleNotFoundError as e:
            semantic_logger.error(f"Failed to import '{import_path}' from '{source_dir}'")
            semantic_logger.error("Hint: Ensure the folder contains __init__.py or is a valid namespace package.")
            print(f"Failed to import '{import_path}' from '{source_dir}'")
            print("Hint: Ensure the folder contains __init__.py or is a valid namespace package.")
            raise e
        except ImportError as e:
            if "relative import" in str(e):
                semantic_logger.error(f"Relative Import Error in '{import_path}'.")
                semantic_logger.error("Cause: The module is using 'from . import' but was not loaded as a package.")
                semantic_logger.error(f"Fix: Ensure '{source_dir}' is the parent of the folder containing the script.")
                print(f"Relative Import Error in '{import_path}'.")
                print("Cause: The module is using 'from . import' but was not loaded as a package.")
                print(f"Fix: Ensure '{source_dir}' is the parent of the folder containing the script.")
            raise e
            raise e
        
        # 4. Class Instantiation
        try:
            model_cls = getattr(module, class_name)
            # Filter kwargs to match the class signature if needed, or pass all
            # self.model = model_cls(**kwargs)
        except AttributeError:
            available = [x for x in dir(module) if not x.startswith('_')]
            semantic_logger.error(f"Class '{class_name}' NOT found in '{import_path}'.")
            semantic_logger.error(f"Available attributes: {available}")
            print(f"Class '{class_name}' NOT found in '{import_path}'.")
            print(f"Available attributes: {available}")
            raise ValueError(f"Class '{class_name}' not found in module '{import_path}'. Check the log for available classes.")
        
        try:
            self.model = model_cls(**kwargs)
        except Exception as e:
            semantic_logger.error(f"Failed to instantiate '{class_name}'.")
            semantic_logger.error(f"Arguments passed: {kwargs.keys()}")
            print(f"Failed to instantiate '{class_name}'.")
            print(f"Arguments passed: {kwargs.keys()}")
            raise e

    # -- forward
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Standardized forward pass with heterogeneous output normalization.

        Wraps the internal model's forward execution and forces the result 
        into a consistent dictionary format. This ensures that downstream 
        components always receive a 'pred' key.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape (B, C, H, W).

        Returns
        -------
        Dict[str, torch.Tensor]
            A dictionary containing at minimum the key 'pred'.

        Raises
        ------
        TypeError
            If the model returns a data type that cannot be standardized.
        """
        # ------------------------------------------------
        
        # 1. Internal Model Execution
        output = self.model(x)
        
        # 2. Output Standardization Logic
        # Case A: Standard Tensor output
        if isinstance(output, torch.Tensor):
            return {'pred': output}
        
        # Case B: Dictionary output
        elif isinstance(output, dict):
            # Normalizing common keys like 'out' to 'pred'
            if 'pred' not in output and 'out' in output:
                output['pred'] = output['out']
            return output
        
        # Case C: Sequential output (Lists/Tuples)
        elif isinstance(output, (list, tuple)):
            # Assuming the primary prediction is the first element
            return {'pred': output[0]}
        
        else:
            semantic_logger.error(f"Unmappable output type encountered: {type(output)}")
            raise TypeError(
                f"Unexpected output type from {self.class_name}: {type(output)}"
            )
        
    # -- _resolve_repo_path
    def _resolve_repo_path(self, repo_name: str) -> str:
        """
        Locates the external repository directory.
        Searches in standard 'External' folders relative to the project root.
        """
        # 1. Determine Project Root
        # Current file: src/cloud_launcher/core/models/_external_model_wrapper.py
        # We go up 4 levels to reach the Project Root
        current_file = os.path.abspath(__file__)
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file)))))
        
        # 2. Define Search Paths
        # You can add more paths here if your setup is different
        search_paths = [
            os.path.join(project_root, "external", repo_name),        # Standard: Project/External/Repo
            os.path.join(project_root, "externalRepos", repo_name),   # Alt: Project/ExternalRepos/Repo
            os.path.join(project_root, "..", "external", repo_name),  # Parallel: Project/../External/Repo
            f"/run/media/external/{repo_name}",                       # Common cluster mount point
        ]

        # 3. Check Environment Variable (Override)
        env_root = os.environ.get("EXTERNAL_MODELS_DIR")
        if env_root:
            search_paths.insert(0, os.path.join(env_root, repo_name))

        # 4. Search
        for path in search_paths:
            if os.path.isdir(path):
                debug_logger.debug(f"Resolved repo '{repo_name}' to: {path}")
                return path

        # 5. Fail Gracefully
        semantic_logger.error(f"Could not locate external repo '{repo_name}'.")
        semantic_logger.error(f"Searched locations: {search_paths}")
        raise FileNotFoundError(
            f"External repository '{repo_name}' not found. Please clone it into an 'External' folder in your project root."
        )


if __name__ == "__main__":
    # ------------------------------------------------
    # TransUNet
    # Minimal config for testing
    # from types import SimpleNamespace
    # config = SimpleNamespace(
    #     n_classes=1,
    #     img_size=224,
    #     vit_name='R50-ViT-B_16',
    #     vit_patches_size=16,
    #     n_skip=3
    # )

    base_dict_dir = "/run/user/1000/gvfs/sftp:host=magi.univ-paris13.fr,port=2822/nfs/homes/ghassen.marrakchi/Scripts/phase_aware_final/src/phase_aware/core/models/_external"
    
    def get_r50_b16_config(img_size=224):
        """
        Reconstructs the 'R50-ViT-B_16' configuration using ml_collections.
        Mirrors the logic found in the external repo's vit_seg_configs.py.
        """
        import ml_collections
        config = ml_collections.ConfigDict()
        
        # -- 1. Base ViT-B/16 Settings (The "get_b16_config" part) --
        config.patches = ml_collections.ConfigDict({'size': (16, 16)})
        config.hidden_size = 768
        config.transformer = ml_collections.ConfigDict()
        config.transformer.mlp_dim = 3072
        config.transformer.num_heads = 12
        config.transformer.num_layers = 12
        config.transformer.attention_dropout_rate = 0.0
        config.transformer.dropout_rate = 0.1
        config.patch_size = 16

        # -- 2. ResNet50 Hybrid Settings --
        config.patches.grid = (int(img_size / 16), int(img_size / 16))
        config.resnet = ml_collections.ConfigDict()
        config.resnet.num_layers = (3, 4, 9)
        config.resnet.width_factor = 1

        # -- 3. Decoder & Skip Settings --
        config.classifier = 'seg'
        # Set to None to prevent crash on startup; load weights manually later if needed
        config.pretrained_path = None 
        config.decoder_channels = (256, 128, 64, 16)
        config.skip_channels = [512, 256, 64, 16]
        config.n_skip = 3
        config.activation = 'softmax'
        
        # Placeholder (Builder will overwrite this)
        config.n_classes = 1 

        return config
    
    config = get_r50_b16_config(img_size=256)

    trans_u_net_var = ExternalModelWrapper(
        repo_name='TransUNet',
        import_path='networks.vit_seg_modeling',
        class_name='VisionTransformer',
        config=config,
        num_classes=1,
        img_size=256,
    )

    print(trans_u_net_var)

    # SwinUNet
    # Minimal config for testing
    def get_swin_unet_config(img_size=224, in_channels=3, out_channels=1):
        """
        Reconstructs the standard Swin-Unet configuration.
        Structure based on Swin-Unet/configs/swin_tiny_patch4_window7_224_lite.yaml
        """
        import ml_collections
        config = ml_collections.ConfigDict()
        
        # Root keys usually required by SwinUnet init
        config.DATA = ml_collections.ConfigDict()
        config.DATA.IMG_SIZE = img_size
        
        config.MODEL = ml_collections.ConfigDict()
        config.MODEL.NUM_CLASSES = out_channels
        config.MODEL.DROP_RATE = 0.0
        config.MODEL.DROP_PATH_RATE = 0.1
        
        # Swin Transformer Specifics
        config.MODEL.SWIN = ml_collections.ConfigDict()
        config.MODEL.SWIN.PATCH_SIZE = 4
        config.MODEL.SWIN.IN_CHANS = 3 # Backbone pretrained on RGB
        config.MODEL.SWIN.EMBED_DIM = 96
        config.MODEL.SWIN.DEPTHS = [2, 2, 6, 2]
        config.MODEL.SWIN.NUM_HEADS = [3, 6, 12, 24]
        config.MODEL.SWIN.WINDOW_SIZE = 7
        config.MODEL.SWIN.MLP_RATIO = 4.0
        config.MODEL.SWIN.QKV_BIAS = True
        config.MODEL.SWIN.QK_SCALE = None
        config.MODEL.SWIN.APE = False      # Absolute Pos Embedding
        config.MODEL.SWIN.PATCH_NORM = True
        config.MODEL.SWIN.FINAL_UPSAMPLE = "expand_first"

        # The model requires this key to decide on gradient checkpointing
        config.TRAIN = ml_collections.ConfigDict()
        config.TRAIN.USE_CHECKPOINT = False

        return config

    config = get_swin_unet_config(img_size=224)

    swin_u_net_var = ExternalModelWrapper(
        repo_name='',
        import_path='swin_unet.networks.vision_transformer',
        class_name='SwinUnet',
        config=config,
        img_size=224,
        num_classes=1,
        zero_head=True,
        vis=False,
    )

    print(swin_u_net_var)

    # # SwinIR
    # # Minimal config for testing
    config = {
        'upscale': 1,
        'in_chans': 3,
        'img_size': 224,
        'window_size': 8,
        'img_range': 1.0,
        'depths': [6, 6, 6, 6, 6, 6],
        'embed_dim': 180,
        'num_heads': [6, 6, 6, 6, 6, 6],
        'mlp_ratio': 2,
        'upsampler': '',
        'resi_connection': '1conv'
    }

    swin_u_net_var = ExternalModelWrapper(
        repo_name='SwinIR',
        import_path='SwinIR.models.network_swinir',
        class_name='SwinIR',
        **config
    )

    print(swin_u_net_var)