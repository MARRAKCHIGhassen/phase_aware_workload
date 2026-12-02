import torch
from cloud_launcher.core.models.phase_aware_unet import PhaseAwareUNet

def test_inference():
    # Setup parameters matching your specific Phase 4 logic
    cfg = {
        "M": 128, "N": 128, "J": 3, "L": 8,
        "in_channels": 3, "base_channels": 64,
        "out_channels": 3, "skip_type": "polar",
        "scattering_implementation": "standard_vectorized_2d_encoder",
        "out_complex_structure": "polar",
        "warmup": False,
    }
    
    model = PhaseAwareUNet(**cfg)
    x = torch.randn(2, 3, 128, 128) # Batch size 2
    out = model(x)
    
    print(f"Model keys: {out.keys()}") # Should be pred, scattering_coeffs, skip
    print(f"Pred shape: {out['pred'].shape}") # Should be (2, 3, 128, 128)
    
    # Check backprop
    loss = out['pred'].sum()
    loss.backward()
    print("Backpropagation successful.")

if __name__ == "__main__":
    test_inference()