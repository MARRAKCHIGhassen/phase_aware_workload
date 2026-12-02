import torch
import torch.nn as nn
import h5py
import numpy as np
import argparse
import sys

# --- 1. Dynamic DnCNN Definition ---
class DnCNN(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, depth=17, n_channels=64, bias=True):
        super(DnCNN, self).__init__()
        layers = []
        
        # 1. Entry Layer (Conv + ReLU)
        layers.append(nn.Conv2d(in_channels, n_channels, kernel_size=3, padding=1, bias=bias))
        layers.append(nn.ReLU(inplace=True))
        
        # 2. Hidden Layers (Conv + BN + ReLU)
        # Depth is total layers. We subtract 2 for Entry and Exit layers.
        for _ in range(depth - 2):
            layers.append(nn.Conv2d(n_channels, n_channels, kernel_size=3, padding=1, bias=bias))
            layers.append(nn.BatchNorm2d(n_channels))
            layers.append(nn.ReLU(inplace=True))
        
        # 3. Output Layer (Conv)
        layers.append(nn.Conv2d(n_channels, out_channels, kernel_size=3, padding=1, bias=bias))
        
        self.dncnn = nn.Sequential(*layers)

# --- 2. Helper: Decode Strings ---
def decode_string(arr):
    try:
        if hasattr(arr, 'flatten'): arr = arr.flatten()
        chars = [chr(int(c)) for c in arr if int(c) > 0]
        return "".join(chars)
    except: return ""

# --- 3. Smart Converter ---
def convert_smart(mat_path, out_path):
    print(f"Opening {mat_path}...")
    
    # --- A. Extract MATLAB Weights ---
    mat_convs = []
    
    with h5py.File(mat_path, 'r') as f:
        if 'net' not in f or 'layers' not in f['net']:
            print("❌ Error: 'net/layers' not found.")
            return

        layer_refs = np.array(f['net']['layers']).flatten()
        
        for ref in layer_refs:
            if not ref: continue
            layer_group = f[ref]
            
            # Check type
            l_type = ""
            if 'type' in layer_group:
                l_type = decode_string(np.array(layer_group['type'])).lower()
            
            # Collect Conv Weights
            if 'conv' in l_type and 'weights' in layer_group:
                w_refs = np.array(layer_group['weights']).flatten()
                w_list = [np.array(f[r]) for r in w_refs if r]
                if w_list:
                    mat_convs.append(w_list)

    # --- B. Auto-Detect Architecture ---
    detected_depth = len(mat_convs)
    
    if detected_depth == 0:
        print("❌ Error: No convolution weights found.")
        return

    # Check First Layer for Input Channels
    # Shape from h5py read is typically (Out, In, W, H) or (H, W, In, Out) reversed
    # Standard DnCNN MAT: (H, W, In, Out) -> H5PY: (Out, In, W, H) -> [64, 3, 3, 3]
    first_w = mat_convs[0][0]
    
    # Heuristic: The smallest dim that is 1 or 3 is likely input channels
    # Or strict definition: MatConvNet is (H,W,In,Out). H5PY reads (Out,In,W,H).
    # Dim 1 is Input Channels.
    in_channels = first_w.shape[1] 
    
    # Check Last Layer for Output Channels (Out dim is usually Dim 0 in H5PY read)
    last_w = mat_convs[-1][0]
    out_channels = last_w.shape[0]

    print(f"--- Auto-Detection ---")
    print(f"   Depth: {detected_depth}")
    print(f"   Input Channels: {in_channels}")
    print(f"   Output Channels: {out_channels}")
    print(f"----------------------")

    # --- C. Construct Dynamic Model ---
    model = DnCNN(
        depth=detected_depth, 
        in_channels=in_channels, 
        out_channels=out_channels, 
        bias=True
    )
    state_dict = model.state_dict()
    
    conv_idx = 0
    bn_injected = 0
    
    print("Mapping weights...")
    
    for name, module in model.dncnn.named_children():
        
        # 1. Conv Mapping
        if isinstance(module, torch.nn.Conv2d):
            if conv_idx < len(mat_convs):
                w_list = mat_convs[conv_idx]
                w_mat = w_list[0]
                
                # Transpose (Out, In, W, H) -> (Out, In, H, W)
                # Swap last two dims
                if w_mat.ndim == 4:
                    w_pth = np.transpose(w_mat, (0, 1, 3, 2))
                    state_dict[f"dncnn.{name}.weight"] = torch.from_numpy(w_pth).float()
                
                # Bias
                if len(w_list) > 1:
                    b_mat = w_list[1].flatten()
                    state_dict[f"dncnn.{name}.bias"] = torch.from_numpy(b_mat).float()
                
                conv_idx += 1

        # 2. BN Injection
        elif isinstance(module, torch.nn.BatchNorm2d):
            state_dict[f"dncnn.{name}.weight"] = torch.ones_like(module.weight)
            state_dict[f"dncnn.{name}.bias"] = torch.zeros_like(module.bias)
            state_dict[f"dncnn.{name}.running_mean"] = torch.zeros_like(module.running_mean)
            state_dict[f"dncnn.{name}.running_var"] = torch.ones_like(module.running_var)
            bn_injected += 1

    torch.save(state_dict, out_path)
    print(f"✅ Saved to {out_path} (Depth={detected_depth}, BN={bn_injected})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", type=str, required=True, help="Input .mat file")
    parser.add_argument("--out", type=str, default="dncnn_bn_identity.pth", help="Output .pth file")
    args = parser.parse_args()

    convert_smart(args.mat, args.out)
    
    # Standard DnCNN (as defined in your dn_cnn.py, but requesting bias support)
    model = DnCNN(depth=20, in_channels=3, out_channels=3, bias=True) 

    # Load the file with injected BNs
    state_dict = torch.load(args.out)
    model.load_state_dict(state_dict) # This will now match perfectly

    model.eval()
    
    print(f"✅ Success!")
