import torch
import torch.nn as nn
import h5py
import numpy as np
import argparse
import sys

# --- 1. DnCNN Model Definition ---
class DnCNN(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, depth=17, n_channels=64, bias=False):
        super().__init__()
        layers = []
        # 1. Entry
        layers.append(nn.Conv2d(in_channels, n_channels, kernel_size=3, padding=1, bias=bias))
        layers.append(nn.ReLU(inplace=True))
        # 2. Body
        for i in range(depth - 2):
            layers.append(nn.Conv2d(n_channels, n_channels, kernel_size=3, padding=1, bias=bias))
            layers.append(nn.BatchNorm2d(n_channels))
            layers.append(nn.ReLU(inplace=True))
        # 3. Exit
        layers.append(nn.Conv2d(n_channels, out_channels, kernel_size=3, padding=1, bias=bias))
        self.dncnn = nn.Sequential(*layers)
        self._initialize_weights()

    def _initialize_weights(self):
        # We initialize, but we will overwrite immediately
        pass

    def forward(self, x):
        residual = self.dncnn(x)
        return {'pred': x - residual, 'residual': residual}

# --- 2. Helper: Decode Strings ---
def decode_string(arr):
    # MATLAB strings are stored as arrays of uint16 (ASCII)
    try:
        if hasattr(arr, 'flatten'):
            arr = arr.flatten()
        chars = [chr(int(c)) for c in arr if int(c) > 0]
        return "".join(chars)
    except:
        return ""

# --- 3. The Surgical Loader ---
def convert_direct(mat_path, out_path):
    print(f"Opening {mat_path}...")
    
    with h5py.File(mat_path, 'r') as f:
        # 1. Navigate directly to layers
        # Based on your inspect output: net -> layers
        if 'net' not in f or 'layers' not in f['net']:
            print("❌ Error: Could not find 'net/layers' path.")
            return

        # 'layers' is a dataset of References (33, 1)
        layers_ds = f['net']['layers']
        
        # Read the references into a numpy array
        # Flatten to 1D (33 items)
        layer_refs = np.array(layers_ds).flatten()
        
        print(f"Found {len(layer_refs)} layers. extracting...")

        conv_weights = []
        bn_weights = []

        # 2. Iterate manually (No recursion needed)
        for i, ref in enumerate(layer_refs):
            if not ref: continue # Skip empty refs
            
            # Dereference to get the Layer Group (e.g., #refs#/0)
            layer_group = f[ref]
            
            # A. Get Type
            if 'type' not in layer_group:
                print(f"  [Layer {i}] Warning: No 'type' field found.")
                continue
            
            type_arr = np.array(layer_group['type'])
            l_type = decode_string(type_arr).lower()
            
            # B. Get Weights
            if 'weights' in layer_group:
                w_ref_ds = layer_group['weights'] # This is a Reference array (Ref/Cell)
                w_refs = np.array(w_ref_ds).flatten()
                
                # Extract actual weight arrays from references
                current_layer_weights = []
                for w_ref in w_refs:
                    if w_ref:
                        current_layer_weights.append(np.array(f[w_ref]))
                
                # C. Store based on type
                if 'conv' in l_type and len(current_layer_weights) > 0:
                    conv_weights.append(current_layer_weights)
                    print(f"  [Layer {i}] Mapped CONV (Weights found: {len(current_layer_weights)})")
                    
                elif 'bn' in l_type and len(current_layer_weights) > 0:
                    bn_weights.append(current_layer_weights)
                    print(f"  [Layer {i}] Mapped BN   (Weights found: {len(current_layer_weights)})")
                else:
                    # ReLU or other layers without weights
                    pass

    # 3. Save to PyTorch
    print(f"\nConstructing PyTorch Model (Convs: {len(conv_weights)}, BNs: {len(bn_weights)})...")
    
    model = DnCNN(depth=17, bias=True)
    state_dict = model.state_dict()
    
    c_idx = 0
    b_idx = 0
    
    for name, module in model.dncnn.named_children():
        
        if isinstance(module, torch.nn.Conv2d):
            if c_idx < len(conv_weights):
                w_list = conv_weights[c_idx]
                
                # 1. Filter
                w_mat = w_list[0] 
                # Shape Fix: H5PY reads (64,1,3,3) for (H,W,In,Out)=(3,3,1,64)
                # We need (Out,In,H,W). 
                # H5PY already reverses dimensions, so we have (Out, In, W, H).
                # We swap W,H (last two dims) to ensure correct rotation.
                if w_mat.ndim == 4:
                    w_pth = np.transpose(w_mat, (0, 1, 3, 2))
                    state_dict[f"dncnn.{name}.weight"] = torch.from_numpy(w_pth).float()
                
                # 2. Bias
                if len(w_list) > 1:
                    b_mat = w_list[1].flatten()
                    state_dict[f"dncnn.{name}.bias"] = torch.from_numpy(b_mat).float()
                else:
                    # Fill with zeros if MATLAB has no bias
                    state_dict[f"dncnn.{name}.bias"] = torch.zeros_like(module.bias)
                
                c_idx += 1

        elif isinstance(module, torch.nn.BatchNorm2d):
            if b_idx < len(bn_weights):
                w_list = bn_weights[b_idx]
                # Usually [gamma, beta, moments]
                if len(w_list) >= 3:
                    gamma = w_list[0].flatten()
                    beta = w_list[1].flatten()
                    moments = w_list[2] # [mean, var]
                    
                    if moments.ndim == 2:
                        mean = moments[:, 0]
                        var = moments[:, 1]
                    else:
                        mid = len(moments) // 2
                        mean = moments[:mid]
                        var = moments[mid:]

                    state_dict[f"dncnn.{name}.weight"] = torch.from_numpy(gamma).float()
                    state_dict[f"dncnn.{name}.bias"] = torch.from_numpy(beta).float()
                    state_dict[f"dncnn.{name}.running_mean"] = torch.from_numpy(mean).float()
                    state_dict[f"dncnn.{name}.running_var"] = torch.from_numpy(var).float()
                
                b_idx += 1

    torch.save(state_dict, out_path)
    print(f"✅ Success! Saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", type=str, required=True)
    parser.add_argument("--out", type=str, default="dncnn_weights.pth")
    args = parser.parse_args()

    convert_direct(args.mat, args.out)
