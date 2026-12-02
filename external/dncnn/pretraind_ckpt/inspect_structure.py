import h5py
import sys

def inspect_structure(mat_path):
    print(f"--- Structure of {mat_path} ---")
    
    with h5py.File(mat_path, 'r') as f:
        def print_attrs(name, obj):
            # We only care about the top few levels to avoid spamming
            depth = name.count('/')
            if depth > 2: 
                return
            
            indent = "  " * depth
            
            if isinstance(obj, h5py.Dataset):
                # Check if it is a reference (Object)
                kind = "Ref/Cell" if obj.dtype.kind == 'O' else "Data"
                print(f"{indent}- {name} : {kind} {obj.shape} ({obj.dtype})")
                
                # If it's the 'layers' dataset, we want to peek inside the first reference
                if 'layer' in name.lower() and obj.dtype.kind == 'O' and obj.size > 0:
                    try:
                        # Peek at the first ref to see what a layer looks like
                        first_ref = obj.flat[0]
                        if first_ref:
                            print(f"{indent}  [Peek at first item]:")
                            deref = f[first_ref]
                            if isinstance(deref, h5py.Group):
                                for k in deref.keys():
                                    print(f"{indent}    . {k}")
                    except:
                        pass

            elif isinstance(obj, h5py.Group):
                print(f"{indent}+ {name} (Group)")

        f.visititems(print_attrs)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_structure.py <file.mat>")
        sys.exit(1)
    
    inspect_structure(sys.argv[1])
