# main.py
import sys
import os
import argparse

# Add src to path so we can import the package
sys.path.insert(0, os.path.abspath("src"))

from cloud_launcher._cli import commands

def main():
    parser = argparse.ArgumentParser(description="Cloud Launcher Entry Point")
    
    # Minimal arguments to support the demo
    parser.add_argument("--exp", type=str, required=True, help="Path to experiment YAML")
    parser.add_argument("--debug", action="store_true", help="Enable debug logs")
    
    # Mocking other args that the injector might expect if not present in YAML
    # (The config loader usually handles defaults, but CLI args override them)
    args, unknown = parser.parse_known_args()
    
    # Inject missing attributes as None so the command handler doesn't crash
    # (In a full CLI these would be defined by the parser)
    for arg in ['root_output', 'log', 'results', 'run', 'data', 'models', 'plots', 
                'seeds', 'num_workers', 'dispatch', 'run_cuda', 'save_loss', 
                'save_metrics', 'save_checkpoints', 'save_plots', 'save_every', 
                'log_mode', 'log_interval', 'set']:
        if not hasattr(args, arg):
            setattr(args, arg, None)

    print(f"[MAIN] Launching Experiment: {args.exp}")
    commands.launch_exp(args)

if __name__ == "__main__":
    main()