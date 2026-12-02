# -*- coding: utf-8 -*-
"""
Entry point
"""

# Importing Global Libraries

# Import custom libraries
from ._cli.parser import parse_args
from ._cli.logging import log_args_by_group

from ._meta import log_meta

from ._cli.commands import launch_config
from ._cli.commands import launch_campaign
from ._cli.commands import launch_study
from ._cli.commands import launch_exp

# -------------------------------------------------------------------------------------------------------------------

# Main function
def main():
    """
    Main entry point for CLI experiments.
    """

    # ------------------------------------------------

    # ------------------------------------------------
    # 1. Parse arguments
    # ------------------------------------------------
    print("Parsing arguments...")
    args, parser = parse_args()
    log_args_by_group(args, parser)

    # ------------------------------------------------
    # 2. Early command: About
    # ------------------------------------------------
    if args.about:
        log_meta()
        raise SystemExit(0)

    # ------------------------------------------------
    # 3. Main Stream
    # ------------------------------------------------
    print("Starting execution...")
    try:
        # --- MODE 1: CONFIG ---
        if args.config:
            launch_config(args)

        # --- MODE 2: CAMPAIGN ---
        elif args.campaign:
            launch_campaign(args)

        # --- MODE 2: STUDY ---
        elif args.study:
            launch_study(args)

        # --- MODE 3: EXPERIMENT (ATOMIC) ---
        elif args.exp:
            launch_exp(args)
    
    except Exception as e:
        print(f"\n!! EXECUTION FAILURE !!\n{e}")
        import traceback
        traceback.print_exc()
        raise SystemExit(1)
    
    # 
    raise SystemExit(0)

# -------------------------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    main()
