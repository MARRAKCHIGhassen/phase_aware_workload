# -*- coding: utf-8 -*-
"""
Command-line argument parser for the project.

This module defines and configures all command-line arguments for the application,
organizing them into logical groups for better maintainability and usability.
"""

# Importing Global Libraries
from __future__ import annotations

import argparse
from typing import Iterable, Tuple

# Import Custom Libraries
from .._meta.info import PACKAGE_NAME, __description__, __metadata_version__

# -------------------------------------------------------------------------------------------------------------------

def __add_meta_arguments(parser: argparse.ArgumentParser) -> None:
    """
    Add meta-information arguments to the parser.

    These arguments provide information about the package itself, such as version
    and author information, rather than controlling application behavior.
    """

    # ------------------------------------------------

    meta_group = parser.add_argument_group("Meta Information")

    meta_group.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"{PACKAGE_NAME} {__metadata_version__}",
        help="Show package version and exit.",
    )
    meta_group.add_argument(
        "--about",
        action="store_true",
        help="Show package authors and metadata, then exit.",
    )

# -------------------------------------------------------------------------------------------------------------------

def __add_mode_arguments(parser: argparse.ArgumentParser) -> None:
    """
    Add mode selection arguments to the parser.

    These arguments determine the execution mode of the application, allowing
    users to run different types of experiments or configurations.
    """

    # ------------------------------------------------

    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.title = "Execution Mode"

    mode_group.add_argument(
        "--config",
        type=str,
        help=(
            "Optional path to a configuration YAML file describing the experiment. "
            "If provided, its values override Python defaults and are themselves overridden "
            "by explicit CLI arguments. See 'example-config.yaml' in the main repository."
        ),
    )
    mode_group.add_argument(
        "--campaign",
        type=str,
        help="Execute a full Campaign from a Master Plan.",
    )
    mode_group.add_argument(
        "--study",
        type=str,
        help="Execute a single Study from a Study Config.",
    )
    mode_group.add_argument(
        "--exp",
        "--experiment",
        dest="exp",
        type=str,
        help="Execute a single Atomic Experiment.",
    )

# -------------------------------------------------------------------------------------------------------------------

def __add_paths_arguments(parser: argparse.ArgumentParser) -> None:
    """
    Add path configuration arguments to the parser.

    These arguments allow users to specify custom paths for data, logs,
    and execution directories.
    """

    # ------------------------------------------------

    paths_group = parser.add_argument_group("Paths Configuration")

    paths_group.add_argument(
        "--root-output",
        dest="root_output",
        type=str,
        help="Global base directory for all execution.",
        required=False,
    )
    paths_group.add_argument(
        "--log",
        dest="log",
        type=str,
        help="Base directory for all execution logging.",
        required=False,
    )
    paths_group.add_argument(
        "--results",
        dest="results",
        type=str,
        help="Results directory path.",
        required=False,
    )
    paths_group.add_argument(
        "--run",
        dest="run",
        type=str,
        help="Base run directory.",
        required=False,
    )
    paths_group.add_argument(
        "--data",
        dest="data",
        type=str,
        help="Base data directory.",
        required=False,
    )
    paths_group.add_argument(
        "--models",
        dest="models",
        type=str,
        help="Base models directory.",
        required=False,
    )
    paths_group.add_argument(
        "--plots",
        dest="plots",
        type=str,
        help="Base plots directory.",
        required=False,
    )

# -------------------------------------------------------------------------------------------------------------------

def __add_io_arguments(parser: argparse.ArgumentParser) -> None:
    """
    Add I/O configuration arguments to the parser.

    These arguments control what gets saved during execution, including
    loss values, metrics, checkpoints, and plots.
    """

    # ------------------------------------------------

    io_group = parser.add_argument_group("I/O Configuration")

    io_group.add_argument(
        "--save-loss",
        help="Specify to allow saving loss values",
        dest="save_loss",
        action="store_true",
        required=False,
    )
    io_group.add_argument(
        "--save-metrics",
        help="Specify to allow saving metrics",
        dest="save_metrics",
        action="store_true",
        required=False,
    )
    io_group.add_argument(
        "--save-checkpoints",
        help="Specify to allow saving model checkpoints",
        dest="save_checkpoints",
        action="store_true",
        required=False,
    )
    io_group.add_argument(
        "--save-plots",
        help="Specify to allow saving plots",
        dest="save_plots",
        action="store_true",
        required=False,
    )
    io_group.add_argument(
        "--save-every",
        help="Saves every interval",
        dest="save_every",
        type=int,
        required=False,
    )
    io_group.add_argument(
        "--log-mode",
        help="Set the logging mode: debug / normal / notebook",
        dest="log_mode",
        type=str,
        required=False,
    )
    io_group.add_argument(
        "--log-interval",
        help="Interval for saving and logging operations",
        dest="log_interval",
        type=int,
        required=False,
    )

# -------------------------------------------------------------------------------------------------------------------

def __add_execution_arguments(parser: argparse.ArgumentParser) -> None:
    """
    Add execution configuration arguments to the parser.

    These arguments control the execution environment, including seeds,
    parallel workers, and hardware acceleration options.
    """

    # ------------------------------------------------

    exec_group = parser.add_argument_group("Execution Configuration")

    exec_group.add_argument(
        "--seeds",
        help="Override the list of seeds. Usage: --seed 0 1 2",
        dest="seeds",
        nargs="+",
        type=int,
        required=False,
    )
    exec_group.add_argument(
        "--workers",
        help="Set the number of threads for parallel computations",
        dest="num_workers",
        type=int,
        required=False,
    )
    exec_group.add_argument(
        "--dispatch",
        type=str,
        choices=["internal", "external"],
        required=False,
        help="Internal runs Python threads. External generates files only.",
    )
    exec_group.add_argument(
        "--cuda",
        help="Enable CUDA acceleration",
        dest="run_cuda",
        action="store_true",
        required=False,
    )

# -------------------------------------------------------------------------------------------------------------------

def __build_parser() -> argparse.ArgumentParser:
    """
    Build and configure the argument parser.

    This function assembles all argument groups and returns a fully configured
    ArgumentParser instance ready for parsing command-line arguments.
    """

    # ------------------------------------------------

    parser = argparse.ArgumentParser(
        prog=PACKAGE_NAME,
        description=__description__,
    )

    # Add all argument groups
    __add_meta_arguments(parser)
    __add_paths_arguments(parser)
    __add_io_arguments(parser)
    __add_execution_arguments(parser)
    __add_mode_arguments(parser)

    # Add generic override option
    parser.add_argument(
        "--set",
        action="append",
        help="Override config value. Format: key.subkey=value",
    )

    return parser

# -------------------------------------------------------------------------------------------------------------------

def parse_args(argv: Iterable[str] | None = None) -> Tuple[argparse.Namespace, argparse.ArgumentParser]:
    """
    Parse command-line arguments.

    Args:
        argv: Optional list of arguments to parse. If None, uses sys.argv.

    Returns:
        argparse.Namespace: Parsed arguments as a Namespace object.
    """

    # ------------------------------------------------

    parser = __build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return args, parser

# -------------------------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    args, parser = parse_args()

    from .logging import log_args_by_group
    log_args_by_group(args, parser)
