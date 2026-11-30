#!/usr/bin/env python

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common CLI arguments for SKRL training and playing scripts."""

import argparse
import gymnasium as gym
import yaml
from typing import Any


def add_skrl_cli_args(parser: argparse.ArgumentParser) -> None:
    """Add SKRL CLI arguments to the parser.
    
    Args:
        parser: The argument parser to add arguments to.
    """
    # SKRL specific arguments
    parser.add_argument(
        "--ml_framework", 
        type=str, 
        default="torch", 
        choices=["torch", "jax"], 
        help="The ML framework to use."
    )


def parse_skrl_cfg(task_name: str, args: argparse.Namespace) -> dict[str, Any]:
    """Parse SKRL configuration for the given task.
    
    Args:
        task_name: Name of the task.
        args: Parsed command line arguments.
        
    Returns:
        Dictionary containing the SKRL configuration.
    """
    # get the configuration file path from the task
    try:
        env_spec = gym.spec(task_name)
        if "skrl_cfg_entry_point" in env_spec.kwargs:
            skrl_cfg_entry_point = env_spec.kwargs["skrl_cfg_entry_point"]
            
            # parse the entry point to get module and config file
            if ":" in skrl_cfg_entry_point:
                module_name, config_file = skrl_cfg_entry_point.split(":")
                
                # import the module to get the path
                import importlib
                module = importlib.import_module(module_name)
                config_path = module.__path__[0] + "/" + config_file
                
                # load the YAML configuration
                with open(config_path, "r") as f:
                    cfg = yaml.safe_load(f)
                    
                return cfg
            else:
                raise ValueError(f"Invalid skrl_cfg_entry_point format: {skrl_cfg_entry_point}")
        else:
            raise ValueError(f"No SKRL configuration found for task: {task_name}")
            
    except Exception as e:
        raise ValueError(f"Failed to load SKRL configuration for task '{task_name}': {e}")

