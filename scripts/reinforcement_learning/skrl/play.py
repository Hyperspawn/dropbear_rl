#!/usr/bin/env python

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from SKRL."""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent from SKRL.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--checkpoint", type=str, default=None, help="Path to model checkpoint or directory containing checkpoints."
)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# append SKRL cli arguments
cli_args.add_skrl_cli_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import torch

import carb

from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.utils.dict import print_dict

# Import extensions to set up environment tasks
import dropbear_walk  # noqa: F401

from .skrl_utils import SkrlVecEnvWrapper, process_skrl_cfg


def main():
    """Play with SKRL agent."""
    # parse configuration
    env_cfg: DirectRLEnvCfg | ManagerBasedRLEnvCfg
    agent_cfg: dict = cli_args.parse_skrl_cfg(args_cli.task, args_cli)

    # create isaac environment
    env_name = args_cli.task
    env_cfg = gym.spec(env_name).kwargs["env_cfg_entry_point"]()
    # -- override environment config parameters
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    # create isaac environment
    env = gym.make(env_name, cfg=env_cfg)
    # wrap around environment for SKRL
    env = SkrlVecEnvWrapper(env)

    # set seed for the environment
    env.seed(args_cli.seed)

    # import agents from skrl
    # note: this is done here to avoid importing skrl before initializing isaac sim app
    try:
        import skrl
    except ImportError:
        carb.log_error("SKRL is not installed. Please install it using 'pip install skrl[torch]'.")
        raise

    # configure and instantiate SKRL components
    agent_cfg = process_skrl_cfg(agent_cfg, env)

    # agents
    from skrl.agents.torch.ppo import PPO

    # memories
    from skrl.memories.torch import RandomMemory

    # instantiate memory (any memory can be used for playing)
    memory = RandomMemory(memory_size=1, num_envs=env.num_envs, device=env.device)

    # instantiate models
    models = {}
    # non-shared models
    if not agent_cfg["models"]["separate"]:
        models["policy"] = agent_cfg["models"]["policy"]["network"]
        models["value"] = agent_cfg["models"]["value"]["network"]
    else:
        raise NotImplementedError("Shared models are not supported yet.")

    # instantiate agent
    agent = PPO(
        models=models,
        memory=memory,
        cfg=agent_cfg["agent"],
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=env.device,
    )

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "skrl", agent_cfg["agent"]["experiment"]["directory"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")

    # get checkpoint path
    if args_cli.checkpoint is None:
        checkpoint_path = None
        # find latest checkpoint in log directory
        # -- get all directories in log directory starting with datetime
        log_dirs = [
            os.path.join(log_root_path, d)
            for d in os.listdir(log_root_path)
            if os.path.isdir(os.path.join(log_root_path, d))
        ]
        log_dirs.sort()
        # -- get latest directory
        if log_dirs:
            checkpoint_dir = log_dirs[-1]
            # -- check if checkpoints directory exists
            checkpoint_dir = os.path.join(checkpoint_dir, "checkpoints")
            if os.path.exists(checkpoint_dir):
                checkpoint_path = checkpoint_dir
    else:
        checkpoint_path = args_cli.checkpoint

    if checkpoint_path is None:
        raise ValueError(
            f"No checkpoint found at path: {checkpoint_path}. Please specify a valid checkpoint path."
        )

    # load checkpoint
    if os.path.isdir(checkpoint_path):
        # find latest checkpoint in directory
        checkpoints = [f for f in os.listdir(checkpoint_path) if f.endswith(".pt")]
        if checkpoints:
            checkpoints.sort()
            checkpoint_path = os.path.join(checkpoint_path, checkpoints[-1])
        else:
            raise ValueError(f"No checkpoint found in directory: {checkpoint_path}")

    print(f"[INFO] Loading model checkpoint from: {checkpoint_path}")

    # load the checkpoint
    agent.load(checkpoint_path)

    # set agent to evaluation mode
    agent.set_running_mode("eval")

    # reset environment
    obs, _ = env.reset()
    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = agent.act(obs, timestep=0, timesteps=0)[0]
            # env stepping
            obs, _, _, _, _ = env.step(actions)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
