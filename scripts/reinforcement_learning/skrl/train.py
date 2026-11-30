#!/usr/bin/env python

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agents with SKRL."""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with SKRL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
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
from datetime import datetime

import carb

from isaaclab.envs import (
    DirectRLEnv,
    DirectRLEnvCfg,
    ManagerBasedRLEnv,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_pickle, dump_yaml

# Import extensions to set up environment tasks
import dropbear_walk  # noqa: F401

from .skrl_utils import SkrlVecEnvWrapper, process_skrl_cfg


def main():
    """Train an RL agent with SKRL."""
    # parse configuration
    env_cfg: DirectRLEnvCfg | ManagerBasedRLEnvCfg
    agent_cfg: dict = cli_args.parse_skrl_cfg(args_cli.task, args_cli)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "skrl", agent_cfg["agent"]["experiment"]["directory"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg["agent"]["experiment"]["experiment_name"]:
        log_dir += f'_{agent_cfg["agent"]["experiment"]["experiment_name"]}'
    # set directory into agent config
    agent_cfg["agent"]["experiment"]["directory"] = log_root_path
    agent_cfg["agent"]["experiment"]["experiment_name"] = log_dir
    # update log_dir
    log_dir = os.path.join(log_root_path, log_dir)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    # read configurations about the environment
    # -- extract basic properties
    env_name = args_cli.task
    # -- extract environment properties
    env_cfg = gym.spec(env_name).kwargs["env_cfg_entry_point"]()
    # -- override environment config parameters
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    # create isaac environment
    env = gym.make(env_name, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for SKRL
    env = SkrlVecEnvWrapper(env)  # same as: `wrap_env(env, wrapper="isaaclab")`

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

    # trainers
    from skrl.trainers.torch import SequentialTrainer

    # instantiate memory
    memory = RandomMemory(memory_size=agent_cfg["memory"]["memory_size"], num_envs=env.num_envs, device=env.device)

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

    # instantiate trainer
    trainer = SequentialTrainer(cfg=agent_cfg["trainer"], env=env, agents=agent)

    # start training
    trainer.train()

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
