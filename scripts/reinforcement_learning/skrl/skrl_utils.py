#!/usr/bin/env python

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utilities for SKRL integration with Isaac Lab."""

import gymnasium as gym
import torch
from typing import Any, Dict


class SkrlVecEnvWrapper(gym.Wrapper):
    """Wrapper to make Isaac Lab environments compatible with SKRL."""

    def __init__(self, env):
        """Initialize the SKRL wrapper.
        
        Args:
            env: The Isaac Lab environment to wrap.
        """
        super().__init__(env)
        self._env = env

    @property
    def num_envs(self) -> int:
        """Number of environments."""
        return self.unwrapped.num_envs

    @property
    def device(self) -> torch.device:
        """Device used by the environment."""
        return self.unwrapped.device

    def seed(self, seed: int = None):
        """Set seed for the environment."""
        if hasattr(self.unwrapped, 'seed'):
            return self.unwrapped.seed(seed)
        return None

    def reset(self, **kwargs):
        """Reset the environment."""
        obs, info = self._env.reset(**kwargs)
        return obs, info

    def step(self, actions):
        """Step the environment."""
        return self._env.step(actions)


def process_skrl_cfg(cfg: Dict[str, Any], env: gym.Env) -> Dict[str, Any]:
    """Process SKRL configuration for the given environment.
    
    Args:
        cfg: The SKRL configuration dictionary.
        env: The environment.
        
    Returns:
        Processed configuration dictionary.
    """
    # Import SKRL components
    try:
        from skrl.models.torch import Model, GaussianMixin, DeterministicMixin
        from skrl.utils.model_instantiators.torch import deterministic_model, gaussian_model
    except ImportError:
        raise ImportError("SKRL is not installed. Please install it using 'pip install skrl[torch]'.")

    # Process models configuration
    if "models" in cfg:
        models_cfg = cfg["models"]
        
        # Process policy model
        if "policy" in models_cfg:
            policy_cfg = models_cfg["policy"]
            if "network" not in policy_cfg:
                # Create policy network
                policy_cfg["network"] = gaussian_model(
                    observation_space=env.observation_space,
                    action_space=env.action_space,
                    device=env.device,
                    **policy_cfg
                )
        
        # Process value model
        if "value" in models_cfg:
            value_cfg = models_cfg["value"]
            if "network" not in value_cfg:
                # Create value network
                value_cfg["network"] = deterministic_model(
                    observation_space=env.observation_space,
                    action_space=gym.spaces.Box(low=-1, high=1, shape=(1,)),  # Single value output
                    device=env.device,
                    **value_cfg
                )

    return cfg

