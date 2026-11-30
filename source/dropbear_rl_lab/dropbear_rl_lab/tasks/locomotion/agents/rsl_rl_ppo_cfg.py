# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class BasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 64           # up from 24
    max_iterations = 80000
    save_interval = 200
    experiment_name = ""             # task name
    empirical_normalization = True   # normalize obs/returns

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,  # Back to safe default
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,           # consider annealing to 0.002 after 10–20k iters
        num_learning_epochs=5,
        num_mini_batches=8,          # more stable
        learning_rate=2.5e-4,        # safer default
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.008,            # slightly tighter
        max_grad_norm=1.0,
    )
