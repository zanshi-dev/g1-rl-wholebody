"""PPO baseline for RSL-RL 3.0.1."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class MotionTrackingPPORunnerCfg(
    RslRlOnPolicyRunnerCfg
):

    seed = 42

    num_steps_per_env = 24
    max_iterations = 500

    save_interval = 500

    experiment_name = "g1_motion_tracking"
    run_name = "squat_uniform"

    logger = "tensorboard"

    obs_groups = {
        "policy": ["policy"],
        "critic": ["critic"],
    }

    # Clipping is performed in MotionTrackingEnv.
    clip_actions = None

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,

        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],

        activation="elu",

        # Actor uses explicit deployment-compatible scales.
        actor_obs_normalization=False,

        # Critic is training-only.
        critic_obs_normalization=True,
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,

        clip_param=0.2,
        entropy_coef=0.005,

        num_learning_epochs=5,
        num_mini_batches=4,

        learning_rate=1.0e-3,
        schedule="adaptive",

        gamma=0.99,
        lam=0.95,

        desired_kl=0.01,
        max_grad_norm=1.0,
    )
