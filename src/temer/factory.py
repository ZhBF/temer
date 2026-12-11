"""Builds the environment, networks and trainers of a validated configuration.

Construction order matters for reproducibility: parameters are initialized from the global torch RNG in the order
environment -> actor -> critic -> (TEMER) discriminator.
"""
from pathlib import Path

import torch

from temer.config import ALGORITHM_REPRESENTATION
from temer.data.episodes import EpisodeArchive, TransitionDataset
from temer.envs.mpe2 import MPE2Config, MPE2Env
from temer.imitation.discriminator import DiscriminatorConfig, DiscriminatorTrainer, TransitionDiscriminator
from temer.mappo.trainer import ADAM_EPSILON, PPOConfig, RMAPPOTrainer
from temer.models.actor import RecurrentActor
from temer.models.critic import CentralizedRecurrentCritic
from temer.specs import EnvironmentSpec
from temer.training.session import SessionConfig, TrainingSession


def make_environment(environment: dict, num_envs: int | None = None) -> MPE2Env:
    """Vectorized MPE2 environment; `num_envs` overrides environment.num_envs (evaluation)."""
    return MPE2Env(
        MPE2Config(
            task=environment["task"],
            num_envs=int(environment["num_envs"] if num_envs is None else num_envs),
            reward_scale=float(environment["reward_scale"]),
            delayed_reward=bool(environment["delayed_reward"]),
        )
    )


def make_actor(config: dict, env_spec: EnvironmentSpec) -> RecurrentActor:
    actor = config["actor"]
    representation = ALGORITHM_REPRESENTATION[config["algorithm"]]
    return RecurrentActor(env_spec, representation, int(actor["hidden_dim"]), int(actor["encoder_layers"]), int(actor["recurrent_layers"]))


def build_training_session(config: dict, device: torch.device) -> TrainingSession:
    """Environment, actor, critic, MAPPO trainer and, for TEMER, the discriminator with its demonstrations."""
    env = make_environment(config["environment"])
    actor = make_actor(config, env.spec).to(device)
    critic_config = config["critic"]
    representation = ALGORITHM_REPRESENTATION[config["algorithm"]]
    critic = CentralizedRecurrentCritic(
        env.spec, representation, int(critic_config["hidden_dim"]), int(critic_config["encoder_layers"]), int(critic_config["recurrent_layers"])
    ).to(device)
    mappo_config = config["mappo"]
    ppo_config = PPOConfig(
        clip_ratio=float(mappo_config["clip_ratio"]),
        ppo_epochs=int(mappo_config["ppo_epochs"]),
        num_mini_batches=int(mappo_config["num_mini_batches"]),
        chunk_length=int(mappo_config["chunk_length"]),
        entropy_coefficient=float(mappo_config["entropy_coefficient"]),
        value_loss_coefficient=float(mappo_config["value_loss_coefficient"]),
        max_grad_norm=float(mappo_config["max_grad_norm"]),
        huber_delta=float(mappo_config["huber_delta"]),
        actor_learning_rate=float(config["actor"]["learning_rate"]),
        critic_learning_rate=float(critic_config["learning_rate"]),
    )
    mappo = RMAPPOTrainer(actor, critic, ppo_config, device)
    training = config["training"]
    discriminator = None
    demonstrations = None
    if config["algorithm"] == "temer":
        discriminator_config = config["discriminator"]
        archive = EpisodeArchive.load(Path(discriminator_config["demonstrations"]))
        _validate_demonstrations(archive, env.spec)
        model = TransitionDiscriminator(env.spec, int(discriminator_config["hidden_dim"]), int(discriminator_config["encoder_layers"])).to(device)
        discriminator = DiscriminatorTrainer(
            model,
            DiscriminatorConfig(learning_rate=float(discriminator_config["learning_rate"]), max_grad_norm=float(discriminator_config["max_grad_norm"])),
            ADAM_EPSILON,
        )
        demonstrations = TransitionDataset(archive)
        session_config = SessionConfig(
            rollout_horizon=int(training["rollout_horizon"]),
            gamma=float(training["gamma"]),
            gae_lambda=float(training["gae_lambda"]),
            guidance_alpha=float(training["guidance_alpha"]),
            discriminator_updates=int(training["discriminator_updates"]),
            discriminator_batch_size=int(training["discriminator_batch_size"]),
        )
    else:
        session_config = SessionConfig(int(training["rollout_horizon"]), float(training["gamma"]), float(training["gae_lambda"]))
    return TrainingSession(env, actor, critic, mappo, session_config, device, int(config["seed"]), discriminator, demonstrations)


def _validate_demonstrations(archive: EpisodeArchive, env_spec: EnvironmentSpec) -> None:
    """Fail before training when the demonstration arrays do not match the environment's shapes."""
    expected_shapes = {
        "local_vector": (env_spec.num_agents, env_spec.local.vector_dim),
        "local_entities": (env_spec.num_agents, env_spec.local.num_entities, env_spec.local.entity_dim),
        "local_entity_types": (env_spec.num_agents, env_spec.local.num_entities),
        "local_entity_mask": (env_spec.num_agents, env_spec.local.num_entities),
        "global_vector": (env_spec.global_state.vector_dim,),
        "global_entities": (env_spec.global_state.num_entities, env_spec.global_state.entity_dim),
        "global_entity_types": (env_spec.global_state.num_entities,),
        "global_entity_mask": (env_spec.global_state.num_entities,),
        "available_actions": (env_spec.num_agents, env_spec.num_actions),
        "active_agent_mask": (env_spec.num_agents,),
        "environment_rewards": (env_spec.num_agents,),
    }
    for episode_index, episode in enumerate(archive.episodes):
        for name, expected_shape in expected_shapes.items():
            actual_shape = getattr(episode, name).shape[1:]
            if actual_shape != expected_shape:
                raise ValueError(f"demonstration episode {episode_index} {name} has trailing shape {actual_shape}, expected {expected_shape}")
    expected_type_dims = ",".join(str(dim) for dim in env_spec.global_state.entity_type_dims)
    if archive.metadata.get("entity_type_dims") != expected_type_dims:
        raise ValueError(f"demonstration entity type dimensions {archive.metadata.get('entity_type_dims')!r} do not match the environment ({expected_type_dims!r})")
