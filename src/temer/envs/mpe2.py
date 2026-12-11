from dataclasses import dataclass
from functools import partial
import importlib

import numpy as np

from temer.envs.rewards import broadcast_team_reward
from temer.envs.vectorization import MultiprocessVectorEnv
from temer.specs import EnvironmentBatch, EnvironmentSpec, EnvironmentStep, RepresentationBatch, RepresentationSpec


# MPE2 observation representations
#
# | Task             | Local vector                       | Local entity tokens                  |
# |------------------|------------------------------------|--------------------------------------|
# | simple_spread    | self, landmarks, other agents      | self x1, landmark x3, other agent x2 |
# | simple_line      | self and landmark positions        | self x1, landmark x2                 |
# | simple_formation | self and landmark position         | self x1, landmark x1                 |
#
# Global vectors and entity sequences contain each agent and landmark exactly once in absolute
# coordinates. They are reconstructed from the accurate self state and landmark-relative positions.
#
# | Entity type | Local token fields, zero-padded to 4  | Used dimensions |
# |-------------|---------------------------------------|-----------------|
# | Self        | velocity, absolute position           | 4               |
# | Landmark    | position relative to observing agent  | 2               |
# | Other agent | position relative to observing agent  | 2               |
#
# Global tokens use the same types: agents (type Self) hold velocity and absolute position, landmarks their absolute position.


# The simple_spread communication tail is omitted because all agents are silent and it is always zero.
# simple_spread vector observation: self (4) + landmarks (2 * num_landmarks) + other agents (2 * (num_agents - 1))
# simple_spread vector state: agents (4 * num_agents) + landmarks (2 * num_landmarks) (using absolute positions for all agents and landmarks)
# simple_spread entity observation: [self (4), landmark (2) * num_landmarks, other agent (2) * (num_agents - 1)]
# simple_spread entity state: [agent (4) * num_agents, landmark (2) * num_landmarks] (using absolute positions for all agents and landmarks)
# simple_line vector observation: self (4) + landmarks (2 * num_landmarks)
# simple_line vector state: agents (4 * num_agents) + landmarks (2 * num_landmarks) (using absolute positions for all agents and landmarks)
# simple_line entity observation: [self (4), landmark (2) * num_landmarks]
# simple_line entity state: [agent (4) * num_agents, landmark (2) * num_landmarks] (using absolute positions for all agents and landmarks)
# simple_formation vector observation: [self (4) + landmarks (2 * num_landmarks)]
# simple_formation vector state: [agent (4) * num_agents, landmark (2) * num_landmarks] (using absolute positions for all agents and landmarks)
# simple_formation entity observation: [self (4), landmark (2) * num_landmarks]
# simple_formation entity state: [agent (4) * num_agents, landmark (2) * num_landmarks] (using absolute positions for all agents and landmarks)


MPE2_ENTITY_DIM = 4
MPE2_ENTITY_TYPE_DIMS = (4, 2, 2)
LANDMARK_ENTITY_TYPE = 1
OTHER_AGENT_ENTITY_TYPE = 2


MPE2_REWARD_AGGREGATION = {"simple_spread": "sum", "simple_line": "shared", "simple_formation": "shared"}
MPE2_MODULES = {"simple_spread": "simple_spread_v3", "simple_line": "simple_line_v1", "simple_formation": "simple_formation_v1"}


@dataclass(frozen=True)
class MPE2Config:
    task: str
    num_envs: int
    reward_scale: float
    # Episodic delayed reward (task simple_spread-sparse in the paper): the team reward of every step is withheld and
    # the episode's sum is given at its last step (zero before). The episode end is then a termination, not a
    # time-limit truncation: no reward follows it, so there is no value to bootstrap.
    # False = the native per-step reward with the episode end as truncation (the dense tasks).
    delayed_reward: bool


@dataclass(frozen=True)
class MPE2EntityLayout:
    task: str
    num_agents: int
    observation_dim: int
    num_landmarks: int

    @property
    def local_vector_dim(self) -> int:
        return 4 + 2 * self.num_landmarks + (2 * (self.num_agents - 1) if self.task == "simple_spread" else 0)

    @property
    def global_vector_dim(self) -> int:
        return 4 * self.num_agents + 2 * self.num_landmarks

    @classmethod
    def from_task(cls, task: str, num_agents: int, observation_dim: int):
        if task == "simple_spread":
            expected = 4 + 2 * num_agents + 4 * (num_agents - 1)
            if observation_dim != expected:
                raise ValueError(f"simple_spread observation has {observation_dim} values, expected {expected}")
            return cls(task, num_agents, observation_dim, num_agents)
        expected_dims = {"simple_line": (8, 2), "simple_formation": (6, 1)}
        if task not in expected_dims:
            raise KeyError(f"unsupported MPE2 task {task!r}")
        expected, num_landmarks = expected_dims[task]
        if observation_dim != expected:
            raise ValueError(f"{task} observation has {observation_dim} values, expected {expected}")
        return cls(task, num_agents, observation_dim, num_landmarks)

    @property
    def num_entities(self) -> int:
        return 1 + self.num_landmarks + (self.num_agents - 1 if self.task == "simple_spread" else 0)

    @property
    def local_spec(self) -> RepresentationSpec:
        return RepresentationSpec(self.local_vector_dim, self.num_entities, MPE2_ENTITY_DIM, MPE2_ENTITY_TYPE_DIMS)

    @property
    def global_spec(self) -> RepresentationSpec:
        return RepresentationSpec(
            self.global_vector_dim,
            self.num_agents + self.num_landmarks,
            MPE2_ENTITY_DIM,
            MPE2_ENTITY_TYPE_DIMS,
        )


class MPE2Env(MultiprocessVectorEnv):
    """Vectorized adapter for cooperative MPE2 tasks."""

    def __init__(self, config: MPE2Config):
        self.config = config
        super().__init__(config.num_envs, partial(_MPE2Instance, config.task, config.reward_scale, config.delayed_reward))


class _MPE2Instance:
    def __init__(self, task: str, reward_scale: float, delayed_reward: bool):
        self.task = task
        self.delayed_reward = bool(delayed_reward)
        self._reward_aggregation = MPE2_REWARD_AGGREGATION[task]
        self._env = _make_parallel_env(task)
        self.agent_ids = tuple(self._env.possible_agents)
        first_agent = self.agent_ids[0]
        observation_shape = tuple(int(dim) for dim in self._env.observation_space(first_agent).shape)
        obs_dim = int(np.prod(observation_shape))
        self._entity_layout = MPE2EntityLayout.from_task(task, len(self.agent_ids), obs_dim)
        self.spec = EnvironmentSpec(
            num_agents=len(self.agent_ids),
            num_actions=int(self._env.action_space(first_agent).n),
            episode_horizon=int(self._env.unwrapped.max_cycles),
            local=self._entity_layout.local_spec,
            global_state=self._entity_layout.global_spec,
            agent_ids=self.agent_ids,
            reward_scale=reward_scale,
        )
        self._last_obs = {agent_id: np.zeros(obs_dim, dtype=np.float32) for agent_id in self.agent_ids}
        self._active = np.zeros(self.spec.num_agents, dtype=bool)
        self._step = 0
        self._episode_return = 0.0
        self._withheld_reward = np.zeros(self.spec.num_agents, dtype=np.float32)
        self._done = True

    def reset(self, seed: int | None = None) -> EnvironmentBatch:
        obs, _ = self._env.reset(seed=seed)
        self._last_obs = self._flat_obs_dict(obs)
        self._active = np.asarray([agent_id in obs for agent_id in self.agent_ids], dtype=bool)
        self._step = 0
        self._episode_return = 0.0
        self._withheld_reward[:] = 0.0
        self._done = False
        return self._batch()

    def step(self, actions: np.ndarray) -> EnvironmentStep:
        actions = np.asarray(actions, dtype=np.int64)
        expected = (self.spec.num_agents,)
        if actions.shape != expected:
            raise ValueError(f"actions have shape {actions.shape}, expected {expected}")
        if self._done:
            raise RuntimeError("finished MPE2 environments must be reset before stepping")
        active_before_step = self._active.copy()
        active_actions = actions[active_before_step]
        if np.any((active_actions < 0) | (active_actions >= self.spec.num_actions)):
            raise ValueError("active MPE2 agent action is outside the configured categorical range")
        action_dict = {agent_id: int(actions[index]) for index, agent_id in enumerate(self.agent_ids) if active_before_step[index]}
        obs, rewards, terminated, truncated, infos = self._env.step(action_dict)
        self._last_obs.update(self._flat_obs_dict(obs))
        self._active = np.asarray([agent_id in obs and not bool(terminated.get(agent_id, False) or truncated.get(agent_id, False)) for agent_id in self.agent_ids], dtype=bool)
        raw_rewards = np.asarray([float(rewards.get(agent_id, 0.0)) for agent_id in self.agent_ids], dtype=np.float32)
        reward_array, team_reward = broadcast_team_reward(raw_rewards, active_before_step, self._reward_aggregation, self.task)
        self._step += 1
        self._episode_return += team_reward
        env_terminated = bool(terminated) and all(bool(value) for value in terminated.values())
        env_truncated = self._step >= self.spec.episode_horizon or (bool(truncated) and all(bool(value) for value in truncated.values()))
        self._done = env_terminated or env_truncated
        if self.delayed_reward:
            self._withheld_reward += reward_array
            reward_array = self._withheld_reward.copy() if self._done else np.zeros_like(reward_array)
            env_terminated, env_truncated = self._done, False
        info = [{
            "episode_return": float(self._episode_return),
            "episode_length": int(self._step),
            "raw_agent_rewards": raw_rewards.tolist(),
            "team_reward": team_reward,
            "reward_aggregation": self._reward_aggregation,
            "delayed_reward": self.delayed_reward,
            "mpe2_infos": infos,
        }]
        step = EnvironmentStep(self._batch(), reward_array[None, :], np.asarray([env_terminated]), np.asarray([env_truncated and not env_terminated]), info)
        step.validate(1, self.spec)
        return step

    def reset_done(self, done: bool) -> EnvironmentBatch:
        if done and not self._done:
            raise ValueError("cannot reset an MPE2 environment that is not done")
        return self.reset() if done else self._batch()

    def close(self) -> None:
        self._env.close()

    def _flat_obs_dict(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {agent_id: np.asarray(value, dtype=np.float32).reshape(-1) for agent_id, value in obs.items()}

    def _batch(self) -> EnvironmentBatch:
        local_vector = np.stack([self._last_obs[agent_id] for agent_id in self.agent_ids], axis=0)[None, ...]
        local, global_state = tokenize_mpe2(local_vector, self._active[None, :], self._entity_layout)
        available_actions = np.ones((1, self.spec.num_agents, self.spec.num_actions), dtype=bool)
        available_actions[~self._active[None, :]] = False
        batch = EnvironmentBatch(local, global_state, available_actions, self._active[None, :].copy())
        batch.validate(1, self.spec)
        return batch


def _make_parallel_env(task: str):
    try:
        module_name = MPE2_MODULES[task]
    except KeyError as exc:
        raise KeyError(f"unsupported MPE2 task {task!r}") from exc
    module = importlib.import_module(f"mpe2.{module_name}")
    return module.parallel_env()


def tokenize_mpe2(
    local_vector: np.ndarray, active_agent_mask: np.ndarray, layout: MPE2EntityLayout
) -> tuple[RepresentationBatch, RepresentationBatch]:
    """Tokenize MPE2 vectors into task-visible self, landmark, and other-agent entities."""
    local_vector = np.asarray(local_vector, dtype=np.float32)
    active_agent_mask = np.asarray(active_agent_mask, dtype=bool)
    expected_vector_shape = (local_vector.shape[0], layout.num_agents, layout.observation_dim)
    if local_vector.shape != expected_vector_shape:
        raise ValueError(f"MPE2 observations have shape {local_vector.shape}, expected {expected_vector_shape}")
    if active_agent_mask.shape != local_vector.shape[:2]:
        raise ValueError(f"active_agent_mask has shape {active_agent_mask.shape}, expected {local_vector.shape[:2]}")
    num_envs = local_vector.shape[0]
    entities = np.zeros((num_envs, layout.num_agents, layout.num_entities, MPE2_ENTITY_DIM), dtype=np.float32)
    entity_types = np.zeros(entities.shape[:-1], dtype=np.int64)
    entity_mask = np.zeros(entities.shape[:-1], dtype=bool)
    for env_index in range(num_envs):
        for agent_index in range(layout.num_agents):
            if not active_agent_mask[env_index, agent_index]:
                continue
            vector = local_vector[env_index, agent_index]
            entities[env_index, agent_index, 0, :4] = vector[:4]
            offset = 4
            for landmark_index in range(layout.num_landmarks):
                token_index = 1 + landmark_index
                entities[env_index, agent_index, token_index, :2] = vector[offset:offset + 2]
                entity_types[env_index, agent_index, token_index] = LANDMARK_ENTITY_TYPE
                offset += 2
            if layout.task == "simple_spread":
                other_positions = vector[offset:offset + 2 * (layout.num_agents - 1)].reshape(layout.num_agents - 1, 2)
                start = 1 + layout.num_landmarks
                entities[env_index, agent_index, start:, :2] = other_positions
                entity_types[env_index, agent_index, start:] = OTHER_AGENT_ENTITY_TYPE
            entity_mask[env_index, agent_index] = True
    local = RepresentationBatch(local_vector[..., :layout.local_vector_dim].copy(), entities, entity_types, entity_mask)

    agent_states = local_vector[..., :4]
    landmark_rel_positions = local_vector[:, 0, 4:4 + 2 * layout.num_landmarks].reshape(num_envs, layout.num_landmarks, 2)
    landmark_abs_positions = landmark_rel_positions + agent_states[:, 0, None, 2:4]
    global_entities = np.zeros((num_envs, layout.num_agents + layout.num_landmarks, MPE2_ENTITY_DIM), dtype=np.float32)
    global_entities[:, :layout.num_agents] = agent_states
    global_entities[:, layout.num_agents:, :2] = landmark_abs_positions
    global_entity_types = np.zeros(global_entities.shape[:-1], dtype=np.int64)
    global_entity_types[:, layout.num_agents:] = LANDMARK_ENTITY_TYPE
    global_entity_mask = np.ones(global_entities.shape[:-1], dtype=bool)
    global_vector = np.concatenate([agent_states.reshape(num_envs, -1), landmark_abs_positions.reshape(num_envs, -1)], axis=-1)
    global_state = RepresentationBatch(global_vector, global_entities, global_entity_types, global_entity_mask)
    return local, global_state
