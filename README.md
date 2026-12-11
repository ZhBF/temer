# TEMER

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

**Transition-Enhanced Multi-agent reinforcement learning with Entity Representations**

Official code for the paper *Joint State-Transition Guidance for Cooperative Multi-Agent Reinforcement Learning from Action-Free Demonstrations*
by Baofeng Zhang and Keisuke Fujii. The paper is currently under review.
The code is being cleaned up and released progressively (see [Release status](#release-status)).

[Project page](https://zhbf.github.io/temer/)

## Overview

Learning coordinated policies efficiently within a limited interaction budget is challenging when environment rewards provide insufficient feedback,
as with sparse or delayed rewards. Demonstrations can guide exploration, but their actions are often unavailable or incompatible with the learner's action space.

TEMER is a centralized training with decentralized execution (CTDE) framework for cooperative multi-agent reinforcement learning from **action-free demonstrations**.

- **Joint state-transition guidance.** A single centralized discriminator compares consecutive global-state transitions $`(s_t, s_{t+1})`$ of the learner with those of the demonstrations,
  so the guidance retains the joint multi-agent structure rather than matching each agent's observations separately.
- **Bounded, horizon-normalized auxiliary reward.** The discriminator output is turned into a bounded, zero-centered reward that is added to the environment reward,
  with its discounted contribution per episode normalized by the episode horizon.
- **Entity-centric Transformer.** Observations and global states are encoded as sets of entities, giving permutation-invariant global representations
  while each actor keeps the identity of the agent it controls.

![TEMER framework](docs/assets/framework.png)

## Method

During centralized training, decentralized recurrent actors interact with the environment, a centralized recurrent critic supports MAPPO updates,
and a transition discriminator $`D_\psi`$ distinguishes demonstration transitions from policy transitions. Its logit $`d_\psi(\xi_t)`$ for the
transition $`\xi_t`$ between consecutive global states $`s_t`$ and $`s_{t+1}`$ is mapped to a bounded reward

$$r_t^{\mathrm{imit}} = 2\,\mathrm{sigmoid}\big(d_\psi(\xi_t)\big) - 1 \in (-1, 1),$$

which is zero when the discriminator is maximally uncertain. Each agent $`i`$ receives the integrated reward

$$r_t^i = \bar r_t^{\mathrm{env}} + \alpha\,\eta_H\, m_t^i\, r_t^{\mathrm{imit}}, \qquad \eta_H = \frac{1-\gamma}{1-\gamma^H},$$

where $`\bar r_t^{\mathrm{env}}`$ is the normalized environment reward, $`\alpha`$ the guidance coefficient, $`m_t^i \in \{0,1\}`$ indicates whether the episode of agent $`i`$ is still running, $`\gamma`$ the discount factor, and $`H`$ the episode horizon.
The normalization keeps the discounted guidance per episode bounded by $`\alpha`$ independently of $`H`$.
During decentralized execution, each agent keeps only its recurrent actor and local entity encoder.

The actor, critic and discriminator share the same entity-encoder design with separate parameters.
Type-specific projections map heterogeneous entity features to a common width, and a Transformer without positional encodings models interactions among valid entities.
The actor reads out the contextualized self token; the critic and discriminator use masked mean pooling.

![Entity-centric Transformer](docs/assets/networks.png)

## Results

We evaluate fixed-budget learning efficiency (normalized area under the learning curve, AUC, five seeds) on 14 cooperative tasks,
with demonstrations from a reference policy:

| Benchmark | Tasks |
|---|---|
| GFootball | 3vs1, passshoot, runpassshoot |
| MPE2 | simple_spread, simple_line, simple_formation, simple_spread-sparse |
| SMAC | 3m, 8m, 3s_vs_3z, 5m_vs_6m, 25m, 3m-sparse, 8m-sparse |

- TEMER learns significantly faster than MAPPO on 10 tasks, and than the action-free baselines GAIfO, DM² and Swarm-LfO on 11 to 12 tasks.
- Adding transition guidance to the same entity model significantly accelerates learning on 5 tasks, primarily where rewards are sparse
  or coordinated exploration is difficult; on other tasks, the entity representation accounts for the gains.
- In controlled synthetic experiments, TEMER's single discriminator distinguishes joint transition structure that single-agent observation discriminators cannot.

![Main comparison](docs/assets/main_curves.png)

*Training curves of MAPPO, the action-free baselines GAIfO, DM² and Swarm-LfO, and TEMER on all 14 tasks: mean environment reward per environment step over five seeds; shaded regions show one standard deviation. The curve of Swarm-LfO starts with its random-exploration phase.*

## Release status

The released code runs MAPPO and TEMER on the MPE2 tasks.

| Component | Status |
|---|---|
| Entity and vector encoders, recurrent actor and critic, MAPPO trainer | released |
| Transition discriminator and bounded, horizon-normalized guidance reward | released |
| MPE2 adapter and configurations (simple_spread, simple_line, simple_formation, simple_spread-sparse) | released |
| [Demonstration datasets](https://github.com/ZhBF/temer/releases/tag/demonstrations-v1) for GFootball, MPE2 and SMAC | released |
| SMAC adapter and configurations (3m, 8m, 3s_vs_3z, 5m_vs_6m, 25m, 3m-sparse, 8m-sparse) | planned |
| GFootball adapter and configurations (3vs1, passshoot, runpassshoot) | planned |
| Baselines (GAIfO, DM², Swarm-LfO) | planned |
| Ablation variants | planned |
| Demonstration collection | planned |
| Checkpoints of the paper's MAPPO and TEMER runs | planned |

## Installation

Python 3.10 or later. The pinned versions are those of the environment that produced the paper's results.

```bash
git clone https://github.com/ZhBF/temer.git
cd temer
pip install -e .
```

Download the demonstration datasets and unzip them in `data/` (see [data/README.md](data/README.md)):

```bash
gh release download demonstrations-v1 -R ZhBF/temer -D data
cd data && unzip gfootball.zip && unzip mpe2.zip && unzip smac.zip
```

## Usage

Run from the repository root (paths in configurations are relative to it). Each configuration in `configs/mpe2/<task>/`
(simple_spread-sparse: `configs/mpe2/simple_spread_sparse/`) is the paper's setting with seed 0; change `seed` and `output_dir` for other seeds and `device` (`cuda` or `cpu`) as needed.

```bash
# Train TEMER or MAPPO
python -m temer.cli train --config configs/mpe2/simple_spread/temer.yaml
python -m temer.cli train --config configs/mpe2/simple_spread/mappo.yaml

# Resume an interrupted run
python -m temer.cli train --config configs/mpe2/simple_spread/temer.yaml --resume runs/mpe2/simple_spread/temer/seed0/checkpoint_latest.pt

# Greedy evaluation as in the paper (1000 episodes, 8 environments, environment seed = the run's seed)
python -m temer.cli eval --config configs/mpe2/simple_spread/temer.yaml \
    --checkpoint runs/mpe2/simple_spread/temer/seed0/checkpoint.pt \
    --output-dir runs/mpe2/simple_spread/temer/seed0/eval --num-episodes 1000 --num-envs 8 --seed 0

# Tests
python -m unittest discover tests
```

A run writes `metrics.jsonl` (one record per update; `environment_reward` is the mean environment reward per
environment step, the quantity of the paper's training curves), `checkpoint_latest.pt` and the final `checkpoint.pt`.

## Citation

```bibtex
@article{zhang2026temer,
  title  = {Joint State-Transition Guidance for Cooperative Multi-Agent Reinforcement Learning from Action-Free Demonstrations},
  author = {Zhang, Baofeng and Fujii, Keisuke},
  note   = {Under review},
  year   = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
