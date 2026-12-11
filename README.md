# TEMER

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

**Transition-Enhanced Multi-agent reinforcement learning with Entity Representations**

Official code for the paper *Joint State-Transition Guidance for Cooperative Multi-Agent Reinforcement Learning from Action-Free Demonstrations*
by Baofeng Zhang and Keisuke Fujii (Nagoya University; RIKEN AIP). The paper is currently under review.

[Project page](https://zhbf.github.io/temer/)

## Overview

Learning coordinated policies efficiently within a limited interaction budget is challenging when environment rewards provide insufficient feedback,
as with sparse or delayed rewards. Demonstrations can guide exploration, but their actions are often unavailable or incompatible with the learner's action space.

TEMER is a centralized training with decentralized execution (CTDE) framework for cooperative multi-agent reinforcement learning from **action-free demonstrations**.

- **Joint state-transition guidance.** A single centralized discriminator compares consecutive global-state transitions $(s_t, s_{t+1})$ of the learner with those of the demonstrations,
  so the guidance retains the joint multi-agent structure rather than matching each agent's observations separately.
- **Bounded, horizon-normalized auxiliary reward.** The discriminator output is turned into a bounded, zero-centered reward that is added to the environment reward,
  with its discounted contribution per episode normalized by the episode horizon.
- **Entity-centric Transformer.** Observations and global states are encoded as sets of entities, giving permutation-invariant global representations
  while each actor keeps the identity of the agent it controls.

![TEMER framework](docs/assets/framework.png)

## Method

During centralized training, decentralized recurrent actors interact with the environment, a centralized recurrent critic supports MAPPO updates,
and a transition discriminator $D_\psi$ distinguishes demonstration transitions from policy transitions. Its output is mapped to a bounded reward

$$r_t^{\mathrm{imit}} = 2\,\mathrm{sigmoid}\big(d_\psi(\xi_t)\big) - 1 \in (-1, 1),$$

which is zero when the discriminator is maximally uncertain. Each agent $i$ receives the integrated reward

$$r_t^i = \bar r_t^{\mathrm{env}} + \alpha\,\eta_H\, m_t^i\, r_t^{\mathrm{imit}}, \qquad \eta_H = \frac{1-\gamma}{1-\gamma^H},$$

where $\bar r_t^{\mathrm{env}}$ is the normalized environment reward, $\alpha$ the guidance coefficient, $m_t^i \in \{0,1\}$ indicates whether the episode of agent $i$ is still running, and $H$ the episode horizon.
The normalization keeps the discounted guidance per episode bounded by $\alpha$ independently of $H$.
During decentralized execution, each agent keeps only its recurrent actor and local entity encoder.

The actor, critic and discriminator share the same entity-encoder design with separate parameters.
Type-specific projections map heterogeneous entity features to a common width, and a Transformer without positional encodings models interactions among valid entities.
The actor reads out the contextualized self token; the critic and discriminator use masked mean pooling.

![Entity-centric Transformer](docs/assets/networks.png)

## Results

We evaluate fixed-budget learning efficiency (normalized area under the learning curve, five seeds) on 14 cooperative tasks,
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

*Training curves on all 14 tasks: mean environment reward per environment step over five seeds; shaded regions show one standard deviation.*

## Release status

The code is released progressively: components are added once they have been cleaned up, documented and verified
to reproduce the paper's runs exactly. The released code runs only MAPPO and TEMER.

| Component | Status |
|---|---|
| Entity and vector encoders, recurrent actor and critic, MAPPO trainer | released |
| Transition discriminator and bounded, horizon-normalized guidance reward | released |
| MPE2 adapter and configurations (simple_spread, simple_line, simple_formation, simple_spread-sparse) | released |
| MPE2 demonstration datasets (action-free) | prepared; published together with the SMAC and GFootball datasets |
| SMAC and GFootball adapters, configurations and demonstration datasets | planned |

Equivalence with the code that produced the paper's results is documented in [docs/equivalence.md](docs/equivalence.md).

## Installation

Python 3.10. The pinned versions are those of the environment that produced the paper's results.

```bash
git clone https://github.com/ZhBF/temer.git
cd temer
pip install -e .
```

TEMER needs the MPE2 demonstration files in `data/mpe2/` (see [data/README.md](data/README.md)). They will be published on the
[release page](https://github.com/ZhBF/temer/releases) together with the demonstrations of the other benchmarks; MAPPO runs without them.

## Usage

Run from the repository root (paths in configurations are relative to it). Each configuration in `configs/mpe2/<task>/`
is the paper's setting with seed 0; change `seed` and `output_dir` for other seeds and `device` (`cuda` or `cpu`) as needed.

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

# Tests (test_reference_values compares the first training updates with the paper code and takes a few minutes)
python -m unittest discover tests
```

A run writes `metrics.jsonl` (one record per update; `environment_reward` is the mean environment reward per agent
and environment step, the quantity of the paper's training curves), `checkpoint_latest.pt`, snapshots at every 10% of
the budget and `checkpoint.pt`.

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
