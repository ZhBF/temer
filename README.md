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
to reproduce the reported results. The remaining code, the experiment configurations and the demonstration datasets
follow once their cleanup is complete.

| Component | Status |
|---|---|
| Environment adapters (GFootball, MPE2, SMAC, SMACv2, VMAS) | planned |
| Entity and vector encoders, recurrent actors and critic | planned |
| MAPPO trainer | planned |
| Transition discriminator and auxiliary reward | planned |
| Demonstration collection and episode archive | planned |
| Experiment configurations | planned |
| Demonstration datasets | planned |

## Installation and usage

Installation instructions and commands for training, evaluation and demonstration collection will be added together with the corresponding code.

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
