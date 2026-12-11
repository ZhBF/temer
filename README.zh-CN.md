# TEMER

[English](README.md) | **简体中文** | [日本語](README.ja.md)

**Transition-Enhanced Multi-agent reinforcement learning with Entity Representations**

论文 *Joint State-Transition Guidance for Cooperative Multi-Agent Reinforcement Learning from Action-Free Demonstrations* 的官方代码，
作者 Baofeng Zhang、Keisuke Fujii（名古屋大学；理化学研究所 AIP）。论文目前正在审稿中。

[项目主页](https://zhbf.github.io/temer/?lang=zh)

## 概述

当环境奖励提供的反馈不足（例如奖励稀疏或延迟）时，要在有限的交互预算内高效学到协作策略并不容易。
示范数据可以引导探索，但示范中的动作往往无法获得，或与学习者的动作空间不兼容。

TEMER 是一个面向**无动作示范**（action-free demonstrations）的合作式多智能体强化学习框架，采用集中式训练、分散式执行（CTDE）。

- **联合状态转移引导。** 一个集中式判别器比较学习者与示范数据中相邻全局状态的转移 $(s_t, s_{t+1})$，
  因此引导信号保留了多智能体的联合结构，而不是对每个智能体的观测分别做匹配。
- **有界、按时域归一化的辅助奖励。** 判别器输出被转换为有界、以零为中心的奖励并加到环境奖励上，
  其在每个回合内的折扣累计贡献按回合时域（horizon）归一化。
- **以实体为中心的 Transformer。** 观测和全局状态被编码为实体集合，得到置换不变的全局表示，
  同时每个 actor 保留其所控制智能体的身份信息。

![TEMER 框架](docs/assets/framework.png)

## 方法

集中式训练时，分散的循环（recurrent）actor 与环境交互，集中式循环 critic 支持 MAPPO 更新，
转移判别器 $D_\psi$ 区分示范转移与策略转移。判别器输出被映射为有界奖励

$$r_t^{\mathrm{imit}} = 2\,\mathrm{sigmoid}\big(d_\psi(\xi_t)\big) - 1 \in (-1, 1),$$

当判别器完全无法区分时该奖励为零。每个智能体 $i$ 得到的综合奖励为

$$r_t^i = \bar r_t^{\mathrm{env}} + \alpha\,\eta_H\, m_t^i\, r_t^{\mathrm{imit}}, \qquad \eta_H = \frac{1-\gamma}{1-\gamma^H},$$

其中 $\bar r_t^{\mathrm{env}}$ 为归一化后的环境奖励，$\alpha$ 为引导系数，$m_t^i \in \{0,1\}$ 表示智能体 $i$ 所在回合是否仍在进行，$H$ 为回合时域。
该归一化使每个回合内引导信号的折扣累计值以 $\alpha$ 为界，且与 $H$ 无关。
分散式执行时，每个智能体只保留自己的循环 actor 和局部实体编码器。

actor、critic 和判别器采用相同的实体编码器结构，但参数各自独立。
按实体类型的线性投影把异构的实体特征映射到统一维度，再由不带位置编码的 Transformer 建模有效实体之间的交互。
actor 读取经过上下文编码的自身 token；critic 和判别器使用带掩码的平均池化。

![以实体为中心的 Transformer](docs/assets/networks.png)

## 实验结果

我们在 14 个合作任务上评估固定预算下的学习效率（学习曲线的归一化面积 AUC，5 个随机种子），示范数据来自一个参考策略：

| 基准 | 任务 |
|---|---|
| GFootball | 3vs1, passshoot, runpassshoot |
| MPE2 | simple_spread, simple_line, simple_formation, simple_spread-sparse |
| SMAC | 3m, 8m, 3s_vs_3z, 5m_vs_6m, 25m, 3m-sparse, 8m-sparse |

- TEMER 在 10 个任务上学习速度显著快于 MAPPO，相对无动作基线 GAIfO、DM² 和 Swarm-LfO，在 11 到 12 个任务上显著更快。
- 在同一实体模型上加入转移引导，在 5 个任务上显著加快了学习，主要是奖励稀疏或协同探索困难的任务；在其他任务上，提升来自实体表示。
- 受控的合成实验表明，TEMER 的单一判别器能够区分仅基于单个智能体观测的判别器无法区分的联合转移结构。

![主要对比](docs/assets/main_curves.png)

*全部 14 个任务上的训练曲线：每个环境步的平均环境奖励，5 个种子的均值；阴影为一个标准差。*

## 发布进度

代码分批发布：各组件在完成清理、编写文档并确认可以复现论文结果之后加入。
其余代码、实验配置和示范数据集在清理完成后发布。

| 组件 | 状态 |
|---|---|
| 环境适配器（GFootball、MPE2、SMAC、SMACv2、VMAS） | 计划中 |
| 实体与向量编码器、循环 actor 与 critic | 计划中 |
| MAPPO 训练器 | 计划中 |
| 转移判别器与辅助奖励 | 计划中 |
| 示范数据采集与回合存档 | 计划中 |
| 实验配置 | 计划中 |
| 示范数据集 | 计划中 |

## 安装与使用

安装说明以及训练、评估和示范采集的命令将随相应代码一起提供。

## 引用

```bibtex
@article{zhang2026temer,
  title  = {Joint State-Transition Guidance for Cooperative Multi-Agent Reinforcement Learning from Action-Free Demonstrations},
  author = {Zhang, Baofeng and Fujii, Keisuke},
  note   = {Under review},
  year   = {2026}
}
```

## 许可证

本项目以 [MIT 许可证](LICENSE) 发布。
