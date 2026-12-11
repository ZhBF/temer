# TEMER

[English](README.md) | **简体中文** | [日本語](README.ja.md)

**Transition-Enhanced Multi-agent reinforcement learning with Entity Representations**

论文 *Joint State-Transition Guidance for Cooperative Multi-Agent Reinforcement Learning from Action-Free Demonstrations* 的官方代码，
作者 Baofeng Zhang、Keisuke Fujii。论文目前正在审稿中。代码正在逐步整理并上传（见[发布进度](#发布进度)）。

[项目主页](https://zhbf.github.io/temer/?lang=zh)

## 概述

当环境奖励提供的反馈不足（例如奖励稀疏或延迟）时，要在有限的交互预算内高效学到协作策略并不容易。
示范数据可以引导探索，但示范中的动作往往无法获得，或与学习者的动作空间不兼容。

TEMER 是一个面向**无动作示范**（action-free demonstrations）的合作式多智能体强化学习框架，采用集中式训练、分散式执行（CTDE）。

- **联合状态转移引导。** 一个集中式判别器比较学习者与示范数据中相邻全局状态的转移 $`(s_t, s_{t+1})`$，
  因此引导信号保留了多智能体的联合结构，而不是对每个智能体的观测分别做匹配。
- **有界、按时域归一化的辅助奖励。** 判别器输出被转换为有界、以零为中心的奖励并加到环境奖励上，
  其在每个回合内的折扣累计贡献按回合时域（horizon）归一化。
- **以实体为中心的 Transformer。** 观测和全局状态被编码为实体集合，得到置换不变的全局表示，
  同时每个 actor 保留其所控制智能体的身份信息。

![TEMER 框架](docs/assets/framework.png)

## 方法

集中式训练时，分散的循环（recurrent）actor 与环境交互，集中式循环 critic 支持 MAPPO 更新，
转移判别器 $`D_\psi`$ 区分示范转移与策略转移。判别器对相邻全局状态 $`s_t`$、$`s_{t+1}`$ 之间的转移 $`\xi_t`$ 输出 logit $`d_\psi(\xi_t)`$，并被映射为有界奖励

$$r_t^{\mathrm{imit}} = 2\,\mathrm{sigmoid}\big(d_\psi(\xi_t)\big) - 1 \in (-1, 1),$$

当判别器完全无法区分时该奖励为零。每个智能体 $`i`$ 得到的综合奖励为

$$r_t^i = \bar r_t^{\mathrm{env}} + \alpha\,\eta_H\, m_t^i\, r_t^{\mathrm{imit}}, \qquad \eta_H = \frac{1-\gamma}{1-\gamma^H},$$

其中 $`\bar r_t^{\mathrm{env}}`$ 为归一化后的环境奖励，$`\alpha`$ 为引导系数，$`m_t^i \in \{0,1\}`$ 表示智能体 $`i`$ 所在回合是否仍在进行，$`\gamma`$ 为折扣因子，$`H`$ 为回合时域。
该归一化使每个回合内引导信号的折扣累计值以 $`\alpha`$ 为界，且与 $`H`$ 无关。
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

*MAPPO、无动作基线 GAIfO、DM²、Swarm-LfO 以及 TEMER 在全部 14 个任务上的训练曲线：每个环境步的平均环境奖励，5 个种子的均值；阴影为一个标准差。Swarm-LfO 的曲线从其随机探索阶段开始。*

## 发布进度

目前发布的代码可在 MPE2 任务上运行 MAPPO 和 TEMER。

| 组件 | 状态 |
|---|---|
| 实体编码器与向量编码器、循环 actor 与 critic、MAPPO 训练器 | 已发布 |
| 转移判别器与有界、按时域归一化的引导奖励 | 已发布 |
| MPE2 环境接口与配置（simple_spread、simple_line、simple_formation、simple_spread-sparse） | 已发布 |
| GFootball、MPE2、SMAC 的[示范数据](https://github.com/ZhBF/temer/releases/tag/demonstrations-v1) | 已发布 |
| SMAC 环境接口与配置（3m、8m、3s_vs_3z、5m_vs_6m、25m、3m-sparse、8m-sparse） | 计划中 |
| GFootball 环境接口与配置（3vs1、passshoot、runpassshoot） | 计划中 |
| 基线方法（GAIfO、DM²、Swarm-LfO） | 计划中 |
| 消融变体 | 计划中 |
| 示范数据收集 | 计划中 |
| 论文中 MAPPO 与 TEMER 运行的 checkpoint | 计划中 |

## 安装

需要 Python 3.10 及以上。固定的依赖版本即产生论文结果时的环境版本。

```bash
git clone https://github.com/ZhBF/temer.git
cd temer
pip install -e .
```

下载示范数据并解压到 `data/`（见 [data/README.md](data/README.md)）：

```bash
gh release download demonstrations-v1 -R ZhBF/temer -D data
cd data && unzip gfootball.zip && unzip mpe2.zip && unzip smac.zip
```

## 使用

在仓库根目录下运行（配置中的路径相对于根目录）。`configs/mpe2/<task>/` 下的每个配置（simple_spread-sparse 对应 `configs/mpe2/simple_spread_sparse/`）都是论文设置、种子为 0；其他种子请修改 `seed` 和 `output_dir`，`device` 可设为 `cuda` 或 `cpu`。

```bash
# 训练 TEMER 或 MAPPO
python -m temer.cli train --config configs/mpe2/simple_spread/temer.yaml
python -m temer.cli train --config configs/mpe2/simple_spread/mappo.yaml

# 从中断处继续训练
python -m temer.cli train --config configs/mpe2/simple_spread/temer.yaml --resume runs/mpe2/simple_spread/temer/seed0/checkpoint_latest.pt

# 与论文相同的贪心评估（1000 回合、8 个环境、环境种子取该运行的训练种子）
python -m temer.cli eval --config configs/mpe2/simple_spread/temer.yaml \
    --checkpoint runs/mpe2/simple_spread/temer/seed0/checkpoint.pt \
    --output-dir runs/mpe2/simple_spread/temer/seed0/eval --num-episodes 1000 --num-envs 8 --seed 0

# 测试
python -m unittest discover tests
```

每次运行会写出 `metrics.jsonl`（每次更新一条记录；`environment_reward` 是每个环境步的平均环境奖励，即论文训练曲线所用的量）、`checkpoint_latest.pt` 和最终的 `checkpoint.pt`。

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
