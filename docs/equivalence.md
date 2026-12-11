# Equivalence with the code of the paper's runs

This repository is a reduced copy of the research code that produced the paper's results (internal repository,
commit `ed85fd6`). Code paths that the paper's MAPPO and TEMER configurations never execute were removed, options
with a single value in all paper configurations were replaced by that value, and names were clarified. Numerical
computations, their order and the use of random numbers were not changed. The checks below verify this on all
released configurations.

## What was compared

For each of the 8 released configurations (simple_spread, simple_line, simple_formation, simple_spread-sparse ×
MAPPO, TEMER), the paper's run configuration (seed 0) was run with the research code and the released configuration
with this repository, both seeded as their command lines do:

1. **CPU, bitwise.** 10 training updates. Compared for bitwise equality: the initial parameters of the actor, critic
   and discriminator, the logged metrics of every update, the final parameters, the Adam states of all optimizers and
   the value-normalizer statistics.
2. **GPU.** The same on one GPU (NVIDIA Tesla T4), both sides on the same device.
3. **Paper checkpoints.** All 40 final MPE2 checkpoints of the paper (4 tasks × 2 methods × 5 seeds) were loaded into
   this repository and evaluated greedily as in the paper (1000 episodes, 8 environments, environment seed = the run's training seed) on CPU,
   together with the research code on the same checkpoints; and compared with the paper's recorded evaluation (CUDA).
4. **Released demonstrations.** TEMER runs of check 1 used the released demonstration files (actions removed) on the
   public side and the original files on the research side.

Allowed differences, all mechanical:
- actor parameter names: `actors.shared.<name>` (research code, grouped actor with one shared group) = `<name>` here;
  `temer.checkpoint.paper_actor_state_dict` performs this renaming when a paper checkpoint is loaded;
- the research code registers the critic as a submodule of the discriminator, without training it there (its
  gradients are cleared at every discriminator step); these entries are not part of the discriminator here;
- metric names: `dac_loss`, `dac_accuracy`, `dac_grad_norm`, `raw_dac_reward`, `raw_dac_reward_abs_mean`,
  `raw_dac_reward_std`, `dac_horizon_scale` are `discriminator_loss`, `discriminator_accuracy`,
  `discriminator_grad_norm`, `guidance_reward`, `guidance_reward_abs_mean`, `guidance_reward_std`,
  `horizon_normalization` here; diagnostic metrics that only the research code logs are not compared.

## Results

| Check | Result |
|---|---|
| 1. CPU, 10 updates, 8 configurations | all bitwise equal: 413 tensors and 160 metric values per TEMER configuration, 183 tensors and 90 metric values per MAPPO configuration |
| 2. GPU (Tesla T4), 10 updates, 8 configurations | all bitwise equal (same counts) |
| 3a. Paper checkpoints, research code vs this repository (CPU) | all 40 evaluations identical, episode by episode |
| 3b. Paper checkpoints, this repository (CPU) vs the paper's recorded evaluation (CUDA) | 28 of 40 identical episode by episode; in the other 12, 104 of 12,000 episodes differ; largest difference of the mean episode reward 0.018 (simple_spread, TEMER, seed 3: -25.716 vs -25.734) |
| 4. Released demonstrations | covered by check 1: training with them equals training with the original files bitwise |

The differences in 3b come from the device, not from the code (3a): CPU and GPU arithmetic differ in the last bits,
which occasionally changes a greedy action where two actions are almost equally probable, and the episode then
continues differently.

Machine of the checks: Linux, Python 3.10, torch 2.12.1, CPU runs with 4 (checks 1, 2) or 2 (check 3) threads per process.

## Reproducing the check

`tests/test_reference_values.py` runs the first two updates of every configuration on CPU and compares the logged
metrics with reference values from the research code (`tests/reference/mpe2_first_updates.json`). On other CPUs and
library builds floating-point results may differ in the last bits, and these differences grow during the 15 PPO
epochs of an update (on a second CPU: largest relative deviation 5e-6 at update 1, 1.3e-4 at update 2), so the test
uses a relative tolerance of 1e-3.
