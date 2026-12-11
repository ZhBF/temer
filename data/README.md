# Demonstration data

TEMER learns from action-free demonstrations: episodes of observations and global states without the demonstrator's
actions. The files are not stored in git. They are published in the release
[demonstrations-v1](https://github.com/ZhBF/temer/releases/tag/demonstrations-v1) as one zip archive per benchmark (`gfootball.zip`, `mpe2.zip`,
`smac.zip`); unzip them in this directory to obtain `data/<benchmark>/<file>.npz` (the configurations refer to these paths).

The file format is described in `src/temer/data/episodes.py`. Every file holds, per episode, the local observations
and global states (vector and entity form), the available actions, the active-agent mask and the episode-end flags
(terminated, truncated). In the SMAC files the previous-action features of the local observations are zero.

## Files

All demonstrations were sampled stochastically from the source policy. "Episodes" gives the accepted of the attempted
episodes; for the subsets it gives their size. Mean return and success rate are those of the episodes in the file.
Sparse-reward tasks (simple_spread-sparse, 3m-sparse, 8m-sparse) use the demonstrations of the corresponding task.

| File | Used for | Source | Filtering | Episodes | Mean return | Success rate | MB |
|---|---|---|---|---|---|---|---|
| `gfootball/3vs1.npz` | main comparison and ablations | MAPPO policy (seed 0), final checkpoint | successful episodes | 500 of 918 | 1.000 | 1.000 | 7.4 |
| `gfootball/passshoot.npz` | main comparison and ablations | MAPPO policy (seed 0), final checkpoint | successful episodes | 500 of 609 | 1.000 | 1.000 | 7.4 |
| `gfootball/runpassshoot.npz` | main comparison and ablations | MAPPO policy (seed 3), final checkpoint | successful episodes | 500 of 673 | 1.000 | 1.000 | 8.7 |
| `mpe2/simple_spread.npz` | main comparison and ablations | MAPPO policy (seed 0), final checkpoint | none | 500 of 500 | -59.598 | – | 6.1 |
| `mpe2/simple_line.npz` | main comparison and ablations | MAPPO policy (seed 0), final checkpoint | none | 500 of 500 | -10.329 | – | 5.6 |
| `mpe2/simple_formation.npz` | main comparison and ablations | MAPPO policy (seed 0), final checkpoint | none | 500 of 500 | -9.927 | – | 4.9 |
| `smac/3m.npz` | main comparison and ablations | MAPPO policy (seed 0), final checkpoint | successful episodes | 500 of 1050 | 20.000 | 1.000 | 3.5 |
| `smac/8m.npz` | main comparison and ablations | MAPPO policy (seed 0), final checkpoint | successful episodes | 500 of 764 | 20.000 | 1.000 | 14.2 |
| `smac/3s_vs_3z.npz` | main comparison and ablations | MAPPO policy (seed 0), final checkpoint | successful episodes | 500 of 533 | 25.731 | 1.000 | 10.5 |
| `smac/5m_vs_6m.npz` | main comparison and ablations | MAPPO policy (seed 0), final checkpoint | successful episodes | 500 of 1575 | 20.000 | 1.000 | 7.2 |
| `smac/25m.npz` | main comparison and ablations | MAPPO policy (seed 0), final checkpoint | successful episodes | 500 of 1214 | 20.000 | 1.000 | 216.6 |
| `gfootball/runpassshoot_q0.npz` | demonstration quality, Q0 (q = 0.00) | MAPPO policy (seed 3), checkpoint after 0 updates | none | 500 of 500 | -0.056 | 0.004 | 31.9 |
| `gfootball/runpassshoot_q1.npz` | demonstration quality, Q1 (q = 0.33) | MAPPO policy (seed 3), checkpoint after 16872 updates | none | 500 of 500 | 0.238 | 0.238 | 13.1 |
| `gfootball/runpassshoot_q2.npz` | demonstration quality, Q2 (q = 0.67) | MAPPO policy (seed 3), checkpoint after 18012 updates | none | 500 of 500 | 0.542 | 0.544 | 12.3 |
| `gfootball/runpassshoot_q3.npz` | demonstration quality, Q3 (q = 1.00) | MAPPO policy (seed 3), checkpoint after 22800 updates | none | 500 of 500 | 0.834 | 0.834 | 9.8 |
| `smac/3s_vs_3z_q0.npz` | demonstration quality, Q0 (q = 0.00) | MAPPO policy (seed 0), checkpoint after 0 updates | none | 500 of 500 | 6.458 | 0.000 | 7.5 |
| `smac/3s_vs_3z_q1.npz` | demonstration quality, Q1 (q = 0.34) | MAPPO policy (seed 0), checkpoint after 130 updates | none | 500 of 500 | 12.757 | 0.002 | 9.0 |
| `smac/3s_vs_3z_q2.npz` | demonstration quality, Q2 (q = 0.67) | MAPPO policy (seed 0), checkpoint after 230 updates | none | 500 of 500 | 19.037 | 0.330 | 10.3 |
| `smac/3s_vs_3z_q3.npz` | demonstration quality, Q3 (q = 1.00) | MAPPO policy (seed 0), final checkpoint | none | 500 of 500 | 25.177 | 0.940 | 10.5 |
| `smac/3s_vs_3z_q1_step.npz` | demonstration quality, Q1 (step-based) (q = 0.89) | MAPPO policy (seed 0), checkpoint after 854 updates | none | 500 of 500 | 23.117 | 0.720 | 10.6 |
| `smac/3s_vs_3z_q2_step.npz` | demonstration quality, Q2 (step-based) (q = 0.95) | MAPPO policy (seed 0), checkpoint after 2136 updates | none | 500 of 500 | 24.275 | 0.862 | 11.1 |
| `gfootball/3vs1_builtin_ai.npz` | built-in AI demonstrations | GFootball built-in AI controlling every player | none | 500 of 500 | 0.264 | 0.264 | 25.7 |
| `gfootball/runpassshoot_builtin_ai.npz` | built-in AI demonstrations | GFootball built-in AI controlling every player | none | 500 of 500 | 0.004 | 0.004 | 46.3 |
| `gfootball/3vs1_n25.npz` | number of demonstrations, N25 | subset of `3vs1.npz` (seed 0) | successful episodes | 25 | 1.000 | 1.000 | 0.4 |
| `gfootball/3vs1_n100.npz` | number of demonstrations, N100 | subset of `3vs1.npz` (seed 0) | successful episodes | 100 | 1.000 | 1.000 | 1.5 |
| `gfootball/runpassshoot_n25.npz` | number of demonstrations, N25 | subset of `runpassshoot.npz` (seed 0) | successful episodes | 25 | 1.000 | 1.000 | 0.4 |
| `gfootball/runpassshoot_n100.npz` | number of demonstrations, N100 | subset of `runpassshoot.npz` (seed 0) | successful episodes | 100 | 1.000 | 1.000 | 1.8 |
| `smac/3s_vs_3z_n25.npz` | number of demonstrations, N25 | subset of `3s_vs_3z.npz` (seed 0) | successful episodes | 25 | 25.713 | 1.000 | 0.5 |
| `smac/3s_vs_3z_n100.npz` | number of demonstrations, N100 | subset of `3s_vs_3z.npz` (seed 0) | successful episodes | 100 | 25.722 | 1.000 | 2.1 |
| `smac/25m_n25.npz` | number of demonstrations, N25 | subset of `25m.npz` (seed 0) | successful episodes | 25 | 20.000 | 1.000 | 10.8 |
| `smac/25m_n100.npz` | number of demonstrations, N100 | subset of `25m.npz` (seed 0) | successful episodes | 100 | 20.000 | 1.000 | 43.4 |

Demonstration quality: q = (R - R_Q0) / (R_Q3 - R_Q0), with R the mean return of the file. The subsets for the
number of demonstrations list their episode indices in the file metadata (`subset_indices`); their other collection
metadata (accepted and attempted episodes) is that of the full file.

## sha256

```
239404531de76ba134e36e8324921c0b84fc18d519ea90d9c133ea11d99e11ee  gfootball/3vs1.npz
87dd9f9df78eef46876f9ed07df5727c2937113e58fbf808ab5b66b81f87b85e  gfootball/passshoot.npz
52cc1b641dd372246656bb8a0cd190278430fc7e2792e956aef4fac208ffc4d2  gfootball/runpassshoot.npz
ad589fb6b4d91f242c953d24c3e5e1a7bc79742f51e2acba1fe3ec37235181c6  mpe2/simple_spread.npz
67d54b0fb2bd1caeb05dba661af1055d4290cab402b5829778a446cc7c5ffc5a  mpe2/simple_line.npz
14b2ce3e4971d9ae6ecfe22ee6c7ee2abf10f285dfdf91caecd10f184eb1110a  mpe2/simple_formation.npz
c0baf761170d1518c4a24911e32100dcf1bceaa365d034b4cd9431de5deb201f  smac/3m.npz
7bc9bc33cd89a387a8ed42c86a09230a9abb76bccd9f82a85138aba7191d7356  smac/8m.npz
784494f60de6e6759e0ac7de6c6c8d745a85da512c29b05ea27e32f893fd2dce  smac/3s_vs_3z.npz
90c468b703e0fde9fdc7ca11daecc19ebbc6116be8c459458025b85066561090  smac/5m_vs_6m.npz
b687018dcc1a81a59f21ae75394e78fc93a588b158a9375402aecedb7fdcf59d  smac/25m.npz
8c365a8455fb28c77dc89d54b25ac51467e8089b7320db965287d4630644dfca  gfootball/runpassshoot_q0.npz
7bd66068094f25666da296562f67a63cb18dee127953a003617572e67d67da39  gfootball/runpassshoot_q1.npz
6918a8751c39f502a549ac71c5c8cd7f910e606f6770d13d6e0772e21aa5e17b  gfootball/runpassshoot_q2.npz
edb8dcfe55cddecab47ffd6e28ccdb168fd2172d8d0d021a493b21b8674e91ae  gfootball/runpassshoot_q3.npz
b4f36ed506e7202786f41fc3ea5f7ccba4c8cbec37bde37f797fff6114a39f18  smac/3s_vs_3z_q0.npz
e5210a820bcd4918fcb9d1f252d3dc1c77ac84fd19c4e358e3a273244a708405  smac/3s_vs_3z_q1.npz
deadb625b1e893e5de9b2e4bab66d2433f71fb6ebb03f09dd9c5aa453ba11cd3  smac/3s_vs_3z_q2.npz
be97b970c72fcd1bc3219b204593f3ffa0388639f4bd94e2d35ce5f2deaa8969  smac/3s_vs_3z_q3.npz
b267737c12ada94d6c6d2219c96d8a87937a898159b73da72d6cdb1598d4f85d  smac/3s_vs_3z_q1_step.npz
ede34258975052269bb85b77ca52b95d918ee41289c0710287a6e72f5fdb13f0  smac/3s_vs_3z_q2_step.npz
565ceb31b55cedb07bef05c22b7b47b4b05efc30e97a07dc0064ad038ce96e10  gfootball/3vs1_builtin_ai.npz
7ba3cb818b02258990d6fd4ce4e54bbb6f921a8db6360c93d8452f6ed8444c8a  gfootball/runpassshoot_builtin_ai.npz
fc67221815ca994499f4edf7bd28147c2cc608e976a858508371bac91f35fc92  gfootball/3vs1_n25.npz
f633812d69fd0bb65432a85d2c78c1abf7a68c0f2fdf0b9d4b201a7c5418591f  gfootball/3vs1_n100.npz
47cd9bd2ce466f2f20affa63cf77192ff78b5dbc3488bca214c748afd5ae785d  gfootball/runpassshoot_n25.npz
d3dd6f49048128ecee0796e5d75a627dae63981bf45062cbd4f5e0c64f2315e6  gfootball/runpassshoot_n100.npz
fd4639d3de6fdd483427476df5cd0c78c12e0dc934aeedb38082b9ff0c99f3eb  smac/3s_vs_3z_n25.npz
634d3c93c9d506382c6456b40623f2c6aa265725e995e28ca2a0f2db6201cb58  smac/3s_vs_3z_n100.npz
338ff1f91d94b57d4f8574350e11648710a2aa045b330e52c9e173aa43b59ed4  smac/25m_n25.npz
426a7f1882e6fd5be21fb8512032d3a474d10a23e81e28b445d26102e2a395ac  smac/25m_n100.npz
```
