# Demonstration data

TEMER learns from action-free demonstrations: episodes of observations and global states without the demonstrator's
actions. The files are not stored in git. They will be published on the release page together with the
demonstrations of the other benchmarks; place them here:

```
data/mpe2/simple_spread.npz      # used by simple_spread and simple_spread-sparse
data/mpe2/simple_line.npz
data/mpe2/simple_formation.npz
```

The file format is described in `src/temer/data/episodes.py`. TEMER's discriminator reads only the global states and
the episode-end flags.

## Provenance

| File | Source policy | Sampling | Success filtering | Episodes | Attempts | Collection seed | sha256 |
|---|---|---|---|---|---|---|---|
| simple_spread.npz | final checkpoint of the paper's MAPPO run (seed 0) on simple_spread | stochastic | none | 500 | 500 | 0 | `516997e22e1b6ec975ab147cad8d9b747bbffa53992d8526903d528bb7c2ca37` |
| simple_line.npz | final checkpoint of the paper's MAPPO run (seed 0) on simple_line | stochastic | none | 500 | 500 | 0 | `5e86d245da859490f94aa28b13482f736c9d423dbfd0f9ace60ca89ad2ff5994` |
| simple_formation.npz | final checkpoint of the paper's MAPPO run (seed 0) on simple_formation | stochastic | none | 500 | 500 | 0 | `954e68b6e69a76896902b0484fbc916cb000348d1272ab96da87f11689d19b68` |

- The demonstrations were collected once with the reference policy (stochastic action sampling, 8 parallel
  environments) and are the files used for the paper's runs.
- The released files differ from the files used for training only in two respects: the demonstrator's actions
  (`episode_*_actions`) are removed, and the metadata entry giving the checkpoint's path on the authors' machine is
  replaced by `source_policy`. All other arrays are identical. Training with the released files reproduces the
  training with the original files exactly (`docs/equivalence.md`).
- simple_spread-sparse uses the simple_spread demonstrations: the two tasks have the same dynamics and observations
  and differ only in when the reward is given.
- The code that collected the demonstrations is not part of this release.
