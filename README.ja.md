# TEMER

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語**

**Transition-Enhanced Multi-agent reinforcement learning with Entity Representations**

論文 *Joint State-Transition Guidance for Cooperative Multi-Agent Reinforcement Learning from Action-Free Demonstrations* の公式コードです。
著者は Baofeng Zhang、Keisuke Fujii。論文は現在査読中です。コードは順次整理して公開しています（[公開状況](#公開状況)参照）。

[プロジェクトページ](https://zhbf.github.io/temer/?lang=ja)

## 概要

環境報酬から得られるフィードバックが不十分な場合（報酬が疎である、または遅延する場合など）、限られた相互作用予算の中で協調方策を効率よく学習することは困難です。
デモンストレーションは探索の手がかりになりますが、その行動は入手できないことや、学習者の行動空間と対応しないことが少なくありません。

TEMER は、**行動ラベルのないデモンストレーション**（action-free demonstrations）から学習する協調型マルチエージェント強化学習のための、
集中学習・分散実行（CTDE）フレームワークです。

- **結合状態遷移ガイダンス。** 単一の集中型識別器が、学習者とデモンストレーションの連続する大域状態の遷移 $`(s_t, s_{t+1})`$ を比較します。
  各エージェントの観測を個別に照合するのではなく、マルチエージェントの結合構造を保ったままガイダンスを与えます。
- **有界でホライズン正規化された補助報酬。** 識別器の出力を、有界でゼロを中心とする報酬に変換して環境報酬に加えます。
  エピソードあたりの割引累積寄与はエピソードのホライズンで正規化されます。
- **エンティティ中心の Transformer。** 観測と大域状態をエンティティの集合として符号化し、順列不変な大域表現を得ます。
  各アクターは自身が制御するエージェントの識別情報を保持します。

![TEMER のフレームワーク](docs/assets/framework.png)

## 手法

集中学習では、分散化された再帰型アクターが環境と相互作用し、集中型の再帰型クリティックが MAPPO の更新を支え、
遷移識別器 $`D_\psi`$ がデモンストレーションの遷移と方策の遷移を識別します。連続する大域状態 $`s_t`$、$`s_{t+1}`$ の間の遷移 $`\xi_t`$ に対する識別器の logit $`d_\psi(\xi_t)`$ は有界な報酬

$$r_t^{\mathrm{imit}} = 2\,\mathrm{sigmoid}\big(d_\psi(\xi_t)\big) - 1 \in (-1, 1)$$

に変換され、識別器が最も不確かなときにゼロとなります。各エージェント $`i`$ が受け取る統合報酬は

$$r_t^i = \bar r_t^{\mathrm{env}} + \alpha\,\eta_H\, m_t^i\, r_t^{\mathrm{imit}}, \qquad \eta_H = \frac{1-\gamma}{1-\gamma^H}$$

です。ここで $`\bar r_t^{\mathrm{env}}`$ は正規化された環境報酬、$`\alpha`$ はガイダンス係数、$`m_t^i \in \{0,1\}`$ はエージェント $`i`$ のエピソードが継続中かどうか、$`\gamma`$ は割引率、$`H`$ はエピソードのホライズンを表します。
この正規化により、エピソードあたりのガイダンスの割引累積値は $`H`$ によらず $`\alpha`$ で抑えられます。
分散実行時には、各エージェントは自身の再帰型アクターと局所エンティティエンコーダのみを保持します。

アクター、クリティック、識別器は同じエンティティエンコーダの設計を用い、パラメータはそれぞれ独立です。
エンティティの種類ごとの線形射影で異種の特徴を共通の次元に写し、位置エンコーディングを持たない Transformer で有効なエンティティ間の相互作用をモデル化します。
アクターは文脈化された自己トークンを読み出し、クリティックと識別器はマスク付き平均プーリングを用います。

![エンティティ中心の Transformer](docs/assets/networks.png)

## 実験結果

参照方策から得たデモンストレーションを用い、14 の協調タスクで固定予算下の学習効率（学習曲線の正規化面積 AUC、5 シード）を評価しました。

| ベンチマーク | タスク |
|---|---|
| GFootball | 3vs1, passshoot, runpassshoot |
| MPE2 | simple_spread, simple_line, simple_formation, simple_spread-sparse |
| SMAC | 3m, 8m, 3s_vs_3z, 5m_vs_6m, 25m, 3m-sparse, 8m-sparse |

- TEMER は 10 タスクで MAPPO より有意に速く学習し、行動ラベルを用いないベースライン GAIfO、DM²、Swarm-LfO に対しては 11〜12 タスクで有意に速く学習しました。
- 同じエンティティモデルに遷移ガイダンスを加えると 5 タスクで学習が有意に加速し、主に報酬が疎なタスクや協調的な探索が難しいタスクで効果が見られました。その他のタスクでは、改善はエンティティ表現によるものでした。
- 制御された合成実験では、TEMER の単一の識別器が、単一エージェントの観測に基づく識別器では区別できない結合遷移構造を区別できることを示しました。

![主な比較](docs/assets/main_curves.png)

*全 14 タスクにおける MAPPO、行動ラベルを用いないベースライン GAIfO、DM²、Swarm-LfO、および TEMER の学習曲線：環境ステップあたりの平均環境報酬（5 シードの平均）。陰影は標準偏差 1 つ分を表します。Swarm-LfO の曲線はランダム探索フェーズから始まります。*

## 公開状況

現在公開しているコードで MPE2 のタスクにおいて MAPPO と TEMER を実行できます。

| コンポーネント | 状況 |
|---|---|
| エンティティ／ベクトルエンコーダ、再帰型アクターとクリティック、MAPPO トレーナー | 公開済み |
| 遷移識別器と、有界でホライズン正規化されたガイダンス報酬 | 公開済み |
| MPE2 アダプタと設定（simple_spread、simple_line、simple_formation、simple_spread-sparse） | 公開済み |
| GFootball、MPE2、SMAC の[デモンストレーションデータ](https://github.com/ZhBF/temer/releases/tag/demonstrations-v1) | 公開済み |
| SMAC アダプタと設定（3m、8m、3s_vs_3z、5m_vs_6m、25m、3m-sparse、8m-sparse） | 予定 |
| GFootball アダプタと設定（3vs1、passshoot、runpassshoot） | 予定 |
| ベースライン（GAIfO、DM²、Swarm-LfO） | 予定 |
| アブレーション変種 | 予定 |
| デモンストレーションの収集 | 予定 |
| 論文の MAPPO と TEMER の実行のチェックポイント | 予定 |

## インストール

Python 3.10 以上が必要です。固定している依存バージョンは、論文の結果を生成した環境のものです。

```bash
git clone https://github.com/ZhBF/temer.git
cd temer
pip install -e .
```

デモンストレーションデータをダウンロードし、`data/` に展開してください（[data/README.md](data/README.md) 参照）。

```bash
gh release download demonstrations-v1 -R ZhBF/temer -D data
cd data && unzip gfootball.zip && unzip mpe2.zip && unzip smac.zip
```

## 使い方

リポジトリのルートで実行します（設定内のパスはルートからの相対パスです）。`configs/mpe2/<task>/` の各設定（simple_spread-sparse は `configs/mpe2/simple_spread_sparse/`）は論文の設定（シード 0）です。他のシードでは `seed` と `output_dir` を、必要に応じて `device`（`cuda` または `cpu`）を変更してください。

```bash
# TEMER または MAPPO の学習
python -m temer.cli train --config configs/mpe2/simple_spread/temer.yaml
python -m temer.cli train --config configs/mpe2/simple_spread/mappo.yaml

# 中断した学習の再開
python -m temer.cli train --config configs/mpe2/simple_spread/temer.yaml --resume runs/mpe2/simple_spread/temer/seed0/checkpoint_latest.pt

# 論文と同じ貪欲評価（1000 エピソード、8 環境、環境シードはその実行の学習シード）
python -m temer.cli eval --config configs/mpe2/simple_spread/temer.yaml \
    --checkpoint runs/mpe2/simple_spread/temer/seed0/checkpoint.pt \
    --output-dir runs/mpe2/simple_spread/temer/seed0/eval --num-episodes 1000 --num-envs 8 --seed 0

# テスト
python -m unittest discover tests
```

各実行は `metrics.jsonl`（更新ごとに 1 レコード。`environment_reward` は環境ステップあたりの平均環境報酬で、論文の学習曲線の量）、`checkpoint_latest.pt` と最終の `checkpoint.pt` を出力します。

## 引用

```bibtex
@article{zhang2026temer,
  title  = {Joint State-Transition Guidance for Cooperative Multi-Agent Reinforcement Learning from Action-Free Demonstrations},
  author = {Zhang, Baofeng and Fujii, Keisuke},
  note   = {Under review},
  year   = {2026}
}
```

## ライセンス

本プロジェクトは [MIT ライセンス](LICENSE) のもとで公開しています。
