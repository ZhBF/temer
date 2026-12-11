# TEMER

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語**

**Transition-Enhanced Multi-agent reinforcement learning with Entity Representations**

論文 *Joint State-Transition Guidance for Cooperative Multi-Agent Reinforcement Learning from Action-Free Demonstrations* の公式コードです。
著者は Baofeng Zhang、Keisuke Fujii（名古屋大学、理化学研究所 AIP）。論文は現在査読中です。

[プロジェクトページ](https://zhbf.github.io/temer/?lang=ja)

## 概要

環境報酬から得られるフィードバックが不十分な場合（報酬が疎である、または遅延する場合など）、限られた相互作用予算の中で協調方策を効率よく学習することは困難です。
デモンストレーションは探索の手がかりになりますが、その行動は入手できないことや、学習者の行動空間と対応しないことが少なくありません。

TEMER は、**行動ラベルのないデモンストレーション**（action-free demonstrations）から学習する協調型マルチエージェント強化学習のための、
集中学習・分散実行（CTDE）フレームワークです。

- **結合状態遷移ガイダンス。** 単一の集中型識別器が、学習者とデモンストレーションの連続する大域状態の遷移 $(s_t, s_{t+1})$ を比較します。
  各エージェントの観測を個別に照合するのではなく、マルチエージェントの結合構造を保ったままガイダンスを与えます。
- **有界でホライズン正規化された補助報酬。** 識別器の出力を、有界でゼロを中心とする報酬に変換して環境報酬に加えます。
  エピソードあたりの割引累積寄与はエピソードのホライズンで正規化されます。
- **エンティティ中心の Transformer。** 観測と大域状態をエンティティの集合として符号化し、順列不変な大域表現を得ます。
  各アクターは自身が制御するエージェントの識別情報を保持します。

![TEMER のフレームワーク](docs/assets/framework.png)

## 手法

集中学習では、分散化された再帰型アクターが環境と相互作用し、集中型の再帰型クリティックが MAPPO の更新を支え、
遷移識別器 $D_\psi$ がデモンストレーションの遷移と方策の遷移を識別します。識別器の出力は有界な報酬

$$r_t^{\mathrm{imit}} = 2\,\mathrm{sigmoid}\big(d_\psi(\xi_t)\big) - 1 \in (-1, 1)$$

に変換され、識別器が最も不確かなときにゼロとなります。各エージェント $i$ が受け取る統合報酬は

$$r_t^i = \bar r_t^{\mathrm{env}} + \alpha\,\eta_H\, m_t^i\, r_t^{\mathrm{imit}}, \qquad \eta_H = \frac{1-\gamma}{1-\gamma^H}$$

です。ここで $\bar r_t^{\mathrm{env}}$ は正規化された環境報酬、$\alpha$ はガイダンス係数、$m_t^i \in \{0,1\}$ はエージェント $i$ のエピソードが継続中かどうか、$H$ はエピソードのホライズンを表します。
この正規化により、エピソードあたりのガイダンスの割引累積値は $H$ によらず $\alpha$ で抑えられます。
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

*全 14 タスクの学習曲線：環境ステップあたりの平均環境報酬（5 シードの平均）。陰影は標準偏差 1 つ分を表します。*

## 公開状況

コードは段階的に公開します。各コンポーネントは、整理とドキュメント化を終え、論文の結果を再現できることを確認したものから追加します。
残りのコード、実験設定、デモンストレーションデータセットは、整理が完了し次第公開します。

| コンポーネント | 状況 |
|---|---|
| 環境アダプタ（GFootball、MPE2、SMAC、SMACv2、VMAS） | 予定 |
| エンティティ／ベクトルエンコーダ、再帰型アクターとクリティック | 予定 |
| MAPPO トレーナー | 予定 |
| 遷移識別器と補助報酬 | 予定 |
| デモンストレーション収集とエピソードアーカイブ | 予定 |
| 実験設定 | 予定 |
| デモンストレーションデータセット | 予定 |

## インストールと使い方

インストール手順、および学習・評価・デモンストレーション収集のコマンドは、対応するコードの公開とあわせて追加します。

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
