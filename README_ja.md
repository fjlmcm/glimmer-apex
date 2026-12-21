# Glimmer-Apex

**Meta Muse Glimmer 1.5 (30B) 向け 100万（1M）コンテキスト・`Q8_32` 50層マルチモーダルViT・96スロット連続バッチング対応 カスタム再構築（リライト）CUDA + Rust 推論エンジン**

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 11.8–13.0](https://img.shields.io/badge/CUDA%2011.8--13.0-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-1M--3.8M%20Paged%20FP8%20KV-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Verified GPUs](https://img.shields.io/badge/6%20GPUs%20Verified-5090%20%7C%20PRO%206000%20%7C%204090%2048G%20%7C%204090%20%7C%203090%20%7C%20L4-10b981.svg)](#6機種マルチ世代gpu実機ベンチマークampere--ada--blackwell)

[English](README.md) | [简体中文](README_zh.md) | **日本語**

**`glimmer-apex`** は、Python / PyTorch 依存を一切排除し、**Meta Muse Glimmer 1.5 (30B)** の単一 GPU 性能をハードウェア限界（Roofline）まで引き出すために設計された **カスタム再構築 CUDA + Rust ハイパフォーマンス推論エンジンおよびベンチマークスイート**です（[`loopy`](https://github.com/itsthecsguy/loopy) をベースに大幅リファクタリング・拡張）。コンシューマ向け **RTX 3090 / 4090 (24GB & 改造 48GB) / 5090** からデータセンター向け **L4 / A100 / H100 / RTX PRO 6000 Blackwell** まで単一バイナリでネイティブ動作します。

![Glimmer-Apex 単一GPUベンチマーク比較](docs/assets/hero_benchmarks.svg)

---

## 主な特徴（ハイライト）

- **コンシューマ機 RTX 5090 で単一ストリーム最大 `512.2 tok/s` を達成（PRO 6000 `456.1 tok/s` · RTX 4090 `355.0 tok/s`）**：厳密な整数 G256 Tensor Core GEMM と **64 ノード DFlash-2 ドラフト木＋Copy-Lookup** を組み合わせ、RTX 5090 上で通常のコード生成 **`298.9 tok/s`（TTFT `16.5 ms`）**、マルチモーダル画像認識デコード **`428.0 tok/s`**、確率的サンプリング（`temp=1.0`）でも無劣化で `138.8 〜 146.2 tok/s` を記録。
- **単一 32 GB RTX 5090 にフル `1M`（`1,048,576`）コンテキスト＋50層 ViT を完全収容（`30.2 GiB`）、48 GB 改造 4090D で `305万 〜 380万` 共有 KV プール、24 GB カードでも `93.6万 〜 96.4万` コンテキストを実現**：従来の連続 FP16 KV キャッシュ（約 `86 GiB`）を `39+5` 層の SWA 循環リングバッファと `13` 層の `256` トークン動的ページド FP8 (`E4M3`) KV プール（`1M` あたり約 `6.5 GiB`）に刷新し、`llama.cpp`（`42.7 GiB`）比で **`11 〜 13 GiB` の VRAM を削減**。
- **`Q8_32` ブロックスケール BF16 Tensor Core 50層 ViT（VRAM `-48%` 削減：`4.23 → 2.06–2.21 GiB`）**：1.95B 個の ViT・プロジェクタ重みを 32 要素対称 INT8 ブロック＋BF16 スケールに量子化し、`mma.sync` 実行直前にレジスタ内で共有メモリへ展開（MMA 内部ループの追加命令ゼロ）。4 ステージ共有アリーナと組み合わせ、RTX 5090 で **`+274,688` KV トークン**を追加確保し、有効 VRAM `22.5 GiB` の **`72W NVIDIA L4` (ECC)** でも 16 スロット＋`211.2K` コンテキストのフルマルチモーダル推論（OCR 精度 100%）を実現。
- **ゼロ再プレフィル・ハンドオフ＆連続バッチング（PRO 6000 `1,815.9` · 5090 `1,785.1` · 4090D-48G `1,343.2 tok/s`）**：`concurrency == 1` では 64 ノードドラフト木を専有実行し、並列到着時に **Slot 0 のコミット済み KV ページを再計算ゼロで引き継いで**最大 `96` スロットの連続バッチングへ移行。**CUDA Graph 内 L2 常駐並列多項分布サンプリング**により 64 並列 `temp=0.7` を **`6.66倍`** に高速化し、48 GB 改造 4090D は 24 GB 版 4090 の **`2.20倍`** の並列スループットに到達。
- **カーネル融合 51層直交制御ベクトル（`--cvec`）**：FFN 残差加算直後・DFlash-2 `tap_out` 出力前に `glm_vec_kernel` 内で単位制御ベクトルを射影除去。
- **ウォーム起動 `7.4 〜 8.7 秒` ＆ CUDA `11.8 – 13.0` ユニバーサルビルド対応**：`sm_80 / 86 / 89 / 90 / 120a` の 5 世代ネイティブ SASS を単一 Linux バイナリに内蔵。

---

## 6機種マルチ世代GPU実機ベンチマーク（Ampere · Ada · Blackwell）

以下の **`✅ 実機計測済`** の **6 機種**はすべて実ハードウェア上で [`benchmarks/verify_e2e.py`](benchmarks/verify_e2e.py) および [`benchmarks/stress_concurrency.py`](benchmarks/stress_concurrency.py) によりエンドツーエンド HTTP 計測された実測値です（**全テストで HTTP エラー `0` 件、50層 ViT `'BLACKWELL NVFP4 7788'` OCR ＆ `44K` 長文 Needle 検索 100% 完全一致**）。詳細なアブレーション実験と Roofline 解析は [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) を参照してください。

![Glimmer-Apex 6機種マルチ世代GPU実機ベンチマーク](docs/assets/multi_gpu_matrix.svg)

| GPU モデル | アーキテクチャ | VRAM / TDP | 検証状態 | 単一ストリーム (`C=1` `tok/s`)<br>*Copy-Lookup \| コード生成 `t=0` \| ViT-50* | 並列ピーク (`tok/s`)<br>*Greedy `t=0.0` / Nucleus `t=0.7`* | 物理 KV プール容量<br>*マルチモーダル ViT 有効* | 物理 KV プール容量<br>*テキスト専用 (`ENABLE_VISION=0`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeForce RTX 5090** | `sm_120a` | `32 GB` / `575W` | **✅ 実機計測済** | **`512.2`** \| **`298.9`** (`16.5ms`) \| **`428.0`** | **`1,785.1`** / **`1,677.0`** (`C=64`) | **`1,048,576` (`1M`, 48s)**<br>`979,456` (64s) | **`1,048,576` (`1M`, 64s)**<br>*(`29.1 GiB`, `7.58秒`起動)* |
| **RTX PRO 6000 Blackwell** | `sm_120a` | `96 GB` / `600W` | **✅ 実機計測済** | **`456.1`** \| **`259.4`** (`17.7ms`) \| **`378.6`** | **`1,815.9`** / **`1,706.2`** (`C=64`) | **`1,048,576` (`1M`, 96s)**<br>*(Mega-Pool `約900万+`)* | **`1,048,576` (`1M`, 96s)**<br>*(Mega-Pool `約1000万+`)* |
| **RTX 4090D 48GB (改造版)** | `sm_89` | `48 GB` / `425W` | **✅ 実機計測済** | **`278.4`** \| **`189.2`** (`24.9ms`) \| **`327.2`** | **`1,343.2`** / **`1,292.4`** (`C=96`)<br>*(`1,261.7` / `1,212.9` @ `C=64`)* | **`3,051,520` (`305万`, 96s)**<br>`1,048,576` (`1M` は `31.4G`) | **`3,799,808` (`380万`, 64s)**<br>*(`7.75秒`起動)* |
| **GeForce RTX 4090** | `sm_89` | `24 GB` / `450W` | **✅ 実機計測済** | **`355.0`** \| **`168.2`** (`26.4ms`) \| **`225.7`** | **`611.7`** / **`573.4`** (`16s`) | **`418,816`** (`16` slots) | **`788,992`** (16s) · **`936,448`** (4s) |
| **GeForce RTX 3090** | `sm_86` | `24 GB` / `350W` | **✅ 実機計測済** | **`247.6`** \| **`126.9`** (`33.3ms`) \| **`172.5`** | **`397.1`** / **`363.2`** (`16s`) | **`446,208`** (`16` slots) | **`816,384`** (16s) · **`963,840`** (4s) |
| **NVIDIA L4 (ECC)** | `sm_89` | `22.5 GiB` / `72W` | **✅ 実機計測済** | **`105.0`** \| **`49.8`** (`75.2ms`) \| **`65.8`** | **`180.8`** / **`169.9`** (`16s`) | **`211,200`** (`16` slots) | **`581,376`** (16s) · **`728,832`** (4s) |
| **H100 / H800 SXM** | `sm_90` | `80 GB` / `700W` | 🧪 推計（対応済） | Fatbin にネイティブ SASS 内蔵 | `約 2,000+` (`64–96` slots) | `1M` (`約700万+` Mega-Pool) | `1M` (`約800万+` Mega-Pool) |
| **A100 / L40S** | `sm_80` / `89` | `40–80 GB` | 🧪 推計（対応済） | Fatbin にネイティブ SASS 内蔵 | `約 900 – 1,500` (`32–96` slots) | `1M` (`48G+` で `305万+`) | `1M` (`48G+` で `380万+`) |

---

## 推論エンジン横断比較

![Glimmer-Apex マルチGPU連続バッチング並列スケーリング曲線](docs/assets/concurrency_scaling.svg)

| 評価項目 | **`glimmer-apex` (CUDA + Rust)** | 最適化 `vLLM`<br>*(NVFP4 + Humming + Full Graph)* | `llama.cpp`<br>*(Q4_K + Q8 KV)* | 上流 `loopy`<br>*(未改造ベースライン)* |
| :--- | :---: | :---: | :---: | :---: |
| **ページキャッシュ起動時間** | **`7.4 〜 8.7 秒`**（Python 不要） | `約 75 〜 95 秒` | `11 〜 13 秒` | ローカル CLI のみ |
| **`1M` コンテキスト総 VRAM** | **`29.1 GiB`** (Text) / **`30.2 GiB`** (`Q8_32` ViT)<br>*(32G 5090 に収容；48G 4090D は `380万` KV まで拡張可)* | `約 88.2 GiB`<br>*(959万トークンプール事前確保)* | `42.7 GiB` | `8K` 固定（`1M` は >160G OOM） |
| **単一ストリーム `TTFT`** | **`16.5 ms`** (5090) / **`17.7 ms`** (PRO 6000) | `41.6 ms` | — | CLI |
| **単一ストリーム生成 (`C=1`)** | **`298.9 tok/s`** (5090) / **`259.4 tok/s`** (PRO 6000) | `154.0 tok/s` (`t=0`) / `129.1 tok/s` (`t=1.0`) | — | `約 240 tok/s` (Greedy限定) |
| **コード改修 (`Copy-Lookup`)** | **`512.2 tok/s`** (5090) / **`456.1 tok/s`** (PRO 6000) | `約 210 〜 286 tok/s` | — | `8K` CLI 限定 |
| **50層 ViT 画像認識 (OCR)** | **`428.0`** (5090) / **`378.6`** (PRO) / **`327.2 tok/s`** (4090D-48G)<br>*(`TTFT 127–166 ms`, `2.06–2.21 GiB` `Q8_32` ViT)* | 生成 `約 140 tok/s` | 対応 (`mmproj`) | 非対応 |
| **高並列ピーク総スループット** | **`1,815.9`** (PRO 6000) · **`1,785.1`** (5090) · **`1,343.2`** (4090D-48G)<br>**64並列 `1,706.2 tok/s`** (`temp=0.7` Nucleus)<br>*(128並列過負荷テスト: `128/128` エラー0)* | **96並列 `2,434.7 tok/s`** | 256並列 `1,802.5 tok/s` | 並列非対応 (`1` ストリーム) |

---

## クイックスタート

```bash
git clone https://github.com/fjlmcm/glimmer-apex.git
cd glimmer-apex

# GPU と VRAM を自動検出し、ビルド済み Release バイナリ取得・GGUF 並列ダウンロード・OpenAI API & Web UI (:8000) を起動
./scripts/deploy_local_gpu.sh

# 48 GB+ GPU 大容量 KV プールモード (改造 4090 48G / L40S / A100-80G / PRO 6000)：
# 共有 Paged FP8 KV プールを 305万〜380万+ トークンまで自動拡張
MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh

# 24 GB GPU 超長文モード (RTX 3090 / 4090 / L4)：ViT 無効化で最大 93.6万〜96.4万トークン
ENABLE_VISION=0 ./scripts/deploy_local_gpu.sh

# オプション：51層カーネル融合直交制御ベクトルを有効化
CVEC_SCALE=1.0 ./scripts/deploy_local_gpu.sh
```

---

## 謝辞・ライセンス（Acknowledgments & License）

- **ライセンス**：**[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** のデュアルライセンスで提供されます（詳細は [`NOTICE`](NOTICE) を参照）。
- **クレジット**：
  - 推論エンジンの基盤は [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)（MIT / Apache-2.0）に基づいています。
  - モデルアーキテクチャおよび公式量子化重みは Meta [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)（Apache-2.0）によるものです。
  - 直交制御ベクトルの手法は [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)（Apache-2.0）を参考にしています。
- **注記**：本リポジトリは推論エンジンのソースコードとベンチマークツールのみを配布しており、モデルの重みファイルは同梱していません。モデルの重みをダウンロード・利用する際は、上流のライセンスおよび公式 Usage Policy を遵守してください。
