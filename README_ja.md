# Glimmer-Apex (`v0.2.0`)

**Meta Muse Glimmer 1.5 (30B) 向け 単一24GB/32GB GPUでフル100万（1M）コンテキスト・Blackwell `NVFP4` `6,395 tok/s`・並列 `2,073 tok/s`・マルチスロット投機＆ゼロNCCL `TP=2` 対応 カスタム再構築 CUDA + Rust 推論エンジン**

[![Release](https://img.shields.io/badge/Release-v0.2.0-f59e0b.svg)](CHANGELOG.md)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 11.8–13.0](https://img.shields.io/badge/CUDA%2011.8--13.0-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-24G%2F32G%201M%20%C2%B7%2048G%203.8M-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Verified Hardware](https://img.shields.io/badge/7%20Configs%20Verified-5090%20%7C%20PRO%206000%20%7C%204090%2048G%20%7C%202x4090%20TP2%20%7C%204090%2024G%20%7C%203090%20%7C%20L4-10b981.svg)](#7構成マルチ世代gpu実機ベンチマークampere--ada--blackwell)

[English](README.md) | [简体中文](README_zh.md) | **日本語**

**`glimmer-apex`** は、Python / PyTorch 依存を一切排除し、**Meta Muse Glimmer 1.5 (30B)** の性能をハードウェア限界（Roofline）まで引き出すために設計された **カスタム再構築（リライト）CUDA + Rust ハイパフォーマンス推論エンジンおよびベンチマークスイート**です（[`loopy`](https://github.com/itsthecsguy/loopy) をベースに大幅リファクタリング・拡張）。単一 **RTX 3090 / 4090 (24GB & 改造 48GB) / 5090**、デュアル **2× RTX 4090 (`--tp 2`)**、データセンター向け **L4 / A100 / H100 / RTX PRO 6000 Blackwell** まで単一バイナリでネイティブ動作します。

![Glimmer-Apex v0.2.0 ベンチマーク比較](docs/assets/hero_benchmarks.svg)

---

## `v0.2.0` の6大低レイヤー CUDA + Rust 革新（全項目実機検証済）

1. **Blackwell `sm_120a` ネイティブハードウェア `NVFP4` (`mxf4nvf4`, `1,676 TFLOPS`) ＆ RTX 5090 単機で並列 `2,073.4 tok/s` 突破**：インライン PTX `mxf4nvf4` Tensor Core 命令により、単一 **32 GB RTX 5090** でプレフィル **`6,394.9 tok/s` (`pp512`)**、64並列連続バッチング **`2,073.4 tok/s` (`t=0.0`) / `1,869.4 tok/s` (`t=0.7`)**（`v0.1.0` 比 `+16.1%`）を達成。さらに **全 64 スロット＋50層 ViT＋16スロット DFlash-2＋フル `1,048,576` (`1M`) FP8 KV を `29.26 GiB`（`nvidia-smi` `30.2 GiB`）** に完全収容。
2. **マルチスロット・バッチ投機的デコーディング（`C = 2 .. 16`、最大 `4.19倍` 高速化）**：`DFlash-2`＋`Copy-Lookup` を最大 16 並列スロットへ拡張。RTX 5090 で通常コード生成が `C=2` で **`2.57倍` (`390.2 tok/s`)**、`C=4` で **`1.89倍` (`555.0 tok/s`)**、`C=8` で **`1.39倍` (`746.9 tok/s`)**、コード改修では `C=2` **`4.19倍` (`516.8 tok/s`)**、`C=4` **`3.62倍` (`926.8 tok/s`)**、`C=8` **`1,041.7 tok/s`** に到達。
3. **単一 `24 GB RTX 4090` でフル `1M` (`1,048,576`) コンテキスト＋50層 ViT＋16スロットを実現（`--kv-bits 4`）**：非2冪コンパクト SWA リング（SWA VRAM `-38%`）＋スクラッチ共有＋**`NF4_64` 4-bit NormalFloat ページド Global KV** により、単一 24 GB カードの **`22.46 GiB` に全 `4,096` ページ (`1M` トークン)＋50層 ViT＋DFlash-2＋16スロットを収容（容量 `2.50倍`）**。
4. **256トークン・ブロックハッシュ Paged Radix Prefix Cache（TTFT 最大 `38.7倍` 高速化）**：Copy-on-Write KV ページ共有＋SWA リング末尾スナップショットにより、`21.5K〜27.1K` 長文プロンプトのウォーム命中 TTFT を `5,606.9 ms → 144.9 ms`（**`38.7倍` 高速**）に短縮。
5. **マルチクエリ因果 FlashAttention-2 プレフィル ＆ 9枚画像 1秒未満バッチ ViT**：`46.9K` 長文プレフィルを `21.06秒 → 12.70秒`（**`1.66倍` / `3,690.9 tok/s`**）に短縮し、並列 RGB デコード＋GPU Lanczos3＋1パス統合 ViT により **9枚の画像＋1.6K トークンを `948.3 ms` TTFT**（追加 VRAM `0`）で処理。
6. **ゼロ NCCL イベント駆動 CUDA `TP = 2` マルチGPUテンソル並列（`--tp 2`）**：GeForce で PCIe P2P BAR が無効な環境やデュアル NUMA (`SYS`) ホストでも **ポータブル UVA ゼロコピーマップドリング＋ハードウェア `cudaEvent` 同期**で動作。`2× RTX 4090 (2×24GB)` で **64スロット＋16スロット投機＋50層 ViT＋フル `1M` FP8 KV** を解放し、`C=1` コード生成 **`206.2 tok/s` (`+22.6%`)**、64並列 **`987.8 tok/s` (`t=0`) / `958.5 tok/s` (`t=0.7`)**（単一 4090 比 `+61.5% / +67.2%`）を達成。

---

## 7構成マルチ世代GPU実機ベンチマーク（Ampere · Ada · Blackwell）

![Glimmer-Apex 7構成マルチ世代GPU実機ベンチマーク](docs/assets/multi_gpu_matrix.svg)

| GPU 構成 | アーキテクチャ | VRAM / TDP | 検証状態 | 低〜中並列 (`tok/s`)<br>*`C=1` Lookup \| `C=1` Code \| `C=4` MultiSpec* | 並列ピーク (`tok/s`)<br>*Greedy `t=0.0` / Nucleus `t=0.7`* | 物理 KV プール容量<br>*マルチモーダル ViT 有効* | 最大物理 KV 容量<br>*`NF4_64` / `MEGA_KV` / Text* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeForce RTX 5090** | `sm_120a` | `32 GB` / `575W` | **✅ 実機計測済** | **`512.2`** \| **`298.9`** (`16.5ms`) \| **`555.0`** (改修 **`926.8`**) | **`2,073.4`** / **`1,869.4`** (`C=64`)<br>*(`NVFP4` pp512: `6,394.9`)* | **`1,048,576` (`1M`, 64s!)**<br>*(`29.26 GiB` / `30.2G`)* | **`1,048,576` (`1M`, 64s)** |
| **RTX PRO 6000 Blackwell** | `sm_120a` | `96 GB` / `600W` | **✅ 実機計測済** | **`456.1`** \| **`259.4`** (`17.7ms`) \| *16s MultiSpec* | **`1,815.9`** / **`1,706.2`** (`v0.1` 計測)<br>*(v0.2 `NVFP4`+FMA 対応)* | **`1,048,576` (`1M`, 96s)** | **`約900万–1000万+`** (`MEGA_KV`) |
| **RTX 4090D 48GB (改造版)** | `sm_89` | `48 GB` / `425W` | **✅ 実機計測済** | **`278.4`** \| **`189.2`** (`24.9ms`) \| *16s MultiSpec* | **`1,343.2`** / **`1,292.4`** (`C=96`) | **`3,051,520` (`305万`, 96s)** | **`3,799,808` (`380万` Text)** |
| **2× RTX 4090 (`--tp 2`)** | `sm_89` ×2 | `2×24 GB` (`SYS`) | **✅ 実機計測済** | **`280.4`** \| **`206.2`** (`+22.6%`) \| **`309.6`** (`C=8` `467.8`) | **`987.8`** / **`958.5`** (`C=64`)<br>*(単機比 `+61.5% / +67.2%`)* | **`1,048,576` (`1M` FP8, 64s)** | **`約250万+`** (`MEGA_KV` FP8) |
| **GeForce RTX 4090 (`1×`)** | `sm_89` | `24 GB` / `450W` | **✅ 実機計測済** | **`379.0`** \| **`168.2`** (`26.4ms`) \| **`329.3`** (`+68.4%`) | **`611.7`** / **`573.4`** (`16s`) | **`1,048,576` (`1M` `NF4`, 16s!)**<br>**`571,136`** (`FP8`, `+36.4%`) | **`1,048,576` (`1M`+ViT `NF4`!)**<br>`936,448` (`FP8` Text) |
| **GeForce RTX 3090** | `sm_86` | `24 GB` / `350W` | **✅ 実機計測済** | **`247.6`** \| **`126.9`** (`33.3ms`) \| *4s MultiSpec* | **`397.1`** / **`363.2`** (`16s`) | **`約60万` (`FP8`)** · **`1M` (`NF4`)** | **`1,048,576` (`1M` `NF4`)** |
| **NVIDIA L4 (ECC)** | `sm_89` | `22.5 GiB` / `72W` | **✅ 実機計測済** | **`105.0`** \| **`49.8`** (`75.2ms`) \| *4s MultiSpec* | **`180.8`** / **`169.9`** (`16s`) | **`21.1万+` (`FP8`)** · **`約70万+` (`NF4`)** | **`728,832+` (`FP8` Text)** |

![Glimmer-Apex マルチGPU並列スケーリング曲線](docs/assets/concurrency_scaling.svg)

---

## どのGPUを選べばいい？（専門知識不要・用途別かんたんガイド）

難しいベンチマーク数値を見なくても、**「普段どう使うか・何人で使うか」** に合わせて選ぶだけで大丈夫です：

| あなたの利用シーン | おすすめのGPU | わかりやすい理由 | 起動コマンド |
| :--- | :--- | :--- | :--- |
| **個人メイン機 ／ 1〜15人の小規模チーム**<br>*コーディング、複数画像の質問応答、本1冊分やコードベース全体の読解を「待ち時間なし」で快適に使いたい* | **`RTX 5090 (32 GB)`** | **総合体験ナンバーワンの万能モデル。** 質問するとほぼ一瞬で回答が始まり、十数人が同時に画像付きで質問してもサクサク動作。最初からフル100万トークンの超長文メモリが使えます。 | `./scripts/deploy_local_gpu.sh` |
| **自動化パイプライン ／ 20〜80並列の大量処理**<br>*長文プロンプトの一括リライト、契約書レビュー、毎回3〜9枚の画像を添付する同時審査タスクなど* | **`48 GB 大容量GPU`**<br>*(`48GB版 RTX 4090 / 4090D`、`L40S`、`RTX 6000 Ada`)* | **大量の同時処理に最適。** 32 GB カードの **3倍以上** の長文データを同時にメモリへ保持できるため、数十件の長文＋複数画像リクエストが一斉に来ても順番待ちになりません。 | `MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh` |
| **自宅PC ／ 3〜5人のスタジオで定番の `24 GB` カードを使う**<br>*日常のチャット、開発補助、画像読み取り、ときどき超長文の読解* | **単一 `RTX 4090 (24 GB)` または `RTX 3090 (24 GB)`** | **買い替え不要で十分快適！** 人間の読書速度をはるかに超える速さで回答でき、省メモリスイッチを1つ付ければ 24 GB カード1枚でもフル100万トークンの長文＋画像認識がそのまま動きます。 | 通常：`./scripts/deploy_local_gpu.sh`<br>超長文：`KV_BITS=4 ./scripts/deploy_local_gpu.sh` |
| **すでに `24 GB` カードが2枚刺さっているマシンがある**<br>*手持ちのデュアルGPU機を無駄なく使い切りたい* | **`2× RTX 4090` または `2× RTX 3090`（2枚合体モード）** | **24 GB カード2枚を合体させて 48 GB の大空間として活用**。1枚だけの時より単一回答も速くなり、数十並列のリクエストも処理できます。*(※これから新規で用意する場合は、単一の 32 GB / 48 GB カードの方がシンプルで高効率です。)* | `GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh` |
| **24時間省電力常駐ボット vs 100人規模の社内共有サーバー** | **`NVIDIA L4 (24 GB)`** *(省電力)*<br>**`80–96 GB データセンターGPU`** *(大規模共有)* | **`L4`** はデスクライト並みの低消費電力で社内軽量ボットの常時稼働に最適。**`H100 / A100-80G / PRO 6000 96G`** は大人数で超長文知識ベースを同時共有する場合向け（個人〜少人数ではオーバースペックです）。 | `./scripts/deploy_local_gpu.sh` |

---

## クイックスタート

```bash
git clone https://github.com/fjlmcm/glimmer-apex.git
cd glimmer-apex

# 1. 標準起動（32GB RTX 5090 では 64スロット + 1M FP8 KV + 50層 ViT + sm_120a NVFP4 が自動有効化）
./scripts/deploy_local_gpu.sh

# 2. 単一 24GB GPU フル 1M (1,048,576) マルチモーダルモード (RTX 4090 / RTX 3090)：
KV_BITS=4 ./scripts/deploy_local_gpu.sh

# 3. デュアル 24GB GPU ゼロ NCCL テンソル並列モード (2x RTX 4090 / 2x RTX 3090)：
GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh

# 4. 48GB+ GPU 大容量 KV プールモード (改造 4090 48G / L40S / A100-80G / PRO 6000)：
MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh
```

---

## 謝辞・ライセンス

- **ライセンス**：**[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** デュアルライセンス（詳細は [`NOTICE`](NOTICE) および [`CHANGELOG.md`](CHANGELOG.md) を参照）。
- **クレジット**：基盤エンジン [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)（MIT / Apache-2.0）、モデル重み Meta [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)（Apache-2.0）、直交制御ベクトル手法 [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)（Apache-2.0）。本リポジトリはモデルの重みファイルを同梱していません。
