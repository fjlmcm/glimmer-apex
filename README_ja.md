# Glimmer-Apex (`v0.5.0`)

**単一 カスタム再構築（リライト）CUDA + Rust エンジンで2つの極限モードを実現（Meta Muse Glimmer 1.5 30B 対応）：24G/32G フル `1M` コンテキスト（16G GPU でも `128K–487K` 解放！）、`8,241–8,706 tok/s` 公式 QAT `NVFP4` プレフィル、単一ストリーム平均 `538 tok/s`（Rust `314 tok/s`・数学 `502 tok/s`・改修 `1,392 tok/s`）`100%` 決定的投機デコード＆ネイティブ動画理解（`POST /v1/chat/completions`） ＋ 毎時 `545,040` 件（`151.4 件/秒`）高速判定＆毎時 `10,288` 本のフラッシュフレーム動画審査（`POST /v1/decide`）**

[![Release](https://img.shields.io/badge/Release-v0.5.0-f59e0b.svg)](CHANGELOG.md)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 11.8–13.0](https://img.shields.io/badge/CUDA%2011.8--13.0-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-16G%20487K%20%C2%B7%2024G%2F32G%201M%20%C2%B7%2048G%207.06M-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Decision & Video](https://img.shields.io/badge/Decision%20%26%20Video-545%2C040%2Fh%20Text%20%C2%B7%2010%2C288%2Fh%20Video-10b981.svg)](#v050--v040-の実機検証アップデート)

[English](README.md) | [简体中文](README_zh.md) | **日本語**

**`glimmer-apex`** は、Python / PyTorch 依存を一切排除し、**16 GB 普及帯 GPU** からハイエンド・データセンター NVIDIA GPU まで **Meta Muse Glimmer 1.5 (30B)** の性能をハードウェア限界（Roofline）まで引き出すために設計された **カスタム再構築（リライト）CUDA + Rust ハイパフォーマンス推論＆意思決定エンジン**です（[`loopy`](https://github.com/itsthecsguy/loopy) をベースに大幅リファクタリング・拡張）。

### `v0.5.0` & `v0.4.0` の実機検証アップデート

0. **`v0.5.0` — 96-CTA マルチノード GQA-16 投機ツリー FlashAttention-2（アトミック演算ゼロ）、ロスレス `131K` GPU 再パック Drafter Shortlist Head ＆ `+32%–43%` 決定的 `NVFP4` 高速化**：
   - `glm_tree_attn_flash_kernel` ＋ CUDA Graph 位置不変 8分割 Split-KV（`glm_tree_flash_merge_kernel`）により、**アトミック演算ゼロで `30/30 = 100.0%`（`temperature=0` 非キャッシュ完全一致）** を物理 **RTX 5090** で実証。
   - GPU 再パック `131,072` トークン DFlash-2 Shortlist LM Head（ドラフタヘッド演算 `-35.1%`、ターゲット検証は全 `202,048` 語彙で 100% ロスレス）＋形式別 `47`/`15` ノード自動ツリーにより、同一 **RTX 5090** 上で `NVFP4` HTTP 単一ストリーム生成を **`+31.8%〜+43.3%` 高速化**（英文 **`234.0 tok/s` `+35.7%`**、Rust **`314.0 tok/s` `+35.4%`**、Python **`284.9 tok/s` `+31.8%`**、日英中数学 **`502.1 tok/s` `+43.3%`**、コード改修 **`1,392.0 tok/s`**、6タスク平均 **`538.1 tok/s`**）、`INT4-Q4_K` 平均 **`277.9 tok/s`**、`NVFP4` `pp512` **`8,241.4 tok/s`（ピーク `8,705.9 tok/s`）**、`/v1/decide` `C=32` **`151.4 件/秒`（`54.5万件/時`）**、`1M + ViT + Drafter` VRAM **`26.75 GiB`** を達成。

1. **ネイティブ動画時系列理解（`video_url` MP4/MOV/WebM/GIF + `video_frames`）＋ BF16 Tensor-Core FlashAttention-2 ViT**：**RTX 5090** で画像 TTFT **`2.30倍` 高速化**（`110.5 ms`）、H.264 MP4 動画 TTFT **`2.25倍` 高速化**（`459.2 ms`）。さらに `POST /v1/decide` による **`0-Decode` 1秒フラッシュフレーム動画審査**で **`8/8 = 100.0%` 検知・`10,288 本/時`（単機 約 `24.7万本/日`、`2.61倍` 高速化）** を達成。
2. **公式ロスレス QAT `NVFP4.gguf` の Blackwell `sm_120a` `mxf4nvf4` 直結実行**：再量子化劣化ゼロで **RTX 5090** `pp512` **`7,197.6 tok/s`（`+19.0%`）**、`/v1/decide` **`94.0 件/秒`（`33.8万件/時`、`+14.8%`）** を達成。
3. **動的混合精度 `G64`（`2/3/4-bit`）エンジンによる物理 `16 GB` GPU 解放**：物理 **`16 GB RTX A4000`** にて **`UD-IQ3_M` `487K` コンテキスト（`25.0 tok/s`、GDDR6 帯域効率 `82%`）**、および **`UD-Q2_K_XL` ＋ 50層 ViT ＋ MP4 動画理解（`6/6 = 100%`）＋ `128K` コンテキスト（`15,794 / 16,376 MiB`）** を実機検証。
4. **ほぼゼロオーバーヘッドの GPU Token-Bitmask `JSON Schema` 制約付き生成 ＆ `< 0.05 ms` ホットスワップ異種混在 Multi-LoRA**：`C=32` バッチで **`1,262.42 tok/s`（`32/32 = 100.0%` 厳密スキーマ準拠 vs 非制約 `15/32 = 46.9%`、速度低下わずか `3.58%`）**；`--lora` は切替オーバーヘッド **`0.0 ms`** および同一 GPU バッチ内 3種混在並列実行（`C=24` **`91.25 件/秒`**）に対応。
5. **ホストピン留め DRAM Tier-2 Paged Radix KV キャッシュ（`--kv-host-cache-gb <GB>`）**：VRAM 上限の `3.1倍` のマルチテナント負荷において、追い出された `7.6K` トークン接頭辞の PCIe DMA 昇格により TTFT を **`1,544.8 ms → 90.6 ms`（`17.05倍` 高速化、`4/4` ビット完全一致）** に短縮。

### 1つのバイナリで2つのシナリオに対応（同一プロセスでの併用も可能）

| モードとエンドポイント | 主な用途 | 実機検証済パフォーマンス | ワンコマンド起動 |
| :--- | :--- | :--- | :--- |
| **1. 汎用生成・動画理解・JSON Schema モード** *(標準)*<br>`POST /v1/chat/completions` + `POST /v1/decide` | チャット、開発、**画像＆MP4/GIF動画理解**、**100%準拠 `json_schema` リライト**、**リクエスト単位 Multi-LoRA** | 16G `128K–487K` ＆ 24G/32G `1M` · **`7,198 tok/s` QAT `NVFP4`** · **`1,262 tok/s` (`3.6%`損) `json_schema`** · **`17.1倍` Tier-2 KV TTFT** | `./scripts/deploy_local_gpu.sh` |
| **2. 専任意思決定＆動画審査 Mega-Pool モード** *(`v0.3–v0.4`)*<br>`POST /v1/decide` (`--spec off --mega-pool`) | 大量並列の **画像・テキスト・MP4動画フラッシュフレーム審査、不正検知、Multi-LoRA ルーティング** | 単一 4090 48G **`206,971 件/時`（`53.4 ms`）** · 単一 5090 **`10,288 本/時`（約 `24.7万本/日`、`441 ms`）** · **`706万` 物理 KV トークン** | `DECISION_MODE=1 ./scripts/deploy_local_gpu.sh` |

---

## シナリオ1：汎用生成＆プロンプトリライト（`POST /v1/chat/completions`）

![Glimmer-Apex 汎用生成＆マルチスロット投機ベンチマーク](docs/assets/hero_benchmarks.svg)

1. **Blackwell `sm_120a` ネイティブ `NVFP4` (`mxf4nvf4`, `1,676 TFLOPS`) ＆ RTX 5090 単機 `2,073.4 tok/s`**：プレフィル **`6,394.9 tok/s`**、64並列バッチング **`2,073.4 tok/s` (`t=0.0`) / `1,869.4 tok/s` (`t=0.7`)** を達成し、全 64 スロット＋50層 ViT＋フル `1M` FP8 KV を `29.26 GiB` に収容。
2. **マルチスロット・バッチ投機的デコーディング（`C = 2 .. 16`、最大 `4.19倍` 高速化）**：RTX 5090 でコード生成 `C=2` `390.2 tok/s`（`2.57倍`）、`C=4` `555.0 tok/s`（`1.89倍`）、コード改修 `C=4` **`926.8 tok/s`**、`C=8` **`1,041.7 tok/s`**。
3. **単一 `24 GB RTX 4090` でフル `1M` (`1,048,576`) コンテキスト＋50層 ViT＋16スロット（`--kv-bits 4`）**：コンパクト SWA リング（`-38%` VRAM）＋**`NF4_64` 4-bit ページド Global KV** により `22.46 GiB` に完全収容。
4. **16トークン・サブページ Copy-on-Write Radix Prefix Cache（TTFT `38.7倍` 高速化）＆ 9枚画像 `948.3 ms` バッチ ViT ＆ ゼロ NCCL `TP = 2`（`--tp 2`）**。

---

## シナリオ2：ネイティブ 30B マルチモーダル意思決定エンジン（`POST /v1/decide` · `v0.3.0` 新搭載）

従来の生成 API による JSON 審査では、GPU 時間の 85〜95% が JSON トークンの逐次生成と規約プロンプトの再計算に浪費されていました。**`v0.3.0` は Glimmer 1.5 (30B + ViT-50) をネイティブ `0-Decode` ＋ `1マイクロ秒` System-2 ロールバック・カスケード意思決定エンジンへと進化させました**：

![Glimmer-Apex v0.3.0 単一 RTX 4090 48GB ネイティブ意思決定エンジン実測](docs/assets/decision_engine.svg)

- **`0-Decode` チャネル早送り ＋ 直交 `A..P` 単一トークンコードブック**：空の `to=self` ブロックを即座に閉じて `to=user` へ直行（生成トークン `0`）、`2..=16` 個の任意ラベルに対して単一パスの確率分布を出力。
- **スパース Gather LM Head ＋ GPU L2 キャッシュ内 `202,048` 全語彙厳密校正**：パックされた `512` トークンから各リクエスト末尾のみを抽出（LM Head 演算最大 `50分の1`）し、L2 キャッシュ内で全語彙 `LogSumExp`・シャノンエントロピー $H_{\text{vocab}}$・`label_mass`・校正済信頼度を計算（転送量わずか `152 Bytes/件`）。
- **Ragged Multi-Slot FlashAttention-2 ＋ 16トークン CoW Radix キャッシュ**：`4,589` トークンの審査規約＋ルーブリックのうち **`4,544` トークン（`99.0%`）** をゼロコピー共有し、`C=96` 高並列時のキャッシュ追い出し崩壊を完全に排除。
- **`1 µs` ゼロ再プレフィル System-1 $\to$ System-2 カスケード**：信頼度が `cascade_threshold` 未満のグレーゾーン案件のみ、KV スロットを `<1 µs` で `7` トークン巻き戻し（**プロンプト・画像の再計算ゼロ**）、`to=self` 深い推論＋監査理由生成へシームレスに移行。

| 審査ワークロード（4.6K 企業規約 ＋ 50層 ViT 有効 · 単一 RTX 4090 48GB） | 並列数 | 従来 `/v1/chat` | **`/v1/decide` (`v0.3.0`)** | **スループット倍率** | 従来 P50 | **`/v1/decide` P50** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **短文高速審査**（+70 tok、計 ~4.6K tok） | `C=1` | `1.25 件/s` (`4,485/h`) | **`16.77 件/s` (`60,374/h`)** | **`13.42×`** | `816.2 ms` | **`59.7 ms`** (最速 `53.4ms`, **`15.3×`**) |
| **短文高速審査**（+70 tok、計 ~4.6K tok） | **`C=96`** | `6.04 件/s` (`21,750/h`) | **`57.49 件/s` (`206,971/h` · `497万/日`)** | **`9.52×`** | `15,335.6 ms` | **`1,522.6 ms`** (**`10.1×`**) |
| **標準投稿／プロンプト審査**（+420 tok、計 ~4.9K tok） | **`C=96`** | `0.79 件/s` (`2,837/h`) | **`7.88 件/s` (`28,361/h`)** | **`10.00×`** | `117,692.4 ms` | **`11,835.0 ms`** (**`9.9×`**) |
| **長文／超長文審査**（+4.2K tok ／ 約2万語 +12.5K tok） | `C=16` | `1,403/h` ／ `692/h` | **`3,116/h` (`2.22×`) ／ `971/h` (`1.40×`)** | **`1.40×–2.22×`** | `39.0s` / `70.2s` | **`10.8s` / `34.5s`** |
| **マルチモーダル 3枚画像 ＋ 1,800 tok 審査** | `C=1` | `0.76 件/s` (`2,752/h`) | **`1.50 件/s` (`5,401/h`)** | **`1.96×`** | `1,465.5 ms` | **`669.1 ms`** *(短文3枚隠し広告 **`218ms`**)* |
| **ハイブリッド System-1 + System-2 カスケード** | `C=64` | — | **`8.98 件/s` (`32,316/h` · 実効 `43.9K tok/s`)** | — | — | **`6,299.8 ms`** |

---

## 8構成マルチ世代GPU実機ベンチマーク（16GB〜96GB）＆ 用途別かんたんガイド

詳細は [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) を参照してください。

![Glimmer-Apex マルチ世代GPU実機ベンチマーク](docs/assets/multi_gpu_matrix.svg)

| あなたの利用シーン | おすすめのGPU | 推奨モードと理由 | 起動コマンド |
| :--- | :--- | :--- | :--- |
| **個人メイン機 ／ 1〜15人の小規模チーム（開発・画像/動画QA・超長文読解）** | **`RTX 5090 (32 GB)`** | **汎用生成モード（標準）**：ほぼ待ち時間ゼロで超高速応答し、最初からフル100万トークンの記憶容量と動画理解が有効。 | `./scripts/deploy_local_gpu.sh` |
| **大量の画像・動画・テキスト審査 ／ 不正検知ゲートウェイ** | **`48 GB 大容量GPU`** または **`RTX 5090`** | **専任意思決定モード（`/v1/decide`）**：1日最大約 **500万件**の短文審査（4090 48G）や約 **24.7万本/日** のMP4動画フラッシュ審査（5090）を実現。 | `DECISION_MODE=1 ./scripts/deploy_local_gpu.sh` |
| **「まず審査し、通過分を JSON Schema でリライトする」2段階パイプライン** | **`48 GB 大容量GPU`** | **ハイブリッド大容量モード**：**1つのプロセス**で `/v1/decide` 審査と `100%` スキーマ準拠 `/v1/chat/completions` リライトを同時処理。 | `MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh` |
| **定番の単一 `24 GB` カード ／ デュアル `24 GB` 機** | **`RTX 4090 / 3090 (24 GB)`** | 単機でも `KV_BITS=4` でフル100万コンテキスト＋画像・動画認識が動作。2枚刺し機は `GLIMMER_TP=2` で 48GB 合体。 | 単機1M：`KV_BITS=4 ./scripts/deploy_local_gpu.sh`<br>2枚合体：`GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh` |
| **普及帯の `16 GB` カードで 30B 画像＋動画モデルをローカル稼働** | **`16 GB GPU`**<br>*(`RTX 4060 Ti 16G`, `4080 16G`, `5060 Ti 16G`, `A4000`)* | **自動 `16 GB` 混合精度モード（`v0.4.0`）**：16GB VRAM に 30B 本体＋画像・MP4動画理解＋`128K` 記憶（テキストのみなら `487K`）を完全収容。 | 画像・動画：`./scripts/deploy_local_gpu.sh`<br>長文テキスト：`ENABLE_VISION=0 ./scripts/deploy_local_gpu.sh` |

---

## クイックスタート

```bash
git clone https://github.com/fjlmcm/glimmer-apex.git
cd glimmer-apex

# 1. 汎用生成＆ハイブリッドモード（Chat/リライト ＋ /v1/decide ＋ System-2 カスケード同時有効）
./scripts/deploy_local_gpu.sh

# 2. 専任意思決定 Mega-Pool モード（POST /v1/decide -> 48GB GPU で 375万 FP8 / 706万 NF4 KV プール解放）
DECISION_MODE=1 ./scripts/deploy_local_gpu.sh
KV_BITS=4 DECISION_MODE=1 ./scripts/deploy_local_gpu.sh

# 3. 検証スイートの実行
python3 benchmarks/verify_e2e.py
python3 benchmarks/verify_decide.py
python3 benchmarks/stress_concurrency.py
```

---

## 謝辞・ライセンス

- **ライセンス**：**[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** デュアルライセンス（[`NOTICE`](NOTICE) および [`CHANGELOG.md`](CHANGELOG.md) 参照）。基盤エンジン [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)、モデル重み Meta [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)、直交制御ベクトル [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)、投機ツリー注意機構・Shortlist 着想参照 [`Koki-dec/muse-glimmer-photon-5090`](https://github.com/Koki-dec/muse-glimmer-photon-5090)（MIT）。モデルの重みファイルは同梱していません。
