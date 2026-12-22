# Glimmer-Apex (`v0.3.0`)

**単一 カスタム再構築（リライト）CUDA + Rust エンジンで2つの極限モードを実現（Meta Muse Glimmer 1.5 30B 対応）：24GB/32GB GPU フル `1M` コンテキスト＆`6,395 tok/s` `NVFP4` 汎用生成（`POST /v1/chat/completions`） ＋ 毎時 `206,971` 件（`53 ms`）ネイティブ・マルチモーダル意思決定エンジン（`POST /v1/decide`）**

[![Release](https://img.shields.io/badge/Release-v0.3.0-f59e0b.svg)](CHANGELOG.md)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 11.8–13.0](https://img.shields.io/badge/CUDA%2011.8--13.0-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-24G%2F32G%201M%20%C2%B7%2048G%207.06M-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Decision Engine](https://img.shields.io/badge/Decision%20Engine-206%2C971%2Fh%20%C2%B7%2053.4ms%200--Decode-10b981.svg)](#シナリオ2ネイティブ-30b-マルチモーダル意思決定エンジンpost-v1decide--v030-新搭載)

[English](README.md) | [简体中文](README_zh.md) | **日本語**

**`glimmer-apex`** は、Python / PyTorch 依存を一切排除し、**Meta Muse Glimmer 1.5 (30B)** の性能をハードウェア限界（Roofline）まで引き出すために設計された **カスタム再構築（リライト）CUDA + Rust ハイパフォーマンス推論＆意思決定エンジン**です（[`loopy`](https://github.com/itsthecsguy/loopy) をベースに大幅リファクタリング・拡張）。

### 1つのバイナリで2つのシナリオに対応（同一プロセスでの併用も可能）

| モードとエンドポイント | 主な用途 | 実機検証済パフォーマンス | ワンコマンド起動 |
| :--- | :--- | :--- | :--- |
| **1. 汎用生成＆ハイブリッドモード** *(標準)*<br>`POST /v1/chat/completions` + `POST /v1/decide` | チャット、開発、**プロンプトリライト**、長文読解、および **同一プロセスでの「高速審査 → リライト」・System-2 思考カスケード** | 単一 24G/32G で `1M` コンテキスト · `6,395 tok/s` `NVFP4` · `2,073 tok/s` バッチ · `4.19倍` 16並列投機 · 9枚画像 `<1秒` ViT | `./scripts/deploy_local_gpu.sh` |
| **2. 専任意思決定 Mega-Pool モード** *(`v0.3.0`)*<br>`POST /v1/decide` (`--spec off --mega-pool`) | 大量並列の **画像＋テキストコンテンツ審査、不正・スパム検知、エージェント意図ルーティング、RAG 再ランキング** | 単一 4090 48G で **`206,971 件/時`（約 `497万件/日`）** · **`53.4 ms`（`15.3倍` 高速）** · 3枚画像の隠しスパム検知 **`218 ms`** · **`706万` 物理 KV トークン** | `DECISION_MODE=1 ./scripts/deploy_local_gpu.sh` |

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

## 7構成マルチ世代GPU実機ベンチマーク ＆ 用途別かんたんガイド

詳細は [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) を参照してください。

![Glimmer-Apex 7構成マルチ世代GPU実機ベンチマーク](docs/assets/multi_gpu_matrix.svg)

| あなたの利用シーン | おすすめのGPU | 推奨モードと理由 | 起動コマンド |
| :--- | :--- | :--- | :--- |
| **個人メイン機 ／ 1〜15人の小規模チーム（開発・画像QA・超長文読解）** | **`RTX 5090 (32 GB)`** | **汎用生成モード（標準）**：ほぼ待ち時間ゼロで超高速応答し、最初からフル100万トークンの記憶容量が有効。 | `./scripts/deploy_local_gpu.sh` |
| **大量の画像・テキストコンテンツ審査 ／ 不正検知ゲートウェイ** | **`48 GB 大容量GPU`**<br>*(`48GB RTX 4090/4090D`, `L40S`, `6000 Ada`)* | **専任意思決定モード（`/v1/decide`）**：1枚で1日最大約 **500万件**（1件 `53 ms`）の審査と最大 **706万トークン** のメモリプールを実現。 | `DECISION_MODE=1 ./scripts/deploy_local_gpu.sh`<br>*(706万KVは `KV_BITS=4` 追加)* |
| **「まず審査し、通過分をリライトする」2段階パイプライン（20〜80並列）** | **`48 GB 大容量GPU`** | **ハイブリッド大容量モード**：**1つのプロセス**で `/v1/decide` ミリ秒審査と `/v1/chat/completions` リライトを同時処理（`340万` 共有KVプール）。 | `MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh` |
| **定番の単一 `24 GB` カード（自宅PC・小規模スタジオ） ／ デュアル `24 GB` 機** | **`RTX 4090 / 3090 (24 GB)`** | 単機でも `KV_BITS=4` でフル100万コンテキスト＋画像認識が動作。2枚刺し機は `GLIMMER_TP=2` で 48GB 合体。 | 単機1M：`KV_BITS=4 ./scripts/deploy_local_gpu.sh`<br>2枚合体：`GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh` |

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

- **ライセンス**：**[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** デュアルライセンス（[`NOTICE`](NOTICE) および [`CHANGELOG.md`](CHANGELOG.md) 参照）。基盤エンジン [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)、モデル重み Meta [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)、直交制御ベクトル [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)。モデルの重みファイルは同梱していません。
