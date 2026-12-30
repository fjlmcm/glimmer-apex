# Glimmer-Apex

**Meta Muse Glimmer 1.5 (30B) 向け ゼロ Python・カスタム再構築（リライト）CUDA + Rust 推論＆ネイティブ意思決定エンジン（`16 GB – 96 GB` NVIDIA GPU 対応）**

[![Release](https://img.shields.io/badge/Release-v0.7.0-f59e0b.svg)](https://github.com/fjlmcm/glimmer-apex/releases/latest)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 11.8–13.0](https://img.shields.io/badge/CUDA%2011.8--13.0-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-16G%20487K%20%C2%B7%2024G%2F32G%201M%2B%20%C2%B7%2096G%2021.44M-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Container](https://img.shields.io/badge/GHCR-ghcr.io%2Ffjlmcm%2Fglimmer--apex-10b981.svg)](#クイックスタート)

[English](README.md) | [简体中文](README_zh.md) | **日本語**

**`glimmer-apex`** は、Python / PyTorch 依存を一切排除し、**16 GB 普及帯 GPU** からコンシューマ単機・マルチ GPU・48 GB 大容量カード・データセンター GPU まで **Meta Muse Glimmer 1.5 (30B)** の性能をハードウェア限界（Roofline）まで引き出す **カスタム再構築（リライト）CUDA + Rust 推論＆意思決定エンジン**です（[`loopy`](https://github.com/itsthecsguy/loopy) をベースに大幅拡張）。**単一バイナリ**で OpenAI/Anthropic 互換の画像・動画対応生成サーバー（`POST /v1/chat/completions`）と、ネイティブ `0-Decode` マルチモーダル・動画フラッシュ審査エンジン（`POST /v1/decide`）の両方を提供します。

---

## 主な実機検証パフォーマンス一覧（`v0.7.0` · 全 5 世代 10 構成 GPU 実測 · 4 大コミュニティベンチマーク準拠）

| 機能領域 | 実機 GPU ベンチマーク結果 | コア CUDA / Rust 技術革新 |
| :--- | :--- | :--- |
| **コンシューマ VRAM `1M` プール、`2,144万` `NVFP4` KV ＆ `0 GiB` 動的 ViT** | **`16 GB`**：`128K` + ViT + MP4（`15.4 GiB`）または `487K` テキスト<br>**`24G / 32G`**：フル `1M` + ViT（`22.5` / `26.8 GiB`；`--vision-dynamic` **待機時 `0 GiB` ViT VRAM**、画像 TTFT `206.7 ms`）；**`32K→496K` ニードル `100%`**（5090 `128K` **`175.9 tok/s`**、**`496K` `92.9 tok/s`**）<br>**`48G / 80G / 96G`**：`706万`（48G）· `867万`（H800/A800 FP8）· **`2,144万` 物理 `NVFP4` KV**（PRO 6000 96G 実測 `21,437,696` tok!） | 39層 SWA コンパクト環状バッファ ＋ 13層 Global ページド `FP8`/`NF4_64`/**`NVFP4`（`3.66 KiB/tok`）**（**スパース破棄ゼロ**）＋ `--vision-dynamic` 2層ピン留めホスト ViT ストリーミング ＋ `BK=32` 32分割 Split-KV（`128K` **`3.63倍`**）＋ Tier-2 ホスト KV（`17.1倍`） |
| **6-Warp Intra-CTA Split-K、`SamLookup` ＆ GPU ツリーサンプリング** | **PRO 6000 `NVFP4`（`v0.7.0`）**：HTTP 6課題平均 **`381.4 tok/s`**（`v0.6.0` CLI `238.7` 比 **`+59.8%`**；非検索平均 **`407.0`**、数学 **`462.8`**、JSON **`599.6`**）；**`temp=0.7` `347.7 tok/s`（`+82.2%`）**、`temp=1.0` **`276.3 tok/s`（`+40.6%`）**!<br>**48G `sm_89`（`G256 W4A8`）**：コード3課題平均 **`319.9 tok/s`（`+69.1%`**、Rust `262.5` · LRU `319.0` · Copy `378.3`）· `2K` プリフィル **`4,132.5 tok/s`**；5090 Copy-Lookup **`1,392.0`** | **6-Warp Intra-CTA Split-K（Blackwell `+18.7%` / Ada `G256 W4A8` `+69.1%`、グローバル部分和ゼロ）** ＋ `M=24` 実機較正ツリー幅 ＋ `O(1)` 接尾辞オートマトン `SamLookup` ＋ 1同期融合 Commit/Inject ＋ 無劣化 `131K` ドラフタ頭 / `202K` 全語彙検証 |
| **単一 GPU `2,820 E2E / 2,865 dec tok/s` ＆ `DSpark` `C=80` 並列投機** | **PRO 6000 96G `NVFP4`**：短プロンプト `mt=256` **`C=128` `2,819.9 E2E / 2,865.0 dec tok/s`**（`C=96` `2,440.7 / 2,485.2`）；**`v0.7.0` `DSpark` 静的グラフ並列投機（`mt=192` BST コード）**：`C=64` **`1,387.3 E2E / 1,771.7 dec`（非投機比 `+14.8%`）** · **`C=80` `1,526.4 E2E / 1,985.8 dec tok/s`**!<br>**RTX 5090**：`pp512` **`8,437.7 tok/s`** · `C=64` **`2,073.4`** (`Q4_K`)；**H800**：`1,376.9`；**A800**：`1,112.3` | 2D TMA `mxf4nvf4` Tensor Core ＋ **`DSpark` 静的グラフ不揃い並列投機検証（`C=16..80`）** ＋ `{128..512}` パディング末尾プリフィル（`5,730 tok/s`）＋ L48 非同期 Stream-2 タップ注入 ＋ **4 大ベンチマーク規約 `100%` 準拠**（`truetok`/`club-3090`/`Strata`/`InferMesh`） |
| **ネイティブ ATEM ツール呼出＆ゼロ FFmpeg 動画理解** | **`OpenEvals / Pi` `262K` 3ターン ATEM ツール呼出 `100%` 合格**（5090/H800/A800、2ターン目 Radix 命中 `47 ms`）；単一画像 **`110.5 ms`** · MP4 動画 **`459.2 ms`** · 9枚画像 **`948.3 ms`** | Meta 公式 `chat_template.jinja` 準拠 `<atem:function_calls>` フォーマッタ＆ストリーミング XML パーサ ＋ BF16 MMA FA2 50層 ViT ＋ 純 Rust 製 MP4/GIF `Conv3d` パイプライン |
| **ネイティブ `0-Decode` 意思決定（`POST /v1/decide`）** | **短文分類**：**`554K 件/時`**（PRO 6000 `C=64`）· **`545K 件/時`**（5090 `C=32`）· **`287K 件/時`**（H800）<br>**`4.6K` 規約＋ViT**：**`206,971 件/時`**（最短 `53.4 ms`、4090 48G `C=96`）<br>**MP4 1秒フラッシュ動画**：**`10,288 本/時`**（`440.6 ms`、`8/8 = 100%`、5090） | `0-Decode` チャネル早送り ＋ 直交 `A..P` コードブック ＋ Sparse Gather LM Head ＋ GPU L2 内 `202K` 語彙 `LogSumExp`/エントロピー校正 ＋ `< 1 µs` System-2 ロールバック・カスケード |
| **`100%` `JSON Schema` ＆ホット Multi-LoRA** | `C=32` バッチ **`1,262.4 tok/s`**（`32/32 = 100%` スキーマ準拠、速度低下わずか `3.58%`）· リクエスト単位 Multi-LoRA **`< 0.05 ms` 切替** | `VocabByteTrie`（`97%` UTF-8 枝刈り）＋ GPU L2 ビットマスク FSM · 同一バッチ異種混在 BF16 `--lora` · 直交制御ベクトル `--cvec` · ゼロ NCCL `--tp 2` |

---

## クイックスタート

### 方法 A — 自動最適化デプロイスクリプト（`16G / 24G / 32G / 48G / 96G` GPU を自動判別）

```bash
git clone https://github.com/fjlmcm/glimmer-apex.git && cd glimmer-apex

# 1. 汎用生成・画像＆MP4/GIF動画理解・JSON Schema・ハイブリッドモード（標準）：
./scripts/deploy_local_gpu.sh

# 2. 専任意思決定＆動画フラッシュ審査 Mega-Pool モード（POST /v1/decide）：
DECISION_MODE=1 ./scripts/deploy_local_gpu.sh

# 3. よく使うオプション：
USE_QAT_NVFP4=1 KV_HOST_CACHE_GB=8 ./scripts/deploy_local_gpu.sh   # Blackwell QAT NVFP4 + 8GB ホスト DRAM Tier-2 KV
KV_BITS=4 ./scripts/deploy_local_gpu.sh                            # 単一 24GB GPU でフル 1M コンテキスト＋ViT 解放
GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh                         # デュアル 24GB GPU ゼロ NCCL TP=2
```

### 方法 B — ビルド不要の Linux `x86_64` プリビルドバイナリ（`CUDA 13` · `sm_80 / 86 / 89 / 90 / 120a`）

```bash
curl -fsSLO https://github.com/fjlmcm/glimmer-apex/releases/latest/download/loopy-linux-x64.gz
gunzip -f loopy-linux-x64.gz && chmod +x loopy-linux-x64

# Blackwell（RTX 5090 / RTX PRO 6000）— 公式 QAT NVFP4 + DFlash-2：
./loopy-linux-x64 pull glimmer-nvfp4 && ./loopy-linux-x64 pull glimmer-dflash-nvfp4
./loopy-linux-x64 serve glimmer-nvfp4 --ctx-size 262144 --host 0.0.0.0 --port 8000

# 24GB–96GB GPU（RTX 3090 / 4090 / L40S / A100 / H100 / H200）— INT4-Q4_K + DFlash-2：
./loopy-linux-x64 pull glimmer-1.5-30b && ./loopy-linux-x64 pull glimmer-dflash
./loopy-linux-x64 serve glimmer-1.5-30b --ctx-size 262144 --host 0.0.0.0 --port 8000
```

### 方法 C — Docker / GHCR コンテナ ＆ Hugging Face Jobs

```bash
docker run --gpus all -p 8000:8000 -v ./models:/models \
  -e LOOPY_PULL_MODELS="glimmer-nvfp4,glimmer-dflash-nvfp4" \
  ghcr.io/fjlmcm/glimmer-apex:latest \
  serve glimmer-nvfp4 --ctx-size 262144 --host 0.0.0.0 --port 8000
```

---

## 用途別かんたん GPU ＆ モード選びガイド

| あなたの利用シーン | おすすめの GPU | 推奨モードと理由（平易な解説） | 起動コマンド |
| :--- | :--- | :--- | :--- |
| **個人メイン機 ／ 1〜15人の小規模チーム**<br>*開発、画像・動画 QA、コードベース全体や長編資料の読解* | **`RTX 5090 (32 GB)`** | **汎用生成モード（標準）**：ほぼ待ち時間ゼロで応答し、最初からフル 100万トークンの記憶容量と画像・動画理解が有効。 | `./scripts/deploy_local_gpu.sh` |
| **大量の投稿・画像・ショート動画審査ゲートウェイ**<br>*長文規約に基づき何百万件もの投稿・商品画像・MP4動画を高速審査* | **`48 GB 大容量 GPU`** *(`48G 4090/4090D`, `L40S`, `6000 Ada`)* または **`RTX 5090`** | **専任意思決定モード（`/v1/decide`）**：48G 単機で1日約 **500万件**の短文審査（`53 ms`）と **706万トークン**の大容量メモリを両立；5090 単機で約 **24.7万本/日** のMP4動画フラッシュ審査を実現。 | `DECISION_MODE=1 ./scripts/deploy_local_gpu.sh`<br>*(706万KVは `KV_BITS=4` 追加)* |
| **「まず審査し、通過分を JSON でリライト」2段階処理**<br>*20〜80並列、2千〜2万語 ＋ 3〜9枚画像* | **`48 GB 大容量 GPU`** | **ハイブリッド大容量モード**：**1つのプロセス**で `/v1/decide` 審査と `100%` スキーマ準拠 `/v1/chat/completions` リライトを同時処理（`340万` 共有 KV プール）。 | `MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh` |
| **定番の単一 `24 GB` カード ／ デュアル `24 GB` 機** | **`RTX 4090 / 3090 (24 GB)`** | 単機でも `KV_BITS=4` でフル 100万コンテキスト＋画像・動画認識が動作。2枚刺し機は `GLIMMER_TP=2` で 48GB 空間に合体。 | 単機1M：`KV_BITS=4 ./scripts/deploy_local_gpu.sh`<br>2枚合体：`GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh` |
| **普及帯の `16 GB` カードで 30B 画像＋動画モデルを稼働** | **`16 GB GPU`**<br>*(`RTX 4060 Ti 16G`, `4080 16G`, `5060 Ti 16G`, `A4000`)* | **自動 `16 GB` 混合精度モード**：16GB VRAM に 30B 本体＋画像・MP4動画理解＋`128K` 記憶（テキストのみなら `487K`）を完全収容。 | 画像・動画：`./scripts/deploy_local_gpu.sh`<br>長文テキスト：`ENABLE_VISION=0 ./scripts/deploy_local_gpu.sh` |

---

## 単一バイナリ内のデュアルエンジン構成

### エンジン 1：汎用生成・マルチモーダル動画・`JSON Schema`（`POST /v1/chat/completions`）

![Glimmer-Apex 汎用生成＆マルチスロット投機ベンチマーク](docs/assets/hero_benchmarks_ja.svg)

- **96-CTA 投機ツリー FA2 ＋ 192-CTA 並列 Merge ＋ GPU ツリーサンプリング**：RTX 5090 で CLI 6課題平均 **`292.5 tok/s`（`+11.8%`）**、**`temp=0.7` `205.7 tok/s`（`+58.6%`）**、Meta 公式 `temp=1.0` **`196.5 tok/s`**、`496K` (~500K) ニードル **`92.9 tok/s`（`100%`）**、`8K` Split-KV MultiSpec **`+64%..+95%`**、32課題 Python＆数学スモークテスト **`32/32 = 100%`** を実証。
- **PRO 6000 96G `2,820 E2E / 2,865 dec tok/s` ＆ ネイティブ ATEM ツール呼出 ＆ `100%` `JSON Schema` / Multi-LoRA**：PRO 6000 `C=128`（短プロンプト `mt=256`）**`2,819.9 E2E / 2,865.0 dec tok/s`**（`C=96`: `2,440.7 / 2,485.2`）＋ **`2,043万` NF4 KV プール**、`pp512` **`8,437.7 tok/s`**、`OpenEvals / Pi` `262K` ATEM `100%` 合格、`C=32` `json_schema` **`1,262.4 tok/s`**、`< 0.05 ms` 同一バッチ Multi-LoRA に対応。

### エンジン 2：ネイティブ `0-Decode` マルチモーダル＆動画意思決定エンジン（`POST /v1/decide`）

![Glimmer-Apex ネイティブ意思決定エンジン実測](docs/assets/decision_engine_ja.svg)

- **`0-Decode` チャネル早送り ＋ Sparse Gather LM Head ＋ GPU L2 内 `202K` 全語彙校正**：生成トークン `0` で任意 `2..=16` ラベルの確率分布・シャノンエントロピー $H_{\text{vocab}}$・校正済信頼度を単一パス出力。`cascade_threshold` 未満のグレーゾーン案件のみ **`< 1 µs` で `7` トークン巻き戻し（再プレフィル一切不要）**、`to=self` 深い推論へ移行。
- **実機スループット**：単一 RTX 5090 で **`545,040 件/時`（`151.4 件/秒`）** および **MP4 1秒フラッシュ動画審査 `10,288 本/時`（`440.6 ms`、`8/8 = 100%`）**；単一 RTX 4090 48G（`4.6K` 企業規約＋ViT 有効）で **`206,971 件/時`（最短 `53.4 ms`、従来 `/v1/chat` 比 `9.52×–13.42×`）** と **`706万` NF4 KV プール**を実現。

---

## 10構成・全5世代 GPU 実機マトリクス（`sm_80 / 86 / 89 / 90 / 120a` · `16 GB – 96 GB`）

![Glimmer-Apex マルチ世代GPU実機ベンチマーク](docs/assets/multi_gpu_matrix_ja.svg)

![Glimmer-Apex 並列スケーリング曲線](docs/assets/concurrency_scaling_ja.svg)

全 10 構成（RTX PRO 6000 96G・RTX 5090・H800 PCIe・A800 80G・RTX 4090 48G・2×4090 TP=2・RTX 4090 24G・RTX 3090・L4・RTX A4000 16G）の詳細ベンチマーク・Roofline 解析・アブレーション実験は [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md)、CLI・モデル一覧・Docker ガイドは [`docs/usage.md`](docs/usage.md)、更新履歴は [`CHANGELOG.md`](CHANGELOG.md) を参照してください。

---

## 謝辞・ライセンス

- **ライセンス**：**[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** デュアルライセンス（[`NOTICE`](NOTICE) 参照）。
- **謝辞**：基盤エンジン [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)（MIT / Apache-2.0）、モデルアーキテクチャおよび量子化重み Meta [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)（Apache-2.0）、直交制御ベクトル手法 [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)（Apache-2.0）、マルチノード投機ツリー注意機構および Drafter Shortlist の設計着想 [`Koki-dec/muse-glimmer-photon-5090`](https://github.com/Koki-dec/muse-glimmer-photon-5090)（MIT）。本リポジトリにモデル重みは同梱していません。
