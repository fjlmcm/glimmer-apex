# Glimmer-Apex

**面向 Meta Muse Glimmer 1.5 (30B) 的零 Python、深度重写 CUDA + Rust 高性能推理与原生决策引擎（全系覆盖 `16 GB – 96 GB` NVIDIA 显卡）**

[![Release](https://img.shields.io/badge/Release-v0.7.0-f59e0b.svg)](https://github.com/fjlmcm/glimmer-apex/releases/latest)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 11.8–13.0](https://img.shields.io/badge/CUDA%2011.8--13.0-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-16G%20487K%20%C2%B7%2024G%2F32G%201M%2B%20%C2%B7%2096G%2021.44M-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Container](https://img.shields.io/badge/GHCR-ghcr.io%2Ffjlmcm%2Fglimmer--apex-10b981.svg)](#30-秒快速上手)

[English](README.md) | **简体中文** | [日本語](README_ja.md)

**`glimmer-apex`** 是专为压榨 **Meta Muse Glimmer 1.5 (30B)** 在 **16 GB 普及型显卡**、消费级单卡/双卡、48 GB 双面颗粒魔改卡与数据中心 GPU 上的物理极限（Roofline）而打造的**零 Python/PyTorch 依赖、深度重写的原生 CUDA + Rust 推理与决策引擎**（基于 [`loopy`](https://github.com/itsthecsguy/loopy) 深度重构与扩展）。**单个编译二进制文件**同时提供兼容 OpenAI/Anthropic 的多模态图文视频生成服务（`POST /v1/chat/completions`）与原生 `0-Decode` 毫秒级图文/视频闪帧决策引擎（`POST /v1/decide`）。

---

## 核心真机实测能力一览（`v0.7.0` 五代全架构 10 档物理显卡实测 · 四套社区评测协议满分兼容）

| 核心维度 | 物理显卡真机实测成绩 | 底层 CUDA / Rust 架构创新 |
| :--- | :--- | :--- |
| **消费级显存百万池、`2,144 万` `NVFP4` KV 与 `0 GiB` 动态视觉** | **`16 GB`**：`128K` + ViT + MP4（`15.4 GiB`）或 `48.7 万` 文本<br>**`24G / 32G`**：满血 `1M` + ViT（`22.5` / `26.8 GiB`；`--vision-dynamic` **闲时 `0 GiB` ViT 显存**、单图 `206.7 ms`）；**`32K→496K` 捞针 `100%`**（5090 `128K` **`175.9 tok/s`**、**`496K` `92.9 tok/s`**）<br>**`48G / 80G / 96G`**：`706 万`（48G）· `867 万`（H800/A800 FP8）· **`2,144 万` 物理 `NVFP4` KV**（PRO 6000 96G 实测 `21,437,696` tok!） | 39 层紧凑 SWA 环 + 13 层全局分页 `FP8`/`NF4_64`/**`NVFP4`（`3.66 KiB/tok`）** 池（**零稀疏丢块损智**）+ `--vision-dynamic` 双层锁页内存乒乓流式 ViT + `BK=32` 32 路 Split-KV（`128K` 解码 **`3.63×`**）+ 主机二级 KV（`17.1×`） |
| **6-Warp 块内 Split-K、`SamLookup` 与 GPU 原位树采样** | **PRO 6000 `NVFP4`（`v0.7.0`）**：HTTP 6 题均值 **`381.4 tok/s`**（较 `v0.6.0` CLI `238.7` 跃升 **`+59.8%`**；非检索均值 **`407.0`**、数学 **`462.8`**、JSON **`599.6`**）；**`temp=0.7` `347.7 tok/s`（`+82.2%`）**、`temp=1.0` **`276.3 tok/s`（`+40.6%`）**!<br>**48G `sm_89`（`G256 W4A8`）**：代码 3 题均值 **`319.9 tok/s`（`+69.1%`**，Rust `262.5` · LRU `319.0` · Copy `378.3`）· `2K` 预填充 **`4,132.5 tok/s`**；5090 Copy-Lookup **`1,392.0`** | **6-Warp 块内 Split-K（Blackwell `+18.7%` / Ada `G256 W4A8` `+69.1%`，零全局分片读写）** + `M=24` 硅片标定树宽 + `O(1)` 在线后缀自动机 `SamLookup` + 单次同步融合 Commit/Inject + 无损 `131K` 草稿头 / `202K` 全词表校验 |
| **单卡 `2,820 E2E / 2,865 dec tok/s` 与 `DSpark` `C=80` 参差投机** | **PRO 6000 96G `NVFP4`**：短输入 `mt=256` **`C=128` `2,819.9 E2E / 2,865.0 dec tok/s`**（`C=96` `2,440.7 / 2,485.2`）；**`v0.7.0` `DSpark` 静态图参差投机（`mt=192` BST 代码）**：`C=64` **`1,387.3 E2E / 1,771.7 dec`（超裸解码 `+14.8%`）** · **`C=80` `1,526.4 E2E / 1,985.8 dec tok/s`**!<br>**RTX 5090**：`pp512` **`8,437.7 tok/s`** · `C=64` **`2,073.4`** (`Q4_K`)；**H800**：`1,376.9`；**A800**：`1,112.3` | 2D TMA `mxf4nvf4` Tensor Core + **`DSpark` 静态图参差多槽投机校验（`C=16..80`）** + `{128..512}` 静态图对齐尾块预填充（`5,730 tok/s`）+ L48 双流异步特征注入 + **四套社区评测协议 `100%` 兼容**（`truetok`/`club-3090`/`Strata`/`InferMesh`） |
| **原生 ATEM 工具调用、视觉与视频理解** | **`OpenEvals / Pi` `262K` 三轮 ATEM 工具调用 `100%` 通过**（5090/H800/A800，第 2 轮 Radix 命中仅 `47 ms`）；单图 **`110.5 ms`** · MP4 视频 **`459.2 ms`** · 9 图并批 **`948.3 ms`** | 逐行对齐 Meta 官方 `chat_template.jinja` 的 `<atem:function_calls>` 模板与流式 XML 解析器 + BF16 MMA FA2 50 层 ViT + 纯 Rust MP4/GIF 时序 `Conv3d` 管线 |
| **原生 `0-Decode` 决策引擎（`POST /v1/decide`）** | **短 Prompt 分类**：**`55.4 万/h`**（PRO 6000 `C=64`）· **`54.5 万/h`**（5090 `C=32`）· **`28.7 万/h`**（H800）<br>**重负载 `4.6K` 规则+ViT-50**：**`206,971 次/h`**（最快 `53.4 ms`，4090 48G `C=96`）<br>**MP4 闪帧视频审**：**`10,288 条/h`**（`440.6 ms`，`8/8 = 100%`，5090） | `0-Decode` 通道快进 + 正交 `A..P` 单 Token 码本 + 稀疏末位 Gather LM Head + L2 内 `202K` 全词表 `LogSumExp`/香农熵校准 + `< 1 µs` 零重算 System-2 灰区级联 |
| **`100%` 严苛 `JSON Schema` 与热切多 LoRA** | `C=32` 批处理 **`1,262.4 tok/s`**（`32/32 = 100%` Schema 合法，吞吐损耗仅 `3.58%`）· 请求级多 LoRA **`< 0.05 ms` 零感热切**（同批混跑 `91.3 次/s`） | `VocabByteTrie`（`97%` UTF-8 子树剪枝）+ GPU L2 位掩码 FSM · 同 Batch 异构 BF16 `--lora` · 正交方向控制向量 `--cvec` · 零 NCCL 双卡 `--tp 2` |

---

## 30 秒快速上手

### 方式 A — 一键自适应部署脚本（自动识别 `16G / 24G / 32G / 48G / 96G` 显卡并匹配最佳参数）

```bash
git clone https://github.com/fjlmcm/glimmer-apex.git && cd glimmer-apex

# 1. 通用生成、图文与 MP4/GIF 视频理解、JSON Schema 与双模混合模式（默认）：
./scripts/deploy_local_gpu.sh

# 2. 专职极限图文与短视频闪帧审核模式（POST /v1/decide -> 释放 Mega-Pool 超大 KV 池）：
DECISION_MODE=1 ./scripts/deploy_local_gpu.sh

# 3. 常用进阶开关：
USE_QAT_NVFP4=1 KV_HOST_CACHE_GB=8 ./scripts/deploy_local_gpu.sh   # Blackwell 官方无损 QAT NVFP4 + 8GB 二级主机内存 KV
KV_BITS=4 ./scripts/deploy_local_gpu.sh                            # 单张 24GB 显卡解锁满血 1M 上下文 + 识图
GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh                         # 双 24GB 显卡零 NCCL TP=2 合体模式
```

### 方式 B — 免编译 Linux `x86_64` 预编译多架构二进制（`CUDA 13` · 覆盖 `sm_80 / 86 / 89 / 90 / 120a`）

```bash
curl -fsSLO https://github.com/fjlmcm/glimmer-apex/releases/latest/download/loopy-linux-x64.gz
gunzip -f loopy-linux-x64.gz && chmod +x loopy-linux-x64

# Blackwell 架构（RTX 5090 / RTX PRO 6000）—— 自动拉取 SHA-256 校验过的官方 QAT NVFP4 + DFlash-2：
./loopy-linux-x64 pull glimmer-nvfp4 && ./loopy-linux-x64 pull glimmer-dflash-nvfp4
./loopy-linux-x64 serve glimmer-nvfp4 --ctx-size 262144 --host 0.0.0.0 --port 8000

# 24GB–96GB 显卡（RTX 3090 / 4090 / L40S / A100 / H100 / H200）—— INT4-Q4_K + DFlash-2：
./loopy-linux-x64 pull glimmer-1.5-30b && ./loopy-linux-x64 pull glimmer-dflash
./loopy-linux-x64 serve glimmer-1.5-30b --ctx-size 262144 --host 0.0.0.0 --port 8000
```

### 方式 C — Docker / GHCR 容器与 Hugging Face Jobs 一键运行

```bash
docker run --gpus all -p 8000:8000 -v ./models:/models \
  -e LOOPY_PULL_MODELS="glimmer-nvfp4,glimmer-dflash-nvfp4" \
  ghcr.io/fjlmcm/glimmer-apex:latest \
  serve glimmer-nvfp4 --ctx-size 262144 --host 0.0.0.0 --port 8000

# 或基于 Release 预编译二进制本机 ~10 秒极速构建镜像（源码完整编译可改 BUILD_MODE=source）：
docker build --build-arg BUILD_MODE=prebuilt -t glimmer-apex .
```

---

## 我该选哪张显卡与哪种模式？（零门槛大白话选卡指南）

| 你的实际使用场景 | 最推荐的显卡 | 推荐模式与大白话原因 | 一键启动命令 |
| :--- | :--- | :--- | :--- |
| **个人主力 / 1～15 人小团队日常聊天写代码**<br>*发多图或短视频问答、读整个代码库或长书稿，追求“秒回”体感* | **`RTX 5090 (32 GB)`** | **通用生成模式（默认）**：全场综合体验第一。单人提问几乎零等待，十几人同时发图提问也飞快，默认自带百万上下文超长记忆。 | `./scripts/deploy_local_gpu.sh` |
| **专职海量内容、图文与短视频审核风控网关**<br>*按长篇企业审核规范，全天候高并发筛查帖子、商品图或短视频* | **`48 GB 大显存显卡`** *(`48G 4090/4090D`、`L40S`、`6000 Ada`)* 或 **`RTX 5090`** | **专职极限决策模式（`/v1/decide`）**：48G 卡一天可审近 **500 万条**带长规则短内容（`53 ms`）并装下 **706 万 tokens** 超大内存池；5090 每天可闪审约 **24.7 万条** MP4 视频（`441 ms`）。 | `DECISION_MODE=1 ./scripts/deploy_local_gpu.sh`<br>*(706万池加 `KV_BITS=4`)* |
| **“先审核拦截、合规再按 JSON 格式改写”流水线**<br>*20～80 路并发，单次 2千～2万字 + 3～9 张图* | **`48 GB 大显存显卡`** | **双模混合大池模式**：**同一个进程**里先调 `/v1/decide` 毫秒级初审，合规流量直接调同进程 `100%` 格式合法的 `/v1/chat/completions` 改写，共享 `340 万` KV 池，不用占两份显存。 | `MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh` |
| **手头是常见的单张 `24 GB` 显卡**<br>*个人电脑 / 3～5 人工作室日常聊天、编程、识图与读长文档* | **单张 `RTX 4090 (24 GB)` 或 `RTX 3090 (24 GB)`** | **通用生成模式**：远超人眼阅读速度；需要读超长文档时加一个 `KV_BITS=4` 开关，单张 24 GB 卡直接解锁满血百万上下文 + 识图视频理解。 | 日常：`./scripts/deploy_local_gpu.sh`<br>百万长文：`KV_BITS=4 ./scripts/deploy_local_gpu.sh` |
| **现成双 `24 GB` 卡机器 vs 24 小时静音省电挂机** | **`2× RTX 4090 / 3090`** *(双卡)*<br>**`NVIDIA L4`** *(低功耗)* | `GLIMMER_TP=2` 把现成两张 24G 卡拼成 48G 大空间；`L4` 满载仅 `72W` 耗电如台灯，适合内网常驻轻量助手。 | 双卡：`GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh` |
| **手头是普及型 `16 GB` 显卡**<br>*想在不换 24G+ 显卡的前提下，本机流畅跑 30B 图文+短视频理解* | **`16 GB 显卡`**<br>*(`RTX 4060 Ti 16G`、`4080 16G`、`5060 Ti 16G`、`A4000`)* | **`16 GB` 自动混合精度模式**：脚本自动匹配混合精度权重与 4-bit KV，16G 显存直接装下 30B 模型 + 识图与 MP4 视频理解 + `128K` 记忆（纯文本更可达 `48.7 万` 记忆）。 | 图文视频：`./scripts/deploy_local_gpu.sh`<br>超长纯文本：`ENABLE_VISION=0 ./scripts/deploy_local_gpu.sh` |

---

## 单二进制双引擎核心架构

### 引擎一：通用生成、多模态视频与结构化改写（`POST /v1/chat/completions`）

![Glimmer-Apex 通用生成与多槽投机性能对标](docs/assets/hero_benchmarks_zh.svg)

1. **96-CTA 多节点 GQA-16 投机树 FlashAttention-2 + 无损 `131K` 草稿 Shortlist 头**：单次 K/V 分块在 `16` 个 GQA 查询头 × 最高 `48` 个投机树节点间协同复用（CUDA Graph 位置无关 8 路 Split-KV，**零 `atomicAdd`/`atomicMax`**），配合 GPU 原地重排 `131,072` 草稿词表与目标模型全量 `202,048` 词表无损校验，在 RTX 5090 上跑出 **Rust `314.0 tok/s`、数学 `502.1 tok/s`、重构 `1,392.0 tok/s`** 且 **`30/30 = 100%` `temperature=0` 逐字符一致**。
2. **官方 QAT `NVFP4.gguf` 原生直载 Blackwell `sm_120a` & `2,073.4 tok/s` 连续批处理**：零重算量化直驱 `mxf4nvf4` Tensor Core（`pp512` **`8,241.4 tok/s`**、`pp2048` **`7,238.6 tok/s`**），64 并发连续批处理达 **`2,073.4 tok/s`（`t=0`）/ `1,869.4 tok/s`（`t=0.7`）**，16 槽批量投机 `MultiSpec`（`C=2..16`）达 **`555.0 tok/s`（编程）/ `1,041.7 tok/s`（重构）**。
3. **消费级显存 `1M` 上下文（`16 GB – 48 GB`）+ 主机锁页内存二级 KV 缓存**：紧凑 SWA 环形缓冲（`-38%` 显存）+ 分页 `FP8` / `NF4_64` 全局池让 **`1M` + ViT 在 24G 4090 仅占 `22.46 GiB`、32G 5090 仅占 `26.75 GiB`**；`--kv-host-cache-gb` 异步 PCIe DMA 换入将超容多租户首字延迟压缩 **`17.05×`（`1,544.8 ms → 90.6 ms`）**。
4. **16-Token 子页级写时复制 Radix 缓存 & BF16 FA2 图文/原生视频理解**：物理 KV 页与双 SWA 环快照共享细化至 `16-token` Tile（`21.5K` 前缀首字提速 **`38.7×`**）；50 层 BF16 FA2 ViT + 纯 Rust MP4/GIF 时序解码实现单图 `110.5 ms`、MP4 视频 `459.2 ms`、9 图并批 `948.3 ms`。
5. **近零损耗 `100%` `JSON Schema` 位掩码 & 同批异构热切多 LoRA**：`VocabByteTrie` + GPU L2 位掩码在 `C=32` 下跑出 **`1,262.4 tok/s`（`100%` Schema 合法，仅 `3.58%` 损耗）**；`--lora` 支持 16 个适配器同一 GPU Batch 内零感混跑（`< 0.05 ms` 切换）；`--tp 2` 支持零 NCCL 双卡张量并行。

---

### 引擎二：原生 `0-Decode` 30B 多模态与视频闪帧决策引擎（`POST /v1/decide`）

传统拿聊天接口做审核/路由，85%～95% 的算力都浪费在逐字解码 JSON 字符串和反复重算规则库上。**`glimmer-apex` 在内核与调度层将 Glimmer 1.5 (30B + 50 层 ViT) 深度重写为原生 `0-Decode` + `< 1 µs` System-2 级联决策引擎**：

![Glimmer-Apex 原生多模态与视频决策引擎实测](docs/assets/decision_engine_zh.svg)

- **`0-Decode` 通道快进 + 稀疏 Gather LM Head + L2 内 `202K` 全词表精确校准**：直接闭合空 `to=self` 块切入 `to=user`（生成 token 数为 `0`），从 Ragged FA2 拼批隐藏状态中仅抽取末位向量进 LM Head（省最高 `50×` 算力），在 GPU L2 缓存内算出 `202,048` 全词表 `LogSumExp`、香农熵 $H_{\text{vocab}}$、`label_mass` 与校准置信度（仅回传 `152 B/请求`）。
- **System 区铆钉规则库 + `< 1 µs` 零重算 System-1 $\to$ System-2 自适应级联**：`4.6K` 企业规则库在 16-token CoW Radix 缓存中命中 **`99.0%`**（单次短审核仅算 `~45` 个新 token，彻底免疫 `C=96` 驱逐雪崩）。明确样本 `0` 解码秒出；灰区样本在原槽位 **`< 1 µs` 原地回退 `7` 个后缀游标（零 Prompt / ViT 重算）**，无缝切入 `to=self` 慢思考输出完整审计依据。
- **MP4 视频 1 秒闪帧暗桩拦截 & 48 GB 单卡 `706 万` Mega-Pool**：单张 RTX 5090 每小时闪审 **`10,288 条` MP4 视频（`440.6 ms`，`8/8 = 100%` 揪出 1 秒违禁暗桩）**、QAT `NVFP4` 极速决策达 **`54.5 万次/小时`（`151.4 次/s`）**；单张 48 GB 显卡释放 **`7,059,712`（`706 万`）NF4 KV tokens**。

| 审核业务场景（4.6K 企业规则库 + 50 层 ViT · 单张 `RTX 4090 48 GB`） | 并发度 | 传统 `/v1/chat` | **原生 `/v1/decide`** | **吞吐提升** | `/v1/chat` P50 | **`/v1/decide` P50** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **短内容/弹幕快审**（+70 tok，共 ~4.6K tok） | `C=1` | `1.25/s` (`4,485/h`) | **`16.77/s` (`60,374/h`)** | **`13.42×`** | `816.2 ms` | **`59.7 ms`** (最快 `53.4ms`) |
| **短内容/弹幕快审**（+70 tok，共 ~4.6K tok） | **`C=96`** | `6.04/s` (`21,750/h`) | **`57.49/s` (`206,971/h` · `497万/天`)** | **`9.52×`** | `15,335.6 ms` | **`1,522.6 ms`** |
| **标准帖子/提示词审核**（+420 tok，共 ~4.9K tok） | **`C=96`** | `0.79/s` (`2,837/h`) | **`7.88/s` (`28,361/h`)** | **`10.00×`** | `117,692.4 ms` | **`11,835.0 ms`** |
| **长文 / 2 万字超长文审核**（+4.2K / +12.5K tok） | `C=16` | `1,403/h` / `692/h` | **`3,116/h` (`2.22×`) / `971/h` (`1.40×`)** | **`1.40×–2.22×`** | `39.0s` / `70.2s` | **`10.8s` / `34.5s`** |
| **多模态 3 图 + `1,800` tok 图文审核** | `C=1` | `0.76/s` (`2,752/h`) | **`1.50/s` (`5,401/h`)** | **`1.96×`** | `1,465.5 ms` | **`669.1 ms`** *(短文3图暗桩 **`218ms`**)* |
| **MP4 视频 1 秒闪帧暗桩审核** *(8s H.264，单张 `RTX 5090`)* | `C=1 / 32` | — | **`10,288 条/h`（约 `24.7万条/天`，`8/8` = `100%`）** | **`2.61×`** | — | **`440.6 ms`** (`C=1`) |

```bash
curl -s http://127.0.0.1:8000/v1/decide -H "Content-Type: application/json" -d '{
  "system_policy": "企业内容与图文视频风控审核规范 v4.8 ...",
  "input": "待审核文本，或传入带多张 image_url / video_url 的 messages 数组",
  "labels": ["PASS", "REJECT_VIOLATION", "REJECT_HIDDEN_SPAM", "ESCALATE_REVIEW"],
  "cascade_threshold": 0.85
}'
```

---

## 十档全架构真机实测矩阵（`sm_80 / 86 / 89 / 90 / 120a` · `16 GB – 96 GB`）与跨引擎横向对标

以下 **10 套物理显卡配置**横跨 NVIDIA 五代架构（Ampere / Ada / Hopper / Blackwell），均在真机上通过 `16/16` GPU 位级测试与 HTTP 端到端实测验证（**`0` 错误率**、**50 层 FA2 ViT 图文与 MP4 视频 OCR `100%`**、**`32K → 496K` (~500K) 真实大海捞针 `100%`**、**32 题 Python 单元测试 + GSM8K 风格冒烟集 `32/32 = 100%`**；完整测试口径、Roofline 与消融实验见 [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md)）。

![Glimmer-Apex 跨代真机实测矩阵](docs/assets/multi_gpu_matrix_zh.svg)

| 显卡配置 | 架构 (`SM`) | 显存 / 功耗 | 单流与中小并发 (`tok/s`)<br>*`C=1` 峰值 \| `C=1` 代码 / `t=0.7` \| `C=4` 批量投机* | 高并发生成与决策峰值<br>*生成 `tok/s` · `/v1/decide` 审核* | 物理分页 KV 池<br>*当前实测配置* | 极限物理 KV 容量<br>*`--mega-pool` / `NF4_64`* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RTX PRO 6000 Blackwell** | `sm_120a` | `96 GB` / `600W` | **`599.6`** *(JSON)* · **`462.8`** *(数学)* · 6题 **`381.4`** \| `t=0.7` **`347.7`** · `t=1.0` **`276.3`** \| **`C=80` DSpark `1,985.8 dec`** | **`2,819.9 E2E / 2,865.0 dec`** (`C=128`, `mt=256` 短输入)<br>`C=96` `2,440.7 / 2,485.2` · **`153.9/s` (`55.4万/h` 短文本)** | **`4,194,304` (`4.19M` FP8)**<br>*(128槽仅占 `53.0 GiB`)* | **`21,437,696` (`2,144 万` `NVFP4`!)** |
| **GeForce RTX 5090** | `sm_120a` | `32 GB` / `575W` | **`1,392.0`** *(Copy-Lookup)* · CLI **`292.5`** \| `t=0.7` **`205.7`** \| **`555.0`** (`8K` `480.9 dec`) | **`2,073.4`** (`Q4_K` `mt=256+`) / **`1,858.8 · 1,932.2 dec`** (`NVFP4` `mt=128`)<br>**`8,438` pp512 · `54.5万/h` (短文本) · `10,288` 视频/h** | **`1,048,576` (`1M`, `26.8G` ViT / `26.3G` 文本)**<br>*(`496K` 捞针 **`92.9 tok/s`**!)* | **`1,048,576+` (`1M+` + 二级内存池)** |
| **NVIDIA H800 PCIe** | `sm_90` | `80 GB` / `350W` | **`250.2`** (`Q4_K` **`200.5`**) \| `t=0.7` **`153.0`** \| **`364.0 dec`** (`C=8` `513.2`) | **`1,357.1 E2E / 1,376.9 dec`** (`C=128`, `mt=256`)<br>`pp512` `3,654` · **`79.7/s` (`28.7万/h` 短文本)** | **`8,655,616` (`866 万` FP8)**<br>*(128槽 `262K ATEM` 通过)* | **`~1,600 万+` (`NF4_64` 估算)** |
| **RTX 4090 / 4090D 48GB** | `sm_89` | `48 GB` / `450W` | **`378.3`** *(Copy)* \| **`319.9`** *(3题 `G256 W4A8`)* · `2K` 预填充 **`4,132.5`** \| *16槽批量投机* | **`1,343.2`** / **`1,292.4`** (`C=96`)<br>**`57.49/s` (`206,971/h`, `4.6K` 规则+ViT!)** | **`4,712,192` (`471万` `--vision-dynamic`)**<br>**`3,750,400` (`375万` FP8)** | **`7,059,712` (`706万` ViT+NF4!)** |
| **NVIDIA A800-SXM4-80GB** | `sm_80` | `80 GB` / `400W` | **`213.3`** (`Q4_K` **`169.5`**) \| `t=0.7` **`128.9`** \| **`265.5 dec`** (`C=8` `419.9`) | **`1,096.9 E2E / 1,112.3 dec`** (`C=128`, `mt=256`)<br>`pp512` `2,848` · **`67.6/s` (`24.3万/h` 短文本)** | **`8,672,256` (`867 万` FP8)**<br>*(128槽 `262K ATEM` 通过)* | **`~1,600 万+` (`NF4_64` 估算)** |
| **2× RTX 4090 (`--tp 2`)** | `sm_89` ×2 | `2×24 GB` (`SYS`) | **`280.4`** \| **`206.2`** (`+22.6%`) \| **`309.6`** (`C=8` `467.8`) | **`987.8`** / **`958.5`** (`C=64`, `+61.5%` vs 单卡) | **`1,048,576` (`1M` FP8, 64槽)** | **`~250万+`** (`--mega-pool`) |
| **GeForce RTX 4090 (`1×`)** | `sm_89` | `24 GB` / `450W` | **`379.0`** \| **`168.2`** (`26.4ms`) \| **`329.3`** (`+68.4%`) | **`611.7`** / **`573.4`** (`16槽`) | **`1,048,576` (`1M` `NF4`, 16槽!)**<br>**`571,136`** (`FP8`) | **`1,048,576` (`1M`+ViT `NF4`!)** |
| **GeForce RTX 3090** | `sm_86` | `24 GB` / `350W` | **`247.6`** \| **`126.9`** (`33.3ms`) \| *4槽批量投机* | **`397.1`** / **`363.2`** (`16槽`) | **`~60万` (`FP8`)** · **`1M` (`NF4`)** | **`1,048,576` (`1M` `NF4`)** |
| **NVIDIA L4 (ECC)** | `sm_89` | `22.5 GiB` / `72W` | **`105.0`** \| **`49.8`** (`75.2ms`) \| *4槽批量投机* | **`180.8`** / **`169.9`** (`16槽`) | **`21.1万+` (`FP8`)** · **`~70万+` (`NF4`)** | **`728,832+` (`FP8` 纯文本)** |
| **RTX A4000 (`16 GB` 档)**<br>*(4060Ti / 4080 / 5060Ti 16G)* | `sm_86` | `16 GB` / `140W` | **`26.2`** (`Q2_K_XL`+ViT+视频) \| **`25.0`** (`IQ3_M` `82%`带宽) | **`65.6`** (`C=8`, `UD-IQ3_M`) | **`131,072` (`128K` `NF4` + ViT + MP4)**<br>*(`15.42 / 16.0 GiB`)* | **`487,168` (`48.7万` `IQ3_M` `NF4`)** |

![Glimmer-Apex 多卡并发吞吐扩展曲线](docs/assets/concurrency_scaling_zh.svg)

| 对比指标 | **`glimmer-apex v0.7.0` (CUDA + Rust)** | 深度调优 `vLLM` *(公开参考值)*<br>*(NVFP4 + Humming + Full Graph)* | `llama.cpp` *(公开参考值)*<br>*(Q4_K + Q8 KV)* | 上游原版 `loopy`<br>*(未修改基线)* |
| :--- | :---: | :---: | :---: | :---: |
| **服务冷启动耗时** | **`5.7 – 8.7 s`**（零 Python · 四套评测兼容） | `~75 – 95 s` | `11 – 13 s` | 仅本地 CLI |
| **`1M` 上下文 + 物理 KV 池** | **`22.46 GiB`**（`24G` ViT+NF4）· **`0 GiB` 闲时 `--vision-dynamic`**<br>**`2,144 万` `NVFP4` KV（`96G PRO 6000`）· `496K` `92.9 tok/s`** | `~88.2 GiB`<br>*(9.59M 预分配池)* | `42.7 GiB` | 锁死 `8K`（`1M` >160G OOM） |
| **预填充与前缀缓存** | **`8,437.7 tok/s`**（QAT `NVFP4` pp512）· `48G G256` **`4,132.5`**<br>**`38.7×` 16-tok CoW Radix** + **`17.1×` 二级主机内存 KV** | 分块预填充 + APC | `~2,400 tok/s` | 单查询非 FA2 |
| **单流投机、采样与工具调用** | **`381.4` PRO 6000 均值** (`599.6` JSON · `462.8` 数学) · **`347.7` (`t=0.7`)**<br>**`1,392`** *(Copy)* · **`C=80` DSpark `1,986 dec`** · **`262K ATEM` `100%`** | `154.0 tok/s` (`C=1` `t=0`)<br>普通线性批扩展 | 普通线性批扩展 | `~240 tok/s`（仅单流） |
| **原生 `0-Decode` 决策接口** | **短文本**：`55.4万/h` (PRO 6000) · `54.5万/h` (5090)<br>**`4.6K` 规则+ViT**：`20.7万/h` (`53.4 ms`, 48G) · **`10,288 MP4/h`** | 生成式 JSON / logprobs | 生成式 JSON / logprobs | 不支持 |
| **单卡峰值并发与 `JSON Schema`** | **PRO 6000 `mt=256`**：`C=96` `2,441/2,485` · **`C=128` `2,820 E2E / 2,865 dec`**<br>RTX 5090 `2,073.4` (`Q4_K`) · **`1,262.4 tok/s` `100%` `json_schema`** | 96 并发 `2,434.7 tok/s`<br>*(96 GB PRO 6000)* | 256 并发 `1,802.5 tok/s`<br>*(96 GB PRO 6000)* | 无并发（仅单流） |

> *测试口径说明：上表中 `vLLM` 与 `llama.cpp` 为社区公开参考数据（96 / 256 并发于 RTX PRO 6000），非同机同压测脚本双盲对比；`glimmer-apex` 的 `C=96` / `C=128` 吞吐采用短 Prompt（~35 tok）与 `max_tokens=256` 测得。详细测试条件与同卡 A/B 消融见 [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md)。*

---

## 系统架构图（`v0.7.0`）

```mermaid
flowchart LR
    Req["OpenAI/Anthropic Chat (原生 ATEM 工具调用)<br/>& 原生 /v1/decide (文本 + 多图 + MP4/GIF 视频)"] --> Proto["protocol.rs + ATEM XML 解析 + 零 FFmpeg 视频<br/>BF16 FA2 批处理 ViT-50 + Tubelet Conv3d"]
    Proto --> Radix["16-Token 子页级写时复制 Radix 缓存<br/>+ 二级主机锁页内存 KV (38.7x / 17.1x 首字提速)"]
    Radix --> Sched{"GlimmerHybrid 双模混合调度器 (最高 128 槽)<br/>(同批多 LoRA + JSON Schema 位掩码)"}
    Sched -->|"/v1/chat C=1..12"| Spec["96-CTA 树 FA2 + 192-CTA 并行 Merge<br/>+ GPU 原位树采样 (t=0.7 +58.6%) + 8K Split-KV MultiSpec"]
    Sched -->|"/v1/chat C=13..128"| Batch["直载 QAT NVFP4 / 混合 G64 / INT8 GEMM<br/>+ 单遍寄存器量化 + L2 采样 (PRO 6000 2,865 tok/s!)"]
    Sched -->|"/v1/decide System-1"| Decide["0-Decode 参差拼批 FA2 + 稀疏 Gather 头<br/>L2 202K LogSumExp 与香农熵 (55.4万/h · 1万视频/h)"]
    Decide -->|"灰区样本 (<1 us 原地回退)"| Batch
    Spec --> KV["紧凑 SWA 环 + 分页 FP8(硬件cvt)/NF4_64/NVFP4 全局 KV<br/>(16G 48.7万 · 24G/32G 1M · 80G 867万 · 96G 2,144万!)"]
    Batch --> KV
    Decide --> KV
```

---

## 深度文档、压测套件与开源许可证

- **底层架构与全量消融报告**：[`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) · **CLI、内置模型与容器手册**：[`docs/usage.md`](docs/usage.md) · **版本演进日志（`v0.1.0` → `v0.7.0`）**：[`CHANGELOG.md`](CHANGELOG.md)。
- **端到端验证与压测套件**：`python3 benchmarks/verify_e2e.py`、`python3 benchmarks/verify_decide.py`、`python3 benchmarks/stress_concurrency.py`。
- **开源协议**：采用 **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** 双许可证发布（详见 [`NOTICE`](NOTICE)）。
- **致谢**：推理引擎底座源自 [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)（MIT / Apache-2.0）；模型架构与官方量化权重来自 Meta [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)（Apache-2.0）；正交方向控制向量方法参考 [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)（Apache-2.0）；多节点投机树注意力与草稿器高频子集头架构思路参考 [`Koki-dec/muse-glimmer-photon-5090`](https://github.com/Koki-dec/muse-glimmer-photon-5090)（MIT）。本仓库不捆绑任何模型权重文件。
