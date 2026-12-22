# Glimmer-Apex (`v0.3.0`)

**同一个深度重写 CUDA + Rust 引擎，面向 Meta Muse Glimmer 1.5 (30B) 的两大极致武器：单卡 24G/32G 满血 `1M` 上下文与 `6,395 tok/s` `NVFP4` 通用生成（`POST /v1/chat/completions`） + 单卡每小时 `206,971` 次（`53 ms`）原生多模态决策引擎（`POST /v1/decide`）**

[![Release](https://img.shields.io/badge/Release-v0.3.0-f59e0b.svg)](CHANGELOG.md)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 11.8–13.0](https://img.shields.io/badge/CUDA%2011.8--13.0-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-24G%2F32G%201M%20%C2%B7%2048G%207.06M-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Decision Engine](https://img.shields.io/badge/Decision%20Engine-206%2C971%2Fh%20%C2%B7%2053.4ms%200--Decode-10b981.svg)](#场景二原生-30b-多模态决策引擎post-v1decide--v030-重磅新增)

[English](README.md) | **简体中文** | [日本語](README_ja.md)

**`glimmer-apex`** 是专为压榨 **Meta Muse Glimmer 1.5 (30B)** 在消费级单卡/双卡、双面颗粒魔改卡与数据中心 NVIDIA GPU（**RTX 3090 / RTX 4090 24G / 2× RTX 4090 TP=2 / 魔改 RTX 4090 & 4090D 48G / RTX 5090 / L4 / A100 / H100 / RTX PRO 6000 Blackwell**）上的物理极限而打造的**零 Python/PyTorch 依赖、深度重写的原生 CUDA + Rust 推理与决策引擎**（基于 [`loopy`](https://github.com/itsthecsguy/loopy) 深度重构与扩展）。

### 同一个程序，清晰划分两大使用场景（也支持同进程二合一混跑）

| 运行场景与接口 | 适用业务 | 核心实测能力 | 一键启动命令 |
| :--- | :--- | :--- | :--- |
| **1. 通用生成与混合闭环模式** *(默认)*<br>`POST /v1/chat/completions` + `POST /v1/decide` | 日常对话、写代码、**提示词改写**、长文档问答，以及**同进程“先毫秒级过审、合规再改写”或灰区 System-2 慢思考级联** | 单张 24G/32G 满血 `1M` 上下文 · `6,395 tok/s` `NVFP4` 预填充 · `2,073 tok/s` 批处理 · `4.19×` 多槽投机 · 9 图 `<1s` 识图 | `./scripts/deploy_local_gpu.sh` |
| **2. 专职极限决策模式** *(`v0.3.0` 新增)*<br>`POST /v1/decide` (`--spec off --mega-pool`) | 海量高并发 **多模态图文审核、黑产风控拦截、Agent 意图路由、RAG 相关性重排打分** | 单张 4090 48G **`206,971 次/小时`（约 `497 万次/天`）** · 单次 **`53.4 ms`（快 `15.3×`）** · 3 图抓隐藏黑产横幅 **`218 ms`** · 单卡 **`706 万` 物理 KV tokens** | `DECISION_MODE=1 ./scripts/deploy_local_gpu.sh` |

---

## 场景一：通用生成与提示词改写（`POST /v1/chat/completions`）

![Glimmer-Apex 通用生成与多槽投机性能对标](docs/assets/hero_benchmarks.svg)

1. **Blackwell `sm_120a` 原生硬件 `NVFP4` Tensor Core (`mxf4nvf4`, `1,676 TFLOPS`) & 单张 5090 冲破 `2,073.4 tok/s`**：单张 **32 GB RTX 5090** 预填充飙至 **`6,394.9 tok/s`**（`pp512`），**64 路连续批处理达 `2,073.4 tok/s`（`temp=0.7` 达 `1,869.4 tok/s`）**，且 **64 槽 + 50 层 ViT + 16 槽草稿器 + 满血 `1,048,576` (`1M`) FP8 KV** 仅占 **`29.26 GiB` 引擎显存**！
2. **多槽位批量投机解码（`C = 2 .. 16`，提速高达 `4.19×`）**：最多 16 路并发槽位单次合并草稿 + 单次目标树校验（RTX 5090 代码生成 `C=2` `390.2 tok/s` `2.57×`、`C=4` `555.0 tok/s` `1.89×`；代码重构 `C=4` **`926.8 tok/s`**、`C=8` **`1,041.7 tok/s`**）。
3. **单张 `24 GB RTX 4090` 同时开 50 层 ViT + `16` 并发 + 满血 `1,048,576` (`1M`) 上下文（`--kv-bits 4`）**：非 2 幂紧凑 SWA 环形缓冲（`-38%` 显存）+ 激活池复用 + **`NF4_64` 4-bit 分页全局 KV**，以 **`22.46 GiB`** 完整装满 `1M` 上下文 + 50 层 ViT + 16 并发槽。
4. **16-Token 子页级 Copy-on-Write Radix Prefix Cache（长文首字提速 `38.7×`）**：写时复制物理 KV 页共享细化至 **`16-token` 物理 Tile**（`21.5K` 共享前缀首字 `5,606.9 ms → 144.9 ms`，生成与决策接口通用受益）。
5. **多查询因果 FlashAttention-2 预填充 & 9 图 `<1 秒` Batch ViT**：长文 KV 显存带宽读取直降 `8× ~ 16×`，**单请求 `9` 张图 + `1.6K` 文本首字延迟压进 `948.3 ms`**（`0` 额外显存）。
6. **零 NCCL 事件驱动 CUDA `TP = 2` 多卡张量并行（`--tp 2`）**：`2× RTX 4090 (2×24G)` 跨 NUMA PCIe 解锁 64 槽 + 满血 `1M` FP8 KV，单流代码 **`206.2 tok/s` (`+22.6%`)**、64 并发 **`987.8 tok/s` (`+61.5%`)**。

---

## 场景二：原生 30B 多模态决策引擎（`POST /v1/decide` · `v0.3.0` 重磅新增）

传统做法拿聊天接口做审核/分类，85%~95% 的算力都浪费在逐字解码 JSON 字符串和反复重算规则提示词上。**`v0.3.0` 在 CUDA 内核与调度层将 Glimmer 1.5 (30B + 50 层 ViT) 深度重写为原生 `0-Decode` + `1 微秒` 慢思考级联决策引擎**：

![Glimmer-Apex v0.3.0 单张 RTX 4090 48G 原生决策引擎实测](docs/assets/decision_engine.svg)

### 六刀底层决策架构手术
- **`0-Decode` 通道快进 + 正交 `A..P` 单 Token 码本**：直接闭合 Glimmer 空 `to=self` 思考块切入 `to=user`，将 `2..=16` 个自定义业务标签映射为无前缀歧义的单 Token 码本，**把 95~128 步 JSON 自回归解码彻底降为 `0` 步**。
- **稀疏末位 Gather LM Head + L2 缓存内 202K 全词表精确校准**：从拼批的 `512` 个隐藏状态中仅抽取各请求末位向量进 LM Head（减少最高 **50 倍** 算力），在 4090 的 **72 MB L2 缓存** 内一次性算出 `202,048` 全词表精确 `LogSumExp`、全词表香农熵 $H_{\text{vocab}}$、标签概率质量 `label_mass` 与校准置信度（PCIe 回传仅 `152 Bytes/请求`）。
- **Ragged Multi-Slot 参差多槽位拼批 FlashAttention-2**：最多 `96` 路不同长度用户后缀贪心装箱进单次 `GlmFa2Tile` Tensor Core FlashAttention-2 内核（KV 访存直降 `16 倍`）。
- **System 区铆钉码本 + 16-Token 子页级 CoW Radix 缓存**：`4,589` token 的企业规则库 + 分类量表零拷贝命中 **`4,544` token（99.0% 命中率）**，单次短审核仅需计算 **`45` 个新增 token**，且彻底免疫 `C=96` 高并发前缀驱逐雪崩！
- **`1 微秒` 零重算 System-1 $\to$ System-2 自适应级联**：95%+ 明确样本毫秒级 `0-Decode` 裁决；低置信度或高熵灰区样本在原 KV 槽位上 `<1 µs` 原地回退 `7` 个后缀游标（**零 Prompt 重算、零 ViT 重算**），无缝切入 `to=self` 慢思考通道生成完整审计依据。
- **专职 `--mega-pool` 极限池（`DECISION_MODE=1`）**：卸载草稿器显存全量灌入共享分页 KV 池，单张 **RTX 4090 48G**（吃满 `47.6 / 49.1 GiB`、峰值功耗 `416.6 W`）同时开启 **96 路并发 + 50 层 ViT**，物理 KV 容量高达 **`7,059,712`（706 万 NF4 tokens）** 或 **`3,750,400`（375 万 FP8 tokens）**，9 项图文暗桩与灰区测试 **`100%` 全中**。

### 单张 RTX 4090 48G 同机前后实测对标：`Before (/v1/chat JSON)` vs `After (/v1/decide)`

| 审核业务场景（均挂载 4.6K 企业规则库 + 50 层 ViT） | 并发度 | 改造前 `/v1/chat` | **改造后 `/v1/decide` (`v0.3.0`)** | **吞吐倍数** | 改造前 P50 | **改造后 P50** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **短内容/弹幕/快审**（+70 tok，共 ~4.6K tok） | `C=1` | `1.25 次/s` (`4,485/h`) | **`16.77 次/s` (`60,374/h`)** | **`13.42×`** | `816.2 ms` | **`59.7 ms`** (最快 `53.4ms`, **`15.3×`**) |
| **短内容/弹幕/快审**（+70 tok，共 ~4.6K tok） | `C=32` | `4.48 次/s` (`16,126/h`) | **`53.53 次/s` (`192,704/h`)** | **`11.95×`** | `6,936.5 ms` | **`486.4 ms`** (**`14.3×`**) |
| **短内容/弹幕/快审**（+70 tok，共 ~4.6K tok） | **`C=96`** | `6.04 次/s` (`21,750/h`) | **`57.49 次/s` (`206,971/h` · `497万/天`)** | **`9.52×`** | `15,335.6 ms` | **`1,522.6 ms`** (**`10.1×`**) |
| **标准帖子/提示词审核**（+420 tok，共 ~4.9K tok） | `C=1` | `1.11 次/s` (`4,005/h`) | **`7.45 次/s` (`26,826/h`)** | **`6.70×`** | `1,008.7 ms` | **`136.3 ms`** (**`7.4×`**) |
| **标准帖子/提示词审核**（+420 tok，共 ~4.9K tok） | **`C=96`** | `0.79 次/s` (`2,837/h`) | **`7.88 次/s` (`28,361/h`)** | **`10.00×`** | `117,692.4 ms` | **`11,835.0 ms`** (**`9.9×`**) |
| **长文审核**（+4,200 tok，共 ~8.5K tok） | `C=16` | `0.39 次/s` (`1,403/h`) | **`0.87 次/s` (`3,116/h`)** | **`2.22×`** | `38,994.6 ms` | **`10,766.0 ms`** (**`3.6×`**) |
| **超长文审核**（约 2 万字 / 共 16.7K tok） | `C=16` | `0.19 次/s` (`692/h`) | **`0.27 次/s` (`971/h`)** | **`1.40×`** | `70,174.2 ms` | **`34,532.5 ms`** (**`2.0×`**) |
| **多模态 3 图 + 1,800 tok 图文审核**（共 6.4K tok） | `C=1` | `0.76 次/s` (`2,752/h`) | **`1.50 次/s` (`5,401/h`)** | **`1.96×`** | `1,465.5 ms` | **`669.1 ms`** *(短文3图暗桩 **`218ms`**)* |
| **多模态 9 图 + 3,600 tok 重度图文审核**（共 8.4K tok） | `C=1` | `0.47 次/s` (`1,706/h`) | **`0.68 次/s` (`2,453/h`)** | **`1.44×`** | `2,170.6 ms` | **`1,467.3 ms`** |
| **双系统自适应级联**（`cascade_threshold=0.88`） | `C=64` | — | **`8.98 次/s` (`32,316/h` · 等效 `43.9K tok/s`)** | — | — | **`6,299.8 ms`** |

```bash
# POST /v1/decide 调用示例（支持纯文本或 1..9+ 张 base64 多图 messages，以及可选灰区级联阈值）：
curl -s http://127.0.0.1:8000/v1/decide -H "Content-Type: application/json" -d '{
  "system_policy": "企业内容与图文风控审核规范 v4.8 ...",
  "input": "待审核的帖子正文，或传入带多张 image_url 的 messages 数组",
  "labels": ["PASS", "REJECT_VIOLATION", "REJECT_HIDDEN_SPAM", "ESCALATE_REVIEW"],
  "cascade_threshold": 0.85
}'
```

---

## 七档跨代真机实测基准矩阵（Ampere · Ada · Blackwell）

完整消融实验与 Roofline 推导见 [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md)。

![Glimmer-Apex 七档跨代真机实测矩阵](docs/assets/multi_gpu_matrix.svg)

| 显卡配置 | 架构 (`SM`) | 显存 / 功耗 | 验证状态 | 单流与中小并发 (`tok/s`)<br>*`C=1` 重构 \| `C=1` 代码 \| `C=4` 批量投机* | 高并发峰值吞吐<br>*生成 `tok/s` · `/v1/decide` 审核* | 物理分页 KV 池<br>*多模态 ViT-50 开启* | 极限物理 KV 容量<br>*`--mega-pool` / `NF4_64`* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeForce RTX 5090** | `sm_120a` | `32 GB` / `575W` | **✅ 已真机实测** | **`512.2`** \| **`298.9`** (`16.5ms`) \| **`555.0`** (重构 **`926.8`**) | **`2,073.4`** / **`1,869.4`** (`C=64`)<br>*(`NVFP4` pp512 达 `6,394.9`)* | **`1,048,576` (`1M`, 64槽!)**<br>*(`29.26 GiB` / `30.2G`)* | **`1,048,576+` (`1M+`, 64槽)** |
| **RTX PRO 6000 Blackwell** | `sm_120a` | `96 GB` / `600W` | **✅ 已真机实测** | **`456.1`** \| **`259.4`** (`17.7ms`) \| *16槽批量投机* | **`1,815.9`** / **`1,706.2`** (`v0.1` 基线)<br>*(v0.3 支持 `NVFP4`+`/v1/decide`)* | **`1,048,576` (`1M`, 96槽)** | **`~1000万 – 1800万+`** |
| **RTX 4090 / 4090D 48GB** | `sm_89` | `48 GB` / `450W` | **✅ 已真机实测** | **`278.4`** \| **`189.2`** (`24.9ms`) \| *16槽批量投机* | **`1,343.2`** / **`1,292.4`** (`C=96`)<br>**`57.49 次/s` (`206,971 次/h`!)** | **`3,399,424` (`340万` 混跑)**<br>**`3,750,400` (`375万` FP8)** | **`7,059,712` (`706万` ViT+NF4!)** |
| **2× RTX 4090 (`--tp 2`)** | `sm_89` ×2 | `2×24 GB` (`SYS`) | **✅ 已真机实测** | **`280.4`** \| **`206.2`** (`+22.6%`) \| **`309.6`** (`C=8` `467.8`) | **`987.8`** / **`958.5`** (`C=64`) | **`1,048,576` (`1M` FP8, 64槽)** | **`~250万+`** (`--mega-pool`) |
| **GeForce RTX 4090 (`1×`)** | `sm_89` | `24 GB` / `450W` | **✅ 已真机实测** | **`379.0`** \| **`168.2`** (`26.4ms`) \| **`329.3`** (`+68.4%`) | **`611.7`** / **`573.4`** (`16槽`) | **`1,048,576` (`1M` `NF4`, 16槽!)**<br>**`571,136`** (`FP8`, `+36.4%`) | **`1,048,576` (`1M`+ViT `NF4`!)** |
| **GeForce RTX 3090** | `sm_86` | `24 GB` / `350W` | **✅ 已真机实测** | **`247.6`** \| **`126.9`** (`33.3ms`) \| *4槽批量投机* | **`397.1`** / **`363.2`** (`16槽`) | **`~60万` (`FP8`)** · **`1M` (`NF4`)** | **`1,048,576` (`1M` `NF4`)** |
| **NVIDIA L4 (ECC)** | `sm_89` | `22.5 GiB` / `72W` | **✅ 已真机实测** | **`105.0`** \| **`49.8`** (`75.2ms`) \| *4槽批量投机* | **`180.8`** / **`169.9`** (`16槽`) | **`21.1万+` (`FP8`)** · **`~70万+` (`NF4`)** | **`728,832+` (`FP8` 纯文本)** |

---

## 我该选哪张显卡与哪种模式？（零门槛大白话选卡指南）

| 你的实际使用场景 | 最推荐的显卡 | 推荐模式与大白话原因 | 一键启动命令 |
| :--- | :--- | :--- | :--- |
| **个人主力 / 1～15 人小团队日常聊天写代码**<br>*发多图问答、读整个代码库或长书稿，追求“秒回”丝滑体感* | **`RTX 5090 (32 GB)`** | **通用生成模式（默认）**：全场综合体验第一。单人提问几乎零等待，十几人同时发图提问也飞快，默认自带百万上下文超长记忆。 | `./scripts/deploy_local_gpu.sh` |
| **专职海量内容/图文审核与风控网关**<br>*按长篇企业审核规范，全天候高并发筛查帖子、评论、商品图或提示词* | **`48 GB 大显存显卡`**<br>*(`48G 版 RTX 4090 / 4090D`、`L40S`、`RTX 6000 Ada`)* | **专职极限决策模式（`/v1/decide`）**：单卡一天最高可审近 **500 万条**短内容（单次仅 `53 ms`），3 张图抓隐藏黑产水印仅 `218 ms`，同时装下 **706 万 tokens** 超大内存池。 | `DECISION_MODE=1 ./scripts/deploy_local_gpu.sh`<br>*(706万池加 `KV_BITS=4`)* |
| **“先审核拦截、合规再改写”二合一流水线**<br>*20～80 路并发，单次 2千～2万字 + 3～9 张图* | **`48 GB 大显存显卡`** | **双模混合大池模式**：**同一个进程**里先调 `/v1/decide` 毫秒级初审，合规流量直接调同进程的 `/v1/chat/completions` 改写，共享 `340 万` KV 池，不用占两份模型显存。 | `MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh` |
| **手头是常见的单张 `24 GB` 显卡**<br>*个人电脑 / 3～5 人工作室日常聊天、编程、识图与读长文档* | **单张 `RTX 4090 (24 GB)` 或 `RTX 3090 (24 GB)`** | **通用生成模式**：不用换硬件就完全够用；需要读超长文档时加一个 `KV_BITS=4` 开关，单张 24 GB 卡直接解锁满血百万上下文 + 识图。 | 日常：`./scripts/deploy_local_gpu.sh`<br>超长文：`KV_BITS=4 ./scripts/deploy_local_gpu.sh` |
| **现成双 `24 GB` 卡机器 vs 24 小时静音省电挂机** | **`2× RTX 4090 / 3090`** *(双卡)*<br>**`NVIDIA L4`** *(低功耗)* | `GLIMMER_TP=2` 把现成两张 24G 卡拼成 48G 大空间；`L4` 耗电仅如台灯，适合内网常驻轻量助手。 | 双卡：`GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh` |

---

## 快速上手与验证

```bash
git clone https://github.com/fjlmcm/glimmer-apex.git
cd glimmer-apex

# 1. 通用生成与混合闭环模式（同时开启 /v1/chat/completions 生成改写 + /v1/decide 决策与慢思考级联）：
./scripts/deploy_local_gpu.sh

# 2. 专职极限决策模式（POST /v1/decide -> 48G 卡自动扩满 375万 FP8 或 706万 NF4 物理 KV 池！）：
DECISION_MODE=1 ./scripts/deploy_local_gpu.sh
KV_BITS=4 DECISION_MODE=1 ./scripts/deploy_local_gpu.sh

# 3. 单张 24GB 显卡满血 1M (1,048,576) 多模态模式 / 双 24GB 显卡零 NCCL TP=2 模式：
KV_BITS=4 ./scripts/deploy_local_gpu.sh
GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh

# 4. 运行端到端生成、原生决策引擎与高并发压测套件：
python3 benchmarks/verify_e2e.py
python3 benchmarks/verify_decide.py
python3 benchmarks/stress_concurrency.py
```

---

## 致谢与开源许可证

- **开源协议**：采用 **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** 双许可证发布（详见 [`NOTICE`](NOTICE) 与 [`CHANGELOG.md`](CHANGELOG.md)）。
- **致谢**：推理引擎底座源自 [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)（MIT / Apache-2.0）；模型架构与官方量化权重来自 Meta [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)（Apache-2.0）；正交方向控制向量方法参考 [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)（Apache-2.0）。本仓库不捆绑任何模型权重文件。
