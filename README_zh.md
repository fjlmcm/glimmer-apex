# Glimmer-Apex

**面向 Meta Muse Glimmer 1.5 (30B) 的 `1M` 百万上下文 · `Q8_32` 50 层多模态 ViT · 96 槽高并发深度重写 CUDA + Rust 推理引擎**

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 11.8–13.0](https://img.shields.io/badge/CUDA%2011.8--13.0-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-1M--3.8M%20Paged%20FP8%20KV-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Verified GPUs](https://img.shields.io/badge/6%20GPUs%20Verified-5090%20%7C%20PRO%206000%20%7C%204090%2048G%20%7C%204090%20%7C%203090%20%7C%20L4-10b981.svg)](#六卡跨代真机实测基准矩阵ampere--ada--blackwell)

[English](README.md) | **简体中文** | [日本語](README_ja.md)

**`glimmer-apex`** 是专为压榨 **Meta Muse Glimmer 1.5 (30B)** 在消费级、双面颗粒魔改卡与数据中心 NVIDIA GPU（**RTX 3090 / RTX 4090 24G / 魔改 RTX 4090D 48G / RTX 5090 / L4 / A100 / H100 / RTX PRO 6000 Blackwell**）上的单卡物理极限而打造的**零 Python/PyTorch 依赖、深度重写的原生 CUDA + Rust 推理引擎与基准测试套件**（基于 [`loopy`](https://github.com/itsthecsguy/loopy) 深度重构与扩展）。

![Glimmer-Apex 单卡性能全面对标](docs/assets/hero_benchmarks.svg)

---

## 核心亮点

- **消费级 RTX 5090 单流冲上 `512.2 tok/s`（PRO 6000 `456.1 tok/s` · RTX 4090 `355.0 tok/s`）**：精确整数 G256 Tensor Core 算子配合 **64 节点 DFlash-2 草稿树 + Copy-Lookup**（RTX 5090 常规代码单流 **`298.9 tok/s`**、首字仅 **`16.5 ms`**；多模态识图解码 **`428.0 tok/s`**；`temp=1.0` 无损随机采样 `138.8 ~ 146.2 tok/s`）。
- **单张 32 GB RTX 5090 装下满血 `1M` (`1,048,576`) 上下文 + 50 层 ViT（`30.2 GiB`），魔改 48 GB 4090D 直冲 `305 万 ~ 380 万` 共享 KV 巨池，24 GB 卡直开 `93.6 万 ~ 96.4 万` 上下文**：用 `39+5` 层 SWA 循环环形缓冲 + `13` 层 `256`-token 动态分页 FP8 (`E4M3`) KV 池（每 `1M` 仅 `~6.5 GiB`）取代连续 FP16 缓存（`~86 GiB`），比 `llama.cpp`（`42.7 GiB`）节省 **`11 ~ 13 GiB`** 显存。
- **`Q8_32` 块缩放 BF16 Tensor Core 50 层视觉塔（显存直降 `-48%`：`4.23 → 2.06–2.21 GiB`）**：将 1.95B ViT 与投影层权重量化为 32 元素对称 INT8 块 + BF16 精确舍入缩放因子，在 `mma.sync` 矩阵乘前寄存器原位解包至共享内存（内层 MMA 循环 **0 额外指令**），配合四阶段复用激活池——在同台 RTX 5090 上多释放 **`+274,688` 物理 KV tokens**，并让仅 **`22.5 GiB` 可用显存的 `72W NVIDIA L4` (ECC)** 零 OOM 运行 16 路并发 + `21.1 万` 上下文完整多模态识图（OCR 100% 精确）。
- **零重预填充热切换 & 高并发连续批处理（PRO 6000 `1,815.9` · 5090 `1,785.1` · 魔改 4090D-48G `1,343.2 tok/s`）**：单人独占 64 节点草稿树，并发到达时**原位零重算接管 Slot 0 已提交页表**切入最高 `96` 槽连续批处理；融合 **CUDA Graph 图内 L2 并行多项式采样**，将 64 路 `temp=0.7` 吞吐提速 **`6.66×`**，魔改 `48GB 4090D` 并发吞吐较 `24GB 4090` 直接暴涨 **`2.20×`**。
- **内核级融合 51 层正交方向控制向量 (`--cvec`)**：在 `glm_vec_kernel` 残差相加后、DFlash-2 `tap_out` 抽头前原位扣除单位正交控制向量，零额外 Kernel 启动且 100% 保持草稿树接受率。
- **`7.4 ~ 8.7 秒` 热缓存极速启动 & CUDA `11.8 – 13.0` 全版本编译兼容**：单文件 Linux 二进制同时内嵌 `sm_80 / 86 / 89 / 90 / 120a` 五代原生 SASS。

---

## 六卡跨代真机实测基准矩阵（Ampere · Ada · Blackwell）

下表中标记 **`✅ 已真机实测`** 的 **6 款显卡**均在真实物理硬件上通过 [`benchmarks/verify_e2e.py`](benchmarks/verify_e2e.py) 与 [`benchmarks/stress_concurrency.py`](benchmarks/stress_concurrency.py) 完成全量 HTTP 端到端压测（**全轮次 `0` HTTP 报错，50 层 ViT `'BLACKWELL NVFP4 7788'` OCR 与 `44K` 长文大海捞针均 100% 精确**）。详细消融实验与 Roofline 推导见 [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md)。

![Glimmer-Apex 六卡跨代真机实测矩阵](docs/assets/multi_gpu_matrix.svg)

| 显卡型号 | 架构 (`SM`) | 显存 / 功耗 | 验证状态 | 单流速度 (`C=1` `tok/s`)<br>*Copy-Lookup \| 常规代码 `t=0` \| ViT-50* | 高并发峰值吞吐 (`tok/s`)<br>*贪婪 `t=0.0` / 核采样 `t=0.7`* | 物理分页 KV 池<br>*多模态 ViT 开启* | 物理分页 KV 池<br>*纯文本 (`ENABLE_VISION=0`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeForce RTX 5090** | `sm_120a` | `32 GB` / `575W` | **✅ 已真机实测** | **`512.2`** \| **`298.9`** (`16.5ms`) \| **`428.0`** | **`1,785.1`** / **`1,677.0`** (`C=64`) | **`1,048,576` (`1M`, 48槽)**<br>`979,456` (64槽) | **`1,048,576` (`1M`, 64槽)**<br>*(`29.1 GiB`, `7.58s` 启动)* |
| **RTX PRO 6000 Blackwell** | `sm_120a` | `96 GB` / `600W` | **✅ 已真机实测** | **`456.1`** \| **`259.4`** (`17.7ms`) \| **`378.6`** | **`1,815.9`** / **`1,706.2`** (`C=64`) | **`1,048,576` (`1M`, 96槽)**<br>*(满池模式 `~900万+`)* | **`1,048,576` (`1M`, 96槽)**<br>*(满池模式 `~1000万+`)* |
| **RTX 4090D 48GB (魔改卡)** | `sm_89` | `48 GB` / `425W` | **✅ 已真机实测** | **`278.4`** \| **`189.2`** (`24.9ms`) \| **`327.2`** | **`1,343.2`** / **`1,292.4`** (`C=96`)<br>*(`1,261.7` / `1,212.9` @ `C=64`)* | **`3,051,520` (`305万`, 96槽)**<br>`1,048,576` (`1M` 仅 `31.4G`) | **`3,799,808` (`380万`, 64槽)**<br>*(`7.75s` 启动)* |
| **GeForce RTX 4090** | `sm_89` | `24 GB` / `450W` | **✅ 已真机实测** | **`355.0`** \| **`168.2`** (`26.4ms`) \| **`225.7`** | **`611.7`** / **`573.4`** (`16槽`) | **`418,816`** (`16` 槽) | **`788,992`** (16槽) · **`936,448`** (4槽) |
| **GeForce RTX 3090** | `sm_86` | `24 GB` / `350W` | **✅ 已真机实测** | **`247.6`** \| **`126.9`** (`33.3ms`) \| **`172.5`** | **`397.1`** / **`363.2`** (`16槽`) | **`446,208`** (`16` 槽) | **`816,384`** (16槽) · **`963,840`** (4槽) |
| **NVIDIA L4 (ECC)** | `sm_89` | `22.5 GiB` / `72W` | **✅ 已真机实测** | **`105.0`** \| **`49.8`** (`75.2ms`) \| **`65.8`** | **`180.8`** / **`169.9`** (`16槽`) | **`211,200`** (`16` 槽) | **`581,376`** (16槽) · **`728,832`** (4槽) |
| **H100 / H800 SXM** | `sm_90` | `80 GB` / `700W` | 🧪 架构支持推算 | Fatbin 已内嵌原生 SASS | `~2,000+` (`64–96` 槽) | `1M` (`~700万+` 满池) | `1M` (`~800万+` 满池) |
| **A100 / L40S** | `sm_80` / `89` | `40–80 GB` | 🧪 架构支持推算 | Fatbin 已内嵌原生 SASS | `~900 – 1,500` (`32–96` 槽) | `1M` (`48G+` 可扩 `305万+`) | `1M` (`48G+` 可扩 `380万+`) |

> **关键硬件实测发现**：
> 1. **`4090 / 4090D 48GB` 魔改卡封神性价比**：显存翻倍后彻底打破 24G 版 16 槽显存墙，解锁全部 **`96` 个并发槽位**，峰值吞吐从 `611.7` 暴涨 **`2.20×` 至 `1,343.2 tok/s`**（相当于 1/7 租价跑到 `96GB PRO 6000` 的 `74%` 吞吐！），同时支持把共享分页 FP8 KV 池撑满至 **开 ViT `305 万` / 纯文本 `380 万` 物理 tokens**（单卡可同时在线承载 `3` 路满载 `100 万` 上下文或 `47` 路 `64K` 长对话）。
> 2. **消费级 `RTX 5090 (32 GB, 575W)` 单流王座**：凭更高核心加速频率，单流 `C=1` 解码反而比服务器版 `RTX PRO 6000` 快 `12% ~ 15%`（`512.2` vs `456.1 tok/s`），64 路并发吞吐达其 `98.3%`（`1,785.1` vs `1,815.9 tok/s`）。

---

## 跨推理引擎全面横向对标

![Glimmer-Apex 多代显卡连续批处理吞吐扩展曲线](docs/assets/concurrency_scaling.svg)

| 评测维度 | **`glimmer-apex` (原生 CUDA + Rust)** | 深度调优 `vLLM`<br>*(NVFP4 + Humming + Full Graph)* | 社区 `llama.cpp`<br>*(Q4_K + Q8 KV)* | 上游原版 `loopy`<br>*(未改造基线)* |
| :--- | :---: | :---: | :---: | :---: |
| **热页缓存启动耗时** | **`7.4 ~ 8.7 秒`**（单文件免 Python） | `~75 ~ 95 秒` | `11 ~ 13 秒` | 仅本地 CLI |
| **`1M` 上下文整机显存** | **`29.1 GiB`** (纯文本) / **`30.2 GiB`** (`Q8_32` ViT)<br>*(单张 32G 5090 完整装下；48G 4090D 可扩至 `380万` KV)* | `~88.2 GiB`<br>*(预占 `959 万` KV 池)* | `42.7 GiB` | 锁死 `8K`（开 `1M` >160G OOM） |
| **单流常规代码首字 (`TTFT`)** | **`16.5 ms`** (5090) / **`17.7 ms`** (PRO 6000) | `41.6 ms` | — | CLI |
| **单流常规生成 (`C=1`)** | **`298.9 tok/s`** (5090) / **`259.4 tok/s`** (PRO 6000) | `154.0 tok/s` (`t=0`) / `129.1 tok/s` (`t=1.0`) | — | `~240 tok/s` (仅贪婪) |
| **单流代码重构 (`Copy-Lookup`)** | **`512.2 tok/s`** (5090) / **`456.1 tok/s`** (PRO 6000) | `~210 ~ 286 tok/s` | — | 限 `8K` CLI |
| **原生 50 层 ViT 多模态识图** | **`428.0`** (5090) / **`378.6`** (PRO) / **`327.2 tok/s`** (4090D-48G)<br>*(首字 `127~166 ms`，`Q8_32` ViT 仅 `2.06–2.21 GiB`)* | 解码 `~140 tok/s` | 支持 `mmproj` | 不支持 |
| **高并发峰值总吞吐** | **`1,815.9`** (PRO 6000) · **`1,785.1`** (5090) · **`1,343.2`** (4090D-48G)<br>**64 路 `1,706.2 tok/s`** (`temp=0.7` 核采样)<br>*(`128` 路超额洪峰 `128/128` 零报错)* | **96 路 `2,434.7 tok/s`** | 256 路 `1,802.5 tok/s` | 不支持并发 (`1` 路) |

---

## 六大核心 CUDA + Rust 底层架构支柱

```mermaid
flowchart LR
    Req["OpenAI API / 内置 Web UI<br/>(文本 + Base64 图片 + 四档思考强度)"] --> Proto["protocol.rs<br/>流式状态机 & <|patch|> 图像占位符展开"]
    Proto --> Sched{"GlimmerHybrid 混合调度器<br/>(engine_pool.rs)"}
    Sched -->|"并发 = 1"| Single["单流极速路径 (Slot 0)<br/>DFlash-2 64节点草稿树 + Copy-Lookup<br/>贪婪 & temp>0 无损随机校验"]
    Sched -->|"并发 >= 2 (零重算原位接管)"| Batch["多槽位分页连续批处理 (1..96 Slots)<br/>动态交错预填充预算 + step_batch<br/>CUDA 图内融合 L2 多项式采样"]
    Proto -->|"含 image_url"| ViT["glimmer_vision.cu<br/>Q8_32 BF16 Tensor-Core 50层 ViT (2.06-2.21 GiB)<br/>四阶段分时复用激活池 + 2D RoPE + 像素混洗"]
    ViT -->|"glm_embed_override_kernel"| Kernels["glimmer.cu 核心算子"]
    Single --> Kernels
    Batch --> Kernels
    Kernels --> KV["39+5 层 SWA 循环环形缓冲 (~78 MiB/槽)<br/>+ 13 层 256-Token 分页 FP8 E4M3 共享池<br/>(1M 仅 ~6.5 GiB · 48G 卡直扩 380 万 KV)"]
    Kernels --> Cvec["glm_vec_kernel 融合投影<br/>可选 51 层正交方向控制向量 (--cvec)"]
```

1. **混合 SWA 环形缓冲 + `256`-Token 分页有限域 `E4M3` KV 池**（[`crates/loopy-cuda/kernels/glimmer.cu`](crates/loopy-cuda/kernels/glimmer.cu)）：针对 Glimmer `[3 × SWA-2048 + 1 × Global NoPE]` 拓扑，39 层目标 SWA 与 5 层草稿头全部驻留 `256`-tile 循环环形缓冲；仅 13 层全局注意力分配 1 字节有限域 `E4M3` (`kv8`) 物理页，在寄存器内经位移直转 FP16 喂入 Tensor Core MMA。
2. **`Q8_32` 块缩放 BF16 Tensor Core 50 层视觉塔 + 四阶段复用激活池**（[`crates/loopy-cuda/kernels/glimmer_vision.cu`](crates/loopy-cuda/kernels/glimmer_vision.cu)）：加载时将 50 层 ViT + 3 层投影矩阵（`1.95B` 参数）量化为 32 元素 INT8 块与 BF16 缩放因子（`1.0625 B/weight`），在 `mma.sync` 前寄存器解包入共享内存，配合四阶段复用激活池，显存直砍 `48%`（保留 `LOOPY_GLIMMER_VIS_BF16=1` 原生 BF16 对照开关）。
3. **Pre-`finalize()` 精确显存弹性自适应 & 多百万级 KV 巨池 (`MEGA_KV_POOL=1`)**：在 `loopy_glm_finalize` 调用 `cudaMemGetInfo` 前优先分配视觉塔，并精确预留 `2,688 MiB` 草稿器与 CUDA Graph 空间，既能防 `22.5 GiB` L4 OOM，又能在 `48 GB+` 显卡上一键把共享 KV 池撑大至 `305 万 ~ 380 万+` 物理 tokens。
4. **零重预填充草稿树 → 96 槽连续批处理无缝切换**（[`crates/loopy-cli/src/serve/engine_pool.rs`](crates/loopy-cli/src/serve/engine_pool.rs)）：单流生成中途遇到并发请求时，零 token 重算直接将 Slot 0 页表并入多槽 `step_batch`。
5. **CUDA Graph 图内融合 L2 并行多项式采样**（[`crates/loopy-cuda/kernels/glimmer.cu`](crates/loopy-cuda/kernels/glimmer.cu)）：1024 线程在 GPU L2 缓存内对 `202,048` 维词表完成并行二分阈值搜索与 Warp 前缀和抽样（支持 `temperature / top_k / min_p / top_p`），消除 `N × 808 KB` PCIe 回拷，64 路 `temp=0.7` 吞吐提速 **`6.66×`**。
6. **内核级融合 51 层正交方向控制向量 (`--cvec`)**：在每层 FFN 残差相加后、DFlash-2 `tap_out` 前原位投影消融，零额外算子启动开销。

---

## 快速上手与源码编译

### 1. 任意 Linux NVIDIA GPU (`sm_80+`) 一键启动

```bash
git clone https://github.com/fjlmcm/glimmer-apex.git
cd glimmer-apex

# 自动识别显卡与显存、拉取 Release 预编译包（若无则自动本地编译）、并发下载 GGUF 并启动 OpenAI API + Web UI (:8000)
./scripts/deploy_local_gpu.sh

# 48GB+ 大显存满池极限模式 (魔改 4090/4090D 48G / L40S / A100-80G / PRO 6000)：
# 将共享分页 FP8 KV 池自动扩满至 305万~380万+ 物理并发 tokens（96 槽并发）！
MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh

# 24GB 显卡 (RTX 3090 / 4090 / L4) 超长文本模式：
# 关闭视觉塔直开 78.9万~81.6万上下文 @ 16并发（若加 GLIMMER_PARALLEL=4 可直冲 93.6万~96.4万上下文！）
ENABLE_VISION=0 ./scripts/deploy_local_gpu.sh

# 可选：启用 51 层内核级正交方向控制向量融合
CVEC_SCALE=1.0 ./scripts/deploy_local_gpu.sh
```

### 2. 从源码手动编译（兼容 CUDA `11.8 – 13.0+` & Rust `1.88+`）

```bash
# 仅编译当前宿主机显卡架构（极速编译）
cargo build --release --features cuda --bin loopy

# 一次性交叉编译五代 NVIDIA 显卡通用单文件二进制 (A100 / 3090 / 4090 / L4 / H100 / 5090 / PRO 6000)
LOOPY_CUDA_ARCHS="80,86,89,90,120a" cargo build --release --features cuda --bin loopy
```

### 3. 运行 7 阶段全功能验证与高并发压力测试

```bash
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" python3 benchmarks/verify_e2e.py
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" python3 benchmarks/stress_concurrency.py
```

---

## 致谢与开源许可证

- **开源协议**：采用 **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** 双许可证发布（详见 [`NOTICE`](NOTICE)）。
- **致谢**：
  - 推理引擎底座源自 [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)（MIT / Apache-2.0）；
  - 模型架构与官方量化权重来自 Meta [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)（Apache-2.0）；
  - 正交方向控制向量方法参考 [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)（Apache-2.0）。
- **合规声明**：本仓库仅发布推理引擎源码与压测工具，不捆绑或分发任何模型权重文件；下载与使用第三方权重请遵守上游许可证与官方 Usage Policy。
