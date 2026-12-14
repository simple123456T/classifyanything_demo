# ClassifyAnything — 企业级高并发低延迟自定义图片分类技术方案与开发实施计划

> **文档状态**：v2.3（Phase 1 已落地并完成纯 CPU / RTX 4060 Ti 双模式实测验收）  
> **适用范围**：开放词汇自定义图片分类平台架构设计、工程研发、测试验收与生产部署

---

## 1. 背景与核心业务约束

构建一套**企业级、可落地、开箱即用**的开放词汇自定义图片分类平台（**ClassifyAnything**），严格满足以下 9 项业务与工程约束：

| 维度 | 业务与工程要求 | 架构落地锚点 |
| :--- | :--- | :--- |
| **1. 端到端 SLA** | 单张图片从调用接口开始到输出响应参数 **≤ 50 ms** | 双塔解耦 + 3KB 视觉向量缓存 + URL 快速通道 + OpenVINO INT8 / ORT-CUDA FP16 |
| **2. 硬件普惠边界** | 不超过 `RTX 4060 Ti (16 GB)`，且**原生支持纯 CPU 环境达标** | 热路径仅运行 ~86M 视觉塔（FP16 189.6 MB / INT8 ~86 MB，净显存占用 < 0.5 GB）；自动探测硬件路由最优引擎 |
| **3. 自定义类目语言** | **中文为主，英文为辅助** | 默认主推 **`google/siglip2-base-patch32-256`**（Gemma 256k 多语言词表 + 中文优先 Prompt 模板集成） |
| **4. 业务场景特征** | **开放发散，不聚焦单一垂直领域** | 超大规模 WebLI 多语言开放世界预训练 + Sigmoid 独立概率拒识 + 可选 Few-Shot 视觉原型校准 |
| **5. 类目使用模式** | **偏重先注册固定类目体系再高频调用**，候选类目 **K ≤ 100**（支持两级层级结构） | 编译为不可变原型矩阵 $W \in \mathbb{R}^{100 \times 768}$（仅 ~300 KB 常驻 L1 内存），BLAS GEMV 耗时 **~0.13 ms**；同时兼容临时传标签 |
| **6. 图片来源形态** | **URL 形式，URL 存储在本地数据库中** | 持久化 HTTP/2 连接池 + **URL 正则路由改写（本地挂载直读 / 内网 VIP / OSS 缩略图注入）** + **3KB 图像向量缓存** + 异步批量预取 |
| **7. 图片格式与分辨率** | **分辨率高低不定、格式不固定，只要是图片都要能分类** | **按二进制魔数（Magic Bytes）驱动的三级全格式解码器**（JPEG / PNG-RGBA / WebP / GIF 动图 / BMP / TIFF / ICO / HEIC / AVIF / `.pic` / 无后缀 + 极端长宽比 Letterbox 保护） |
| **8. 通信协议规划** | **Phase 1 交付 FastAPI REST API**，Phase 2 可选扩展 gRPC | 六边形整洁架构彻底隔离 Domain / Application 与 API 接入层，Phase 2 可零侵入并列新增 gRPC 层 |
| **9. 工程交付标准** | **企业级项目结构 + 交互式前端测试 Demo + 零全局环境污染** | 隔离 `.venv` 与 `.cache/`；模型统一存放于根目录 `models/`；内置 SQLite WAL 单机零依赖运行并预留 PG/Redis 适配器；配套 Docker / K8s 清单 |

---

## 2. 核心技术选型论证（有理有据）

### 2.1 技术范式对比：为何采用「双塔解耦开放词汇架构」

| 技术路线 | 代表模型 | 动态自定义类目 | 纯 CPU 计算延迟 | ≤4060 Ti 延迟 | 结论 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **传统闭集分类模型** | ResNet / ConvNeXt / Swin | 不支持（新增类目需重训重部署） | 3 – 15 ms | 1 – 3 ms | **淘汰** |
| **多模态大模型 (VLM)** | Qwen2.5-VL / InternVL / LLaVA | 强（自然语言指令） | 5,000 – 30,000 ms | 250 – 1,200 ms | **淘汰**：自回归解码违背 ≤50ms 与纯 CPU 约束 |
| **双塔解耦视觉-语言模型** | **SigLIP 2 / MobileCLIP2 / CN-CLIP** | **强（任意开放发散中英文类目）** | **10 – 18 ms** | **2 – 5 ms** | **唯一兼顾开放发散、纯 CPU 与 ≤50ms 的生产级方案** |

**核心数学原理**：
双塔模型将视觉编码器 $f_v(\cdot)$ 与文本编码器 $f_t(\cdot)$ 彻底解耦，并映射至同一 $D$ 维 $L_2$ 单位超球面：
$$v = \frac{f_v(x)}{\|f_v(x)\|_2} \in \mathbb{R}^{1 \times D}, \qquad W = \begin{bmatrix} w_1 \\ \vdots \\ w_K \end{bmatrix} \in \mathbb{R}^{K \times D}, \quad \|w_i\|_2 = 1$$

- **控制面（注册/更新类目时离线执行一次）**：对 $K$ 个自定义类目做中文优先多模板 Prompt 集成编码，生成只读连续内存矩阵 $W$（$K=100, D=768$ 仅占 **300 KB**）常驻 L1 RAM，同时持久化至 SQLite / PostgreSQL（重启毫秒级加载，无需重跑文本塔）。
- **数据面（高频图片分类热路径）**：每张图片仅跑**视觉编码器 $f_v$** + **一次 BLAS `SGEMV` 矩阵点积**：
  $$s = (v \cdot W^T) \cdot \exp(\tau) + b, \qquad p_i = \sigma(s_i) = \frac{1}{1 + e^{-s_i}}$$
  $K=100, D=768$ 时矩阵乘法仅 $7.68 \times 10^4$ 次乘加，实测 CPU 耗时仅 **0.13 ms**，即使扩展到数千类目延迟仍近似常数 $O(1)$。

### 2.2 模型选型对比矩阵

| 模型配置标识 | 视觉主干 & Patch Token 数 | 视觉权重大小 (INT8 / FP16) | 开放发散中文能力 | 未知类拒识 | 纯 CPU 裸推理 (INT8) | ≤4060 Ti 裸推理 (FP16) | 适用定位 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`google/siglip2-base-patch32-256`** *(默认主推)* | ViT-B/32 @ 256px (**64 tokens**) | **~86 MB / 189.6 MB** | **优**（Gemma 256k 多语言词表） | **原生极强（Sigmoid）** | **实测 10.82 ms** | **实测 3.89 ms (`bs=8` 0.97ms/张)** | **默认主推**：纯 CPU 稳进 50ms，发散中文泛化强 |
| **`google/siglip2-base-patch16-224`** *(高精度档)* | ViT-B/16 @ 224px (**196 tokens**) | ~86 MB / ~190 MB | **优**（细粒度文档/卡证更强） | **原生极强（Sigmoid）** | ~20 – 34 ms | ~4 – 6 ms | GPU 环境或细粒度高精升级档 |
| **`OFA-Sys/chinese-clip-vit-b16`** *(中文备选)* | ViT-B/16 @ 224px | ~86 MB / ~172 MB | 优（偏国内通用，英文弱） | 中（Softmax 需校准） | ~18 – 30 ms | ~3 – 5 ms | 插件化备选 |
| **`apple/MobileCLIP2-S2`** *(极速英文备选)* | 混合 CNN+ViT | ~36 MB / ~72 MB | 弱（纯英文训练） | 中（Softmax） | ~4 – 9 ms | ~1.5 – 2.5 ms | 纯英文低功耗边缘 CPU 备选 |

**默认锁定 `SigLIP 2 (ViT-B/32-256)` 的三大决定性理由**：
1. **Sigmoid 独立概率彻底消除 Softmax 幻觉置信度**：传统 CLIP 强制所有类目概率和为 1，无关图片也会被硬塞高分；SigLIP 2 每类独立输出校准后的 Sigmoid 概率，天然支持**多标签**与**开放集未知类拒识 (`is_unknown: true`)**。
2. **Patch-32 的 $O(N^2)$ 注意力计算红利**：$256/32 = 8 \implies 64$ 个视觉 Token，相比 Patch-16 的 196 个 Token，自注意力矩阵缩小约 9 倍，是纯 CPU 压进 11ms 级的核心关键。
3. **双塔物理拆分**：将含 256k 词表的文本塔固定隔离在 CPU 控制面，GPU 显存只加载 189.6 MB 视觉塔，彻底消除大显存依赖（实测 RTX 4060 Ti 进程净显存增量仅 **264~465 MiB**）。

### 2.3 零主干开销的准确率增强机制

1. **中英双语多模板 Prompt 集成（+0.00 ms 线上耗时）**：对每个类目名及其一级大类上下文、英文别名/描述，离线经由中文为主、英文为辅的模板组编码求均值并重做 $L_2$ 归一化，凝练为单个 $D$ 维文本原型。
2. **跨模态间隙安全的 Few-Shot 视觉原型校准（< 0.05 ms 额外耗时）**：
   - 支持通过 `/v1/taxonomies/{id}/categories/{cat_id}/calibrate-urls` 或 `calibrate-files` 上传 2~10 张参考图；
   - 由于多模态嵌入空间存在 **Modality Gap**（图像-图像余弦均值 ~0.55–0.85，远高于图像-文本余弦 ~0.08–0.22），系统在评分层先将视觉余弦线性对齐至文本余弦流形后再按权重 $\alpha$ 融合，并严格按未截断 `logits` 排序，既避免 Sigmoid 饱和平局，又完整保留未知类拒识校准。

---

## 3. 核心原理与系统架构流程图

### 3.1 企业级整体分层架构图（六边形整洁架构）

```mermaid
flowchart TB
    subgraph Callers["业务接入方 (Phase 1: REST API / Web Demo, Phase 2: gRPC)"]
        APP["业务服务 POST /v1/classify/url"]
        BATCH["本地DB批量任务 POST /v1/classify/batch-urls"]
        ADMIN["类目管理后台 / 前端测试工作台 /ui"]
    end

    subgraph Edge["FastAPI 接入与治理层 (Uvicorn + Pydantic Rust 序列化)"]
        MW["RequestID / API Key鉴权 / 租户上下文 / 统一异常映射"]
        R_CLS["数据面路由: /v1/classify/url, /batch-urls, /file"]
        R_TAX["控制面路由: /v1/taxonomies & /calibrate-*"]
        R_OPS["运维与演示路由: /healthz /readyz /metrics /v1/demo/*"]
    end

    subgraph FetchAndDecode["URL 快速通道与全格式解码层"]
        REWRITE["URL 正则改写器: file://本地直读 / 内网VIP / OSS缩略图参数"]
        POOL["HTTP/2 持久连接池 + SSRF安全防护 + 流式字节上限保护"]
        DECODER["三级魔数全格式解码器: PyTurboJPEG -> OpenCV DCT/SIMD -> Pillow+HEIF"]
    end

    subgraph Inference["跨硬件推理与调度核心"]
        SCHED["自适应微批调度器: CPU零队列直通 / GPU贪婪零等待微批"]
        FACTORY["RuntimeFactory 硬件自动路由"]
        OV["OpenVINO INT8 纯CPU后端 (P50 10.8ms)"]
        ORT["ONNX Runtime CUDA FP16 <=4060Ti后端 (bs=1 3.9ms / bs=8 0.97ms)"]
        MATCH["BLAS SGEMV + 跨模态安全Few-Shot融合 + Sigmoid拒识 (<0.15ms)"]
    end

    subgraph Control["控制面类目编排层 (独立低优先级线程池)"]
        TAX_SVC["版本化类目服务 (支持一级大类/二级子类)"]
        PROMPT["中文为主/英文为辅 Prompt集成 + 小样本视觉原型提取"]
        T_ENC["低频 Text Encoder (常驻CPU释放GPU显存)"]
    end

    subgraph CacheDB["多级缓存与持久化层"]
        L1_TAX["L1 不可变类目矩阵缓存 W (300KB/100类 零拷贝无锁读取)"]
        L1_EMB["L1 3KB图像向量LRU缓存 (url_hash -> v 命中<0.1ms)"]
        L2_REDIS["可选 L2 Redis 共享缓存 + Pub/Sub 跨节点热同步"]
        DB["SQLite WAL 单机零依赖 / PostgreSQL 集群适配器"]
    end

    APP & BATCH --> MW --> R_CLS
    ADMIN --> MW --> R_TAX & R_OPS

    R_CLS --> L1_EMB
    L1_EMB -. "命中 3KB 向量 (跳过下载与视觉推理)" .-> MATCH
    L1_EMB -. "未命中" .-> REWRITE --> POOL --> DECODER --> SCHED --> FACTORY
    FACTORY --> OV
    FACTORY --> ORT
    OV & ORT --> MATCH
    OV & ORT -. "回填 3KB 视觉向量" .-> L1_EMB

    L1_TAX -. "零拷贝读取矩阵 W" .-> MATCH
    R_TAX --> TAX_SVC --> PROMPT --> T_ENC
    T_ENC --> DB
    T_ENC --> L2_REDIS
    L2_REDIS -. "热失效同步" .-> L1_TAX
    DB -. "启动毫秒级预加载" .-> L1_TAX
```

### 3.2 URL 分类端到端执行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Client as 业务系统 (持本地DB URL)
    participant API as FastAPI 接入层
    participant EmbCache as L1/L2 3KB图像向量缓存
    participant Fetcher as URL改写与HTTP/2连接池
    participant Decoder as 三级全格式魔数解码器
    participant Vision as 视觉推理引擎 (CPU/GPU)
    participant TaxCache as L1 类目矩阵缓存
    participant Matcher as 矩阵匹配与Sigmoid拒识

    Client->>API: POST /v1/classify/url {image_url, taxonomy_id, top_k}
    API->>TaxCache: 无锁读取不可变原型矩阵 W (<0.05ms)
    API->>EmbCache: 按 sha256(model_id + url) 查询 3KB 视觉向量

    alt 命中 3KB 向量缓存 (重复图 / 更换新类目体系重分类)
        EmbCache-->>Matcher: 直接返回单位向量 v (耗时 <0.1ms)
    else 未命中缓存 (冷图首次分类)
        API->>Fetcher: 规则改写 (本地挂载/OSS缩略图/内网VIP) + SSRF校验 + 长连接拉图
        Fetcher-->>Decoder: 图片原始字节流
        Decoder->>Decoder: 防炸弹校验 + 魔数路由(JPEG DCT / PNG-RGBA先缩后混 / HEIF-AVIF兜底) + Letterbox归一化
        Decoder-->>Vision: Float32 NCHW 连续张量
        Vision-->>Matcher: 输出 L2 归一化图像向量 v
        Vision--)EmbCache: 写入 3KB 视觉向量缓存
    end

    TaxCache-->>Matcher: 矩阵 W + 可选 Few-Shot 视觉原型矩阵 + 单类阈值
    Matcher->>Matcher: BLAS GEMV + 跨模态校准 + 未截断Logit排序 + Unknown拒识
    Matcher-->>API: 预测结果 + 分阶段耗时 (fetch / decode / preprocess / vision / match / total)
    API-->>Client: HTTP 200 (含 X-Latency-*-Ms 与 X-Runtime-Backend 响应头)
```

### 3.3 三级魔数全格式解码与自适应预处理流程图

```mermaid
flowchart TD
    RAW["输入字节流 raw_bytes"] --> SEC["安全防线: 体积<=20MB + 魔数嗅探(严禁信后缀) + 像素<=50MP防炸弹"]
    SEC --> FMT{"二进制 Magic Bytes 路由"}

    FMT -->|"JPEG (FF D8 FF)"| T1{"存在 libturbojpeg?"}
    T1 -->|"是 (Linux Docker)"| TJ["Tier 1A: PyTurboJPEG DCT域自适应缩放 (1/8~1/1)"]
    T1 -->|"否 (Windows 零依赖)"| CVJ["Tier 1B: 读SOF头尺寸与EXIF方向 -> OpenCV IMREAD_REDUCED_2/4/8"]

    FMT -->|"PNG / 静态WebP / BMP / TIFF"| CV2["Tier 2: OpenCV cv2.imdecode -> 超512px先C++ SIMD缩放 -> Alpha不透明快路径或小图白底合成"]

    FMT -->|"GIF / 动图WebP / AVIF / HEIC / ICO / CMYK / 异常编码"| PIL["Tier 3: Pillow + pillow-heif 取第0帧 + EXIF转正 + 白底合成转RGB"]

    TJ & CVJ & CV2 & PIL --> AR{"极端分辨率/长宽比自适应"}
    AR -->|"常规比例 (<= 3:1)"| RSZ["cv2.resize INTER_LINEAR -> 256x256"]
    AR -->|"超长截图/超宽全景 (> 3:1)"| PAD["Letterbox 等比缩放 + 中性灰(128)补边防形变"]
    AR -->|"极小图标 (< 64px)"| UP["cv2.resize INTER_CUBIC 保边缘放大 -> 256x256"]

    RSZ & PAD & UP --> FMA["融合单步乘加归一化 (x*scale + shift) + HWC->CHW 连续内存"]
```

### 3.4 离线模型导出、NNCF INT8 量化与跨硬件路由流程

```mermaid
flowchart TD
    HF["HuggingFace Checkpoint google/siglip2-base-patch32-256"] --> EXP["scripts/export_model.py 双塔拆分导出"]
    EXP --> TOK["导出 tokenizer.json + 位级对齐校验 (100%匹配 AutoTokenizer)"]
    EXP --> VONNX["vision_encoder.onnx (FP32, cos=1.000) + vision_encoder_fp16.onnx (189.6MB)"]
    EXP --> TONNX["text_encoder.onnx (cos=1.000) + model_meta.json + manifest.json (SHA256)"]

    VONNX --> BRANCH{"目标硬件分发"}
    BRANCH -->|"纯 CPU 生产环境"| OV_IR["OpenVINO IR 转换 + NNCF SmoothQuant INT8 PTQ (200张真实图校准)"]
    OV_IR --> G1{"精度与延迟门禁: Mean Cosine >= 0.985"}
    BRANCH -->|"消费级 GPU <=4060Ti"| GPU_FP16["ONNX Runtime CUDA EP FP16 + 显存上限3GB保护"]

    G1 -->|"通过 (实测 0.98779, 提速2~3x)"| MODELS["统一落盘项目根目录 models/siglip2_b32_256/"]
    GPU_FP16 --> MODELS
    MODELS --> BOOT["线上启动 RuntimeFactory 自动探测硬件 + Warmup 后开放 /readyz"]
```

---

## 4. 企业级项目结构与核心模块说明

```text
classifyanything_demo/
├── pyproject.toml                         # PEP 621 + uv 依赖分组 (core / cpu / gpu / export / redis / postgres / dev)
├── Makefile                               # 标准化开发、导出、量化、测试与压测指令
├── .env.example                           # 环境变量与 E 盘缓存隔离模板
├── configs/
│   ├── base.yaml                          # 默认模型参数、中文优先Prompt模板、URL改写、SSRF与SigLIP2阈值(0.003)
│   ├── cpu_prod.yaml                      # 纯 CPU 生产配置 (OpenVINO INT8, 自动拓扑 LATENCY 调度, max_batch=1)
│   └── gpu_4060ti.yaml                    # 消费级 GPU 配置 (ORT-CUDA FP16, 贪婪零等待微批 max_batch=8, VRAM<=3GB)
├── docs/                                  # 架构设计、实测基准与后续优化路线图文档
│   ├── TECHNICAL_ARCHITECTURE_AND_PLAN.md # 本文档
│   └── BENCHMARK_AND_OPTIMIZATION_ROADMAP.md
├── models/                                # 统一模型目录（所有生产级导出与量化制品均放于此）
│   └── siglip2_b32_256/                   # vision/text ONNX, FP16, openvino INT8, tokenizer, model_meta, manifest
├── src/classifyanything/
│   ├── main.py                            # ASGI 入口
│   ├── core/                              # config.py, exceptions.py, logging.py, metrics.py
│   ├── domain/                            # entities.py, ports.py, math_ops.py (纯业务逻辑，零框架依赖)
│   ├── application/                       # classification_svc.py, taxonomy_svc.py, batch_scheduler.py
│   ├── infrastructure/
│   │   ├── fetcher/                       # url_rewriter.py, ssrf_guard.py, image_fetcher.py
│   │   ├── image/                         # fast_decoder.py, preprocessor.py
│   │   ├── inference/                     # model_registry.py, tokenizer_adapter.py, openvino_engine.py, onnx_engine.py, mock_engine.py, factory.py
│   │   ├── cache/                         # memory_cache.py (L1), redis_cache.py (L2+Pub/Sub)
│   │   └── persistence/                   # sqlite_repo.py (WAL+测试URL索引), postgres_repo.py (集群预留)
│   ├── api/                               # app.py, deps.py, middleware.py, schemas.py, routers/{health,taxonomies,classify,demo}.py
│   └── web/                               # 零构建依赖交互式前端测试 Demo (index.html, styles.css, app.js)
├── scripts/                               # export_model.py, quantize_openvino.py, local_image_server.py, benchmark_sla.py, verify_accuracy.py
├── deploy/                                # Dockerfile.cpu, Dockerfile.gpu, docker-compose.yml, k8s/{deployment-cpu,deployment-gpu,hpa}.yaml
└── tests/                                 # unit/ (4套单测) + integration/ (全链路API与鉴权集成测试)
```

---

## 5. 分阶段开发实施详细计划（Phase 1 – Phase 4）

### Phase 1：企业级骨架、双后端引擎、REST API、前端 Demo 与本机实测验收（已完成 ✅）

| 里程碑 | 核心交付内容 | 状态 | 验收标准 |
| :--- | :--- | :---: | :--- |
| **M1. 隔离环境与数据准备** | 创建 `E:\` 隔离 `.venv` 与 `.cache/`；解压 `图片分类.zip` 662 张样本并探查魔数分布 | ✅ 完成 | 0 全局/C盘污染；662 样本目录层级与魔数 100% 明确 |
| **M2. 领域核与全格式图像管线** | 落地 `domain/` 数学核、URL 改写与 SSRF 防护、三级魔数解码器（含 RGBA 先缩后混与 Letterbox） | ✅ 完成 | 覆盖 JPEG/PNG/WebP/GIF/BMP/TIFF/AVIF/HEIC/`.pic`/无后缀，662/662 零失败 |
| **M3. 模型导出与 INT8 量化** | 导出 `siglip2-base-patch32-256` 双塔 ONNX + FP16 至 `models/`；执行 NNCF INT8 静态量化 | ✅ 完成 | 分词器 100% 位级对齐；ONNX 余弦 1.000；INT8 余弦 0.98779，纯 CPU 视觉 P50 10.82 ms |
| **M4. 服务编排、REST API 与前端 Demo** | 落地类目 CRUD、Few-Shot 校准、`/v1/classify/{url,batch-urls,file}`、Prometheus、Docker/K8s 及 `/ui/` 前端工作台 | ✅ 完成 | 17/17 单元与集成测试 0 告警通过；浏览器实地验收冷图 36.05 ms / 缓存 0.16 ms |
| **M5. 双模式真实压测与精度复盘** | 完成 662 张样本 × 100 类目纯 CPU 与 RTX 4060 Ti 实测及 Zero-Shot / 2-Shot 准确率评测 | ✅ 完成 | 纯 CPU Compute P50 19.07ms / 本地直读 P95 38.17ms；2-Shot 大类 Top-1 96.23% |

### Phase 2：生产极致低延迟与细粒度精度跃升（规划中 📋）
- 接入线上真实图床 / OSS / MinIO 的 **缩略图后缀 URL 改写规则** 与 **本地 DB 向量预热 Worker**；
- 交付 **gRPC + Protobuf** 内部高性能接口层（复用现有 `ClassificationService`）；
- 上线 **高精度模型档（`siglip2-base-patch16-224` / `naflex`）** 与 **两级联复核策略（B/32 粗筛 + 边界样本 B/16 复核）**；
- 引入 **轻量线性探针 / Tip-Adapter-F（120 KB 分类头）** 与 **反例抑制**，冲击 40 细粒度子类 Top-1 ≥ 88%~92%。

### Phase 3：分布式高可用集群与 MLOps 运维治理（规划中 📋）
- 切换 **PostgreSQL + Redis L2 向量缓存 + Pub/Sub 多节点热同步**，部署 K8s HPA 集群；
- 落地 **百万级本地 DB 存量 URL 异步扫描任务调度器**（断点续跑、限速、回写业务库）；
- 完善 **多租户隔离配额、Grafana 延迟/命中率看板与 P95 > 45ms 自动告警**。

### Phase 4：数据闭环与主动学习飞轮（规划中 📋）
- 线上 `is_unknown` 与低边际差样本自动回流待审核队列，运营人工确认 3~5 张后一键触发 Few-Shot 校准发布；
- 支持 **影子流量（Shadow Routing）与模型灰度升级（Canary Rollout）**，实现底层视觉模型无缝演进。

> 详细的实测数据明细与 Phase 2 ~ Phase 4 每项优化的原理、预期收益及改造路径，请参阅配套文档：[BENCHMARK_AND_OPTIMIZATION_ROADMAP.md](BENCHMARK_AND_OPTIMIZATION_ROADMAP.md)。
