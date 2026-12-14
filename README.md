# ClassifyAnything

开放词汇自定义图片分类平台 —— 原生支持 **纯 CPU（OpenVINO INT8）** 与 **消费级显卡（≤ RTX 4060 Ti 16GB，ONNX Runtime CUDA FP16）**，开箱即用，内置零构建依赖的交互式前端测试控制台。

## 核心文档索引

- **[V1 本地开发版：运行、接口和验收状态](docs/V1_DEVELOPMENT.md)** · [工作台](http://127.0.0.1:8019/ui/v1/)。独立配置，名称冷启动，不加载模拟纠错权重。

- **[V1 技术架构决策](docs/ADR-001-CLASSIFICATION.md)**：默认模型、建类与推理流程、纠错发布条件及未实现范围。后续开发以此为准。

- [新路线与首轮实测（2026-12-14）](docs/CLASSIFICATION_ROADMAP.md) · [14 组策略对照看板](docs/lab_20261214/index.html) · [逐类指标 JSON](docs/lab_20261214/metrics.json)。以下早期基准使用不同数据和硬件。

- [中文类别名自动门槛试验](docs/NAME_ONLY_TRIAL.md)，含 Chinese-CLIP、可选描述和本机对比结果。

- [图片多标签分类原理与实测示例](docs/CLASSIFICATION_PRINCIPLES.md)，介绍图文匹配、自动阈值、视觉校准和父子类归并。
- **技术架构、原理流程图与详细开发计划**：[docs/TECHNICAL_ARCHITECTURE_AND_PLAN.md](docs/TECHNICAL_ARCHITECTURE_AND_PLAN.md)
- **真实 662 张数据集双模式实测报告与后续优化路线图（Phase 2–4）**：[docs/BENCHMARK_AND_OPTIMIZATION_ROADMAP.md](docs/BENCHMARK_AND_OPTIMIZATION_ROADMAP.md)

## 核心特性与实测指标

- **双塔解耦开放词汇架构**：基于 `google/siglip2-base-patch32-256`（原生中英多语言、独立 Sigmoid 校准概率天然支持多标签与未知类拒识 `is_unknown`），模型制品统一存放于根目录 `models/`。
- **其他硬件上的历史耗时**（实测于 `Intel i5-13400` 纯 CPU 与 `RTX 4060 Ti 16GB`，100 自定义类目）：
  - **纯 CPU (OpenVINO INT8, 0% GPU)**：视觉推理 P50 **10.82 ms**；纯计算 P50 **19.07 ms / P95 48.30 ms**；URL 改写本地直读 **P50 16.51 ms / P95 38.17 ms**；批量 64 张并发预取 **61.2 QPS**。
  - **消费级 GPU (RTX 4060 Ti FP16, 净显存仅 ~264–465 MiB)**：单图视觉 P50 **3.89 ms**，`bs=8` 仅 **0.97 ms/张（1,030 img/s）**；URL 改写本地直读 **P50 10.75 ms**；批量 64 张 **95.4 QPS**。
  - **3KB 图像视觉向量缓存命中**：**P50 0.03 ms / P99 0.07 ms**（同图重复调用或切换新类目体系无需重新拉图与视觉推理）。
- **全格式与不定分辨率兼容（662/662 零失败）**：严禁依赖后缀名，按二进制魔数走三级全格式解码（JPEG DCT 降采样 / OpenCV SIMD + RGBA 先缩后混 / `Pillow + pillow-heif` 兜底覆盖 JPEG、PNG、WebP、GIF 动图、BMP、TIFF、ICO、HEIC、AVIF、`.pic`、无后缀文件及极端长宽比 Letterbox 保护）。
- **高准确率且零额外主干开销**：在 662 张 8 大类 / 40 子类真实数据集上，纯 CPU INT8 零样本大类 Top-1 **93.50%**，2-Shot 跨模态安全视觉融合校准后大类 Top-1 达 **96.23%**、40 子类 Top-3 达 **94.01%**。

## 快速启动

### 1. 启动纯 CPU 服务与前端测试 Demo

本机 i7-9700K 的目标为每张 ≤50 ms，每个类别精确率和召回率均 ≥90%。GPU 每张 ≤10 ms 列为后续目标。本机实测仍有差距，详见[动态多标签分类验收与逐类实测](docs/DYNAMIC_CLASSIFICATION.md)。
```powershell
# 在项目根目录运行
$env:OPENBLAS_NUM_THREADS = "1"
$env:CLASSIFY_CONFIG_FILE = "configs/cpu_prod.yaml"
$env:CLASSIFY_DEVICE = "cpu"
.\.venv-cpu\Scripts\python.exe -m uvicorn classifyanything.main:app --host 127.0.0.1 --port 8000 --no-access-log
```
打开浏览器访问：
- **交互式前端测试台**：`http://127.0.0.1:8000/`
- **OpenAPI 交互文档**：`http://127.0.0.1:8000/docs`
- **Prometheus 监控指标**：`http://127.0.0.1:8000/metrics`

### 自定义数据集评测工作台

启动 CPU 服务后，在另一个 PowerShell 窗口从项目目录运行以下命令，再打开 `http://127.0.0.1:8899/index.html`。

```powershell
.\.venv-cpu\Scripts\python.exe api_test/serve_report.py --port 8899 --api-port 8000
```

- 选择已分类的图片目录。图片直属的子目录及其完整父路径作为真实类别。候选标签支持手动编辑。
- 使用数据库时，在「图片来源」选择「ClickHouse 图库」，输入 `gallery_id` 并点击「查询图库」。确认数量、填写候选标签后点击「开始评测」。工作台使用每行的 `local_ip` 和 `file_store_path` 构造 `http://<local_ip>:89/file/<file_store_path>`，由分类服务拉图。图库未提供人工真值，结果展示预测路径、耗时和失败详情，可导出 CSV。
- ClickHouse HTTP 连接在 `configs/gallery.local.toml` 的 `[clickhouse]` 节配置，字段为 `host`（IP 或主机名）、`port`（整数）、`database`、`username` 和 `password`。工作台也支持用 `--gallery-config` 指定其他 TOML 文件。
- 可在「候选标签」下选择一级分类或已有的上级分类，输入名称并点击「添加分类」。可继续添加更深层子类，也可直接在文本框里改名，或每行输入一条完整路径，如 `文档 / 医疗 / 门诊病历`。
- 「候选标签（多标签）」对每一级完整路径独立打分，最多 500 个类别。达到命中阈值的路径全部保留，子类会自动归入各级上级，每张图在同一路径只计一次。CPU 配置下阈值留空启用自动判定。填写 `0.003` 可用原分辨率和固定阈值复测。全部低于阈值时显示「未命中」。
- 评测开始后，「分类图片」按完成顺序实时展示本轮结果。点击上级类别可逐层筛选，支持搜索路径、切换状态、分页和点击图片查看大图及各级得分。手动停止时保留已处理图片。
- 在「图片明细」中按类别筛选，或导出包含所有预测路径、分类数量和得分的 CSV。仅由子类归入的上级标为「子类归入」。目录命中率按层级统计。逐类评测会同时统计误报和漏报，支持导入独立人工多标签标注。
- CPU 配置使用 6 个视觉线程和 8 个文本线程。工作台按文件大小调度。同一轮评测中，服务端核对 SHA-256 后可复用相同字节的成功结果，每条文件路径仍独立计分和导出。
- 测试集和候选标签的一级类目均为「其他」「涉黄」时，可选择「固定一级类目试验」。CPU 先用 RBF 模型选择一级分支，再用图文评分对该分支下的候选路径排名并应用原有阈值。工作台可以查看两种方式的一级、二级、完整路径和阈值结果。

固定类目试验读取 `models/siglip2_b32_256/fixed_roots_rbf.npz`。本地制品对应已冻结的多来源实验，使用测试图片8和测试图片5的训练向量按来源及二分类标签加权，采用 RBF SVC（`C=3`、`gamma=2`、判定阈值 `0.0013802596229939292`）。运行时只需 NumPy。制品 SHA-256 为 `7d738ba99b34d67368ef0d24e8e076c148ea36233cc8d095013f40cecb62c9ff`。替换主干权重或预处理后，固定类目制品需要重新验证。

### 2. 一键切换至 RTX 4060 Ti GPU 模式
```powershell
$env:CLASSIFY_CONFIG_FILE = "configs/gpu_4060ti.yaml"
$env:CLASSIFY_DEVICE = "cuda"
.\.venv\Scripts\uvicorn.exe classifyanything.main:app --host 127.0.0.1 --port 8000
```

### 3. 测试、模型导出量化与压测复现
```powershell
# 隔离环境缓存目录（不占用 C 盘）
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
$env:HF_HOME = "$PWD\.cache\huggingface"

# 运行全部 17 项单元与集成测试
.\.venv\Scripts\pytest.exe tests/ -v

# 离线导出双塔 ONNX 与 OpenVINO INT8 量化至 models/
.\.venv\Scripts\python.exe scripts/export_model.py --model-profile siglip2_b32_256 --output-dir models/siglip2_b32_256
.\.venv\Scripts\python.exe scripts/quantize_openvino.py --model-dir models/siglip2_b32_256 --dataset-dir data/dataset --calibration-samples 200

# 662 张真实数据集全链路 SLA 压测与准确率评测
$env:CLASSIFY_DEVICE = "cpu"
.\.venv\Scripts\python.exe scripts/benchmark_sla.py --config configs/cpu_prod.yaml --dataset-dir data/dataset --num-labels 100
.\.venv\Scripts\python.exe scripts/verify_accuracy.py --config configs/cpu_prod.yaml --dataset-dir data/dataset
```
