# ClassifyAnything 新路线与首轮实测 · 2026-12-14

[对照看板（用浏览器打开，可切换模型、范围及类别）](lab_20261214/index.html) · [汇总 JSON](lab_20261214/metrics.json) · [纠错试验配置](../configs/feedback_lab.yaml)

## 产品约定

用户只提供分类名称即可开始。多级名称以 ` / ` 拼接，类别独立打分，允许一张图命中多类或空集。工作台把命中的子类归入父类。`is_unknown=true` 时 API 中的备用排名不算命中。分数是决策尺度，不是概率。人物年龄标签只表示视觉外观，不能用于核验真实年龄。

默认保护原有服务。新能力面向动态候选标签，注册分类树、原有专用校准及固定根分类器维持原样。自定义分类的冷启动依靠参考库，后续纠错只影响有充分证据的类别。自动估计门槛不等于保证精确率。

## 按优先级执行

| 优先级 | 方向 | 当前交付 | 进入下一阶段的条件 |
|---|---|---|---|
| P0 | 多模型统一接入与评测 | `freeze_lab.py` 校验原图，`compare_models.py` 对齐哈希与路径，`Trial` 统一计分。双塔在线可用，RAM++ 仅离线 | 加入新模型必须能输出逐图逐类分数、模型版本及延迟，并通过同样的回放 |
| P0 | RAM++ 开放集合 | 跑完 201 张。误收多、CPU 延迟过高 | 在独立数据上验证描述集合、拒识及速度，再决定是否接在线 |
| P0 | 自动视觉描述 | 本地生成中文描述和英文短语。API 可加载离线描述，缺失时用规则，用户手写优先 | 对描述做错译与语义收窄检查；在未见过的类别上验证收益后再自动启用 |
| P0 | 代表性参考图库 | 两套 400 张候选库，按哈希排除对照集并限制近重复；支持任意本地文件夹构建 | 优先补实拍人像、合影、无关截图、纯色空白、图标、拥挤街景；按来源和近重复组独立划分 |
| P1 | 多模态复核 | Qwen3-VL-2B 对 16 张临界样本做离线二选一 | 扩展到多个根类、测拒识与净改判率，验证异步队列和超时回退；不阻塞主请求 |
| P1 | 正负样本学习 | 已支持本地标注导入、逐类训练和在线载入。当前工作台用 AI 初标模拟 | 补用户隔离、增量版本、人工审批、回滚与自动重训，验收逐类误报预算 |
| P1 | OpenVINO / INT8 | 已导出、量化并复测 Chinese-CLIP；本机未加速 | 只有端到端延迟和逐类质量同时合格才切换 |
| P2 | 专项检测与 OCR | OpenCV 二维码定位与 Windows 本地 OCR 探针，不输出识别原文 | 先做标注集验证；人数检测、证件版式验证、受控融合尚未接入 |

### 如何决策

1. **冷启动。** 以名称与末级名向量融合为基线，保持手写描述可选。参考库按模型分开，逐类计算背景均值 μ、标准差 σ。默认分数 `sigmoid((余弦相似度 − μ) / max(σ, 0.0001) − 2)`，阈值 0.5。不同试验的分数不能直接横向比较。
2. **语义补充。** `auto_descriptions` 默认关闭。开启后依次选择用户文本、离线生成的完整路径描述、通用规则。模型不在请求路径运行。描述仅作为编码文本使用。用描述和名称向量等权融合。删除手写描述后恢复当前配置的自动或名称模式。缺文件回退规则；格式错误需修复配置。未见过的类别不需要先生成描述文件。
3. **纠错。** 仅使用已完整审核的图片，子类向上展开。至少 6 正、10 负才尝试逐类岭回归，用留一预测选择 F1 门槛，弱分类器回退原策略。学习分数 `sigmoid(6 × (线性输出 − 学到的门槛))` 只供排序和判定。按模型 ID、后端、尺寸、完整路径和文本向量绑定。修改语义后原分类器失效。当前按服务实例隔离，不能在多用户之间共享同一纠错配置。操作员需手动生成文件并重启试验服务。
4. **复核。** 主模型先决策，复核只处理预算内的不确定项。首轮仅验证人物根类。二次模型只在“是/否”相对分数高于 0.8 或低于 0.2 时改判，其余保留。图片文字当作待观察内容，不能触发工具或外部操作。

## 结果及局限

473 张 AI 初标图逐一核对 SHA-256。固定 201 张内部对照、272 张开发。对照数据曾用于历史分析，不能替代独立人工验收。两模型开发图、候选参考图与对照图之间未发现余弦相似度 ≥0.98 的图对，仍未按拍摄来源、同一场景分组。63 条路径中有 20 条在对照集没有正例。全部 201 张均有标签，因此不能据此报告全类未知拒识率。

下表为父类展开后的微平均 F1。每个命中路径分别计数，和单图准确率不同。人物四路径包含人物、多人合影、成年人、未成年。误收只统计 130 张没有人物标注的图片中被归入人物的张数。

| 模型与策略 | 全类 F1 | 人物四路径 F1 | 非人物误收 / 130 |
|---|---:|---:|---:|
| SigLIP2 名称，旧库 | 22.61% | 13.33% | 27 |
| SigLIP2 自动描述，多样库 | 25.84% | 20.21% | 13 |
| Chinese-CLIP 名称，旧库 | 39.36% | 18.67% | 1 |
| Chinese-CLIP 名称，多样库 | 40.75% | 10.45% | 1 |
| Chinese-CLIP 自动描述，多样库 | 38.56% | 16.18% | 0 |
| RAM++ 中文末级名 | 11.90% | 32.30% | 91 |
| RAM++ 自动英译及三模板 | 22.20% | 44.80% | 84 |
| SigLIP2 模拟纠错，多样库 | 42.59% | 66.45% | 27 |
| Chinese-CLIP 模拟纠错，多样库 | 68.47% | 84.80% | 13 |
| Chinese-CLIP 模拟纠错，开发集精确率优先 | 64.53% | 83.61% | 13 |

- 多样库来自 364 张旧参考图和 272 张开发图，按各自模型的视觉向量做最远点采样，库内相似度上限 0.95。SigLIP2 选中 164 张开发图、Chinese-CLIP 选中 202 张。全类改善不能代表所有子树改善。原项目专用 SigLIP2 校准和默认阈值 0.003 不属于上表。
- 本次 RAM++ 使用锁定的上游 Swin 源码及权重，替换推理期 timm 依赖，自建两层交叉注意力打标头，未做与原环境逐值一致性验证。中文名或英译加三模板，门槛 0.5，不是原项目完整描述集的官方基准。Qwen2.5-0.5B 会把“人物”收窄到西装男子，把“未成年”译成 `childless person`，因此不默认启用。
- Chinese-CLIP 模拟纠错从开发集得到 23 个分类器，另外 40 条路径仍用名称。全类精确率 59.29%、召回率 81.02%，完全匹配 71/201。人物四路径精确率 83.46%、召回率 86.18%。人物根类命中 71/71、误收 13；成年人命中 34/47；合影命中 1/4；未成年命中 0/1。后两类开发集均无正例。精确率优先是看过首轮结果后的探索性试验，未改善人物误收。
- 服务编译与打分回放和离线指标一致。开发集第 27 张交易截图对人物树返回未知，不计为独立验收。另用 224×224 纯灰 RGB(129,129,129) 测 HTTP 接口，名称“多人合影”得分 0.514994 误收，加“至少两人看向镜头合照”后为 0.389010 并拒识，删除描述恢复原分数。这暴露了无内容负例覆盖不足。不要全局禁止纯色图片，用户可能定义颜色类别。

### CPU 及专项实验

i7-9700K，6 线程，单张视觉推理，不含下载、解码、服务排队。SigLIP2 192 INT8 的 P50/P95 为 28.03/40.90 毫秒，Chinese-CLIP 224 PyTorch FP32 为 114.38/174.53 毫秒，RAM++ 384 含两个打标头为 991.86/1178.56 毫秒。只有 SigLIP2 的视觉阶段低于 50 毫秒，不能推出端到端达标。

Chinese-CLIP 的量化对照统一用各自重新编码的 272 张开发图作参考，不能与上表的 400 张库混比。64 张开发图参与 NNCF 校准。PyTorch 和 OpenVINO FP32 全类 F1 均为 38.57%，OpenVINO INT8 为 38.51%，平均向量余弦 0.9926。OpenVINO FP32 与 INT8 的 P50 分别为 108.61 和 146.75 毫秒。保留 FP32 试验服务。

Qwen3-VL-2B BF16 仅复核 Chinese-CLIP 名称模式下，人物四条路径最高分最接近 0.5 的 16 张图。不按真值挑图。人物**根类** TP 从 5 到 14，FP 均为 1，召回率从 7.04% 到 19.72%。复核 P50/P95 为 10.10/12.81 秒，不能与模拟纠错的增益相加。第 27 张开发图的 Windows OCR 探针识别到 13 行、交易关键词零次、未定位二维码，仅验证链路。

## 操作与复现

在项目根目录使用 PowerShell。旧服务维持原端口。独立试验工作台为 `http://127.0.0.1:8902/index.html`，API 为 `127.0.0.1:8018`。选择“候选标签（多标签）”，门槛留空。当前配置使用模拟纠错文件。只想试名称时，在配置副本删除 `feedback_file`。打开 `auto_descriptions: true` 可测试离线提示，部分路径向量变化会令已学分类器回退。重启时在两个终端分别启动 API 和工作台。

```powershell
$env:CLASSIFY_CONFIG_FILE='configs/feedback_lab.yaml'
.\.venv-cpu\Scripts\python.exe -m uvicorn classifyanything.main:app --host 127.0.0.1 --port 8018 --no-access-log
# 另一个终端
.\.venv-cpu\Scripts\python.exe api_test\serve_report.py --port 8902 --api-port 8018
```

### 换成自己的图片和类别

工作台标注模板包含 `categories` 和 `items`，每项 `path` 需相对本地图片根目录。`labels: null` 跳过，`[]` 表示确认无匹配，非空数组需列全所有命中路径，遗漏的路径会被当成负例。只适用于完整标注，不能直接用零散点击代替。单次 1–3000 条已审核记录。用独立的文件名保留历史版本，训练图和参考图都不要包含验收图。

```powershell
$py='.\.venv-cpu\Scripts\python.exe'
& $py scripts/build_background_bank.py D:\reference data/reference-v2.npz --diverse-limit 400
& $py scripts/generate_cues.py --labels data/reviewed.json --out data/hints-v2.json
& $py scripts/learn_local.py data/reviewed.json D:\images data/feedback-v2.npz --config configs/chinese_clip_trial.yaml
```

以上三步均可选。参考库至少 32 张不同图片。训练时和运行时需要相同语义配置；若用描述，先配置同一个 `auto_description_file` 并开启自动描述，或用 `--descriptions` 传入用户描述 JSON。将配置副本的 `background_bank` 和 `feedback_file` 指向自己的文件后重启试验服务。未训练的类别自动回退；如需撤销，移除反馈文件配置或指回旧版本。

### 本机评测复跑

使用本机 `.venv-cpu`，依赖 PyTorch CPU 2.15、Transformers 5.26、OpenVINO 2026.5、NNCF 3.5。模型和图像向量不纳入文档。`fetch_lab_models.py` 可按需拉取固定版本的公开模型，只下载模型和源码，不上传图片。当前机器已有文件；完整复跑另需原始图库工作台 8901、`data/gallery_review_20261213`、SigLIP2 的 `models/siglip2_b32_256` 及两份已有六类目录向量 `.cache/bench_dynamic_6.npz`、`.cache/chinese_clip_b16/bench.npz`。本机缓存不是独立可分发数据集。切换权重或预处理后须换新缓存，`freeze_lab.py` 会跳过已存在的编码。

```powershell
$py='.\.venv-cpu\Scripts\python.exe'
$env:PYTHONUTF8='1'; $env:OPENBLAS_NUM_THREADS='1'
# 缺少权重时才执行：& $py scripts/fetch_lab_models.py cn gen ram clip vl
& $py scripts/freeze_lab.py
& $py scripts/generate_cues.py --labels data/gallery_review_20261213/reference.json
& $py scripts/generate_cues.py --labels data/gallery_review_20261213/reference.json --english
& $py scripts/benchmark_ram_plus.py
& $py scripts/compare_models.py --descriptions .cache/lab/descriptions.json --ram .cache/lab/ram_scores.npz
foreach ($key in 'sig','cn') {
  & $py scripts/fit_feedback.py --key $key
  & $py scripts/fit_feedback.py --key $key --precision-first
}
& $py scripts/verify_lab_service.py
& $py scripts/review_lab.py --limit 16
foreach ($stage in 'export','quantize','evaluate') { & $py scripts/quantize_chinese_clip.py $stage }
& $py scripts/specialist_probe.py --id 27
& $py scripts/publish_lab.py
```

建议大模型串行运行，保留足够虚拟内存。CPU 上 Qwen3-VL FP32 加载遇到内存不足，实际用 BF16。OCR 需要 Windows PowerShell 5.1 和本地中文识别语言包。看板显示固定首轮实验的说明，变更样本、描述或策略后需同步更新解释文字。

## 下一轮验收顺序

1. 先冻结从未参与策略开发的人工验收集，按来源和相似图片分组。增加整张图无匹配、各分支近似负例和未见过的类别树。分别报冷启动、补描述、反馈后与复核后结果。
2. 合影、年龄外观等稀有类优先补正例和易混负例。逐类报告样本量、精确率、召回率、误收数和置信区间；无正例标成不可评估。对于不能凭画面确定的标签保留人工确认。
3. 把“每类精确率和召回率均 ≥90%、主链路单张端到端 P95 ≤50 ms”作为上线目标。任何一类样本不足或误收回退，继续保留试验开关，不能用微平均替代逐类验收。
