# V1 本地开发版

分支 `feature/classification-v1`。实现 [ADR-001](ADR-001-CLASSIFICATION.md) 的名称分类、版本管理、纠错训练和可选复核。面向本机开发，未通过产品验收。旧 API 和试验配置仍可独立使用。

## 运行

在项目根目录打开两个 PowerShell 终端。使用当前的 `.venv-cpu`，或安装项目及其 `export` 依赖，并确保使用含 `ChineseCLIPImageProcessorPil` 的 Transformers 5 版本。模型、图库、环境及数据库不随 Git 分发。本机已有 `.cache/chinese_clip_b16` 和 `.cache/lab/cn_bank.npz`，其中 400 张参考图仅作为开发基线。若需重建，先准备一份和验收集不重叠的参考图库（至少 32 张）。

```powershell
# 仅在没有模型和参考库时执行。参考库输出必须是新文件。
.\.venv-cpu\Scripts\python.exe scripts/fetch_lab_models.py cn
.\.venv-cpu\Scripts\python.exe scripts/build_background_bank.py D:\reference .cache/lab/cn_bank.npz --diverse-limit 400
```

```powershell
# 终端一，单进程启动本地服务
$env:CLASSIFY_CONFIG_FILE='configs/classification_v1.yaml'
$env:OPENBLAS_NUM_THREADS='1'
.\.venv-cpu\Scripts\python.exe -m uvicorn classifyanything.main:app --host 127.0.0.1 --port 8019 --no-access-log
```

```powershell
# 终端二，学习进程。加 --once 只处理一个待处理任务。
$env:OPENBLAS_NUM_THREADS='1'
.\.venv-cpu\Scripts\python.exe -m classifyanything.application.tree_worker --config configs/classification_v1.yaml
```

打开 [工作台](http://127.0.0.1:8019/ui/v1/)。首轮输入分类名称，子类缩进两个空格。保存后选图。如果只想纠正某一个错误，在该路径选“不匹配”，其余保持“不反馈”。验证图需逐项标注并勾选“作为独立验证图”。点击“刷新版本”查看后台结果，或选择历史版本恢复。恢复会创建新版本，不会清空反馈数据。

## 运行约定

- 浏览器为该站点生成随机工作区密钥，保存在当前浏览器的 localStorage。密钥不是用户登录系统。清空站点数据或换浏览器会进入不同工作区。仅适合可信单机、单 API 进程、单个学习进程，不应暴露到公网。服务不主动归档原图；上传时框架可能使用临时文件。持久化的特征向量和标注同样是用户数据，保存在 `data/v1/trees.db`，请保护该文件及其 WAL 备份。
- 工作台使用 `default` 树。API 支持多个树名。所有树接口要求 `X-Workspace-Key` 为随机 64 位十六进制字符串，服务端只用其哈希分区。以 `PUT /v1/trees/{name}` 创建或编辑，正文如 `{"version":0,"labels":["人物","人物 / 多人合影"],"descriptions":{}}`。版本 0 仅用于新建。后续编辑、分类和恢复均需传当前版本，过期返回 409。`GET /v1/trees/{name}` 查看定义、兼容性、最近 50 个版本及学习报告。
- 同一路径下 `POST /classify` 使用 multipart 的 `file` 和 `version`。`matches` 只包含命中和归入路径。`details` 给出判定来源和直接分数，低分的父类也可能由子类归入。空集返回 `is_unknown=true`。全部路径按一次视觉编码独立打分。`POST /restore` 传入 `version` 和 `target`。重新编译时，名称或描述变化只使对应分类器失效；模型、预处理、参考库或门槛配置变化要求重新保存。
- `POST /feedback` 传入 `feedback_token`、`answers`（完整路径到布尔值）及 `validation`。反馈凭证仅在本 API 进程内有效，时限 30 分钟、最多 512 条。显式反馈按图片 SHA-256 合并，未选类别不写负例。祖先和子类冲突会拒绝保存。每个工作区、每棵树最多 3000 张反馈图。同一图片不能在训练与验证间切换。验证集只按文件内容去重，仍需人工排除近重复和同源场景。
- 每条路径至少 6 正、10 负训练样本，完整验证图中该路径至少 10 正、10 负。留一选门槛，验证精确率和召回率均须 ≥90%，F1 严格改善，归并后各路径的误报数和漏报数均不增加才发布。SQLite 事务同时核对旧版本和任务标识，过期训练不能覆盖新修改。反复使用的验证集仅用作发布筛选，不能代替独立验收集。
- 默认禁用多模态复核。可在配置副本把 `classification.review_model_dir` 指向已下载的本地 Qwen3-VL-2B 目录后重启，预留额外内存。根分支最高分在 0.4–0.6 时仅复核最靠近 0.5 的一个根类，单独进程单槽位，繁忙时跳过，60 秒后超时保留初判。超时不强杀运行中的模型。`POST /opinion` 用 `feedback_token` 查结果。建议不自动改判、不写标签。工作台会显示建议。现版本没有自动启用生成描述、OCR 或人数检测。

## 验证状态

```powershell
.\.venv-cpu\Scripts\python.exe -m pytest -q
node --check src/classifyanything/web/v1/tree.js
```

2026-12-14 本机测试 56 项通过。真实 Chinese-CLIP 编译的新树在 201 张已校验图片的缓存向量上逐类回放，与 [名称基线](CLASSIFICATION_ROADMAP.md) 一致。全类微平均 F1 为 40.75%，人物四路径为 10.45%。未加载模拟纠错权重。真实 HTTP 上传纯灰图仍误报为合影，加“至少两人面向镜头合照”后拒识，删除描述后可复现。已验证单次负反馈进入独立学习进程后不触发发布。自动发布条件与回滚使用测试样本验证。异步复核覆盖路由、超时和隔离测试，未在新版服务中加载真实复核权重。冷启动质量与端到端 50 ms 仍待优化。
