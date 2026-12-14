(() => {
  "use strict";

  const elements = Object.fromEntries([
    "Form", "Labels", "Descriptions", "DescriptionPanel", "Files", "ChooseFolder", "FolderName", "UseFolders", "Dataset", "Mapping",
    "MappingRows", "Start", "Stop", "Feedback", "Status", "Progress", "Results", "Backend", "Strategy",
    "OverviewNote", "OverviewControls", "LatencyScope", "RunSummary", "RunCards", "ResultDevice", "Export",
    "RootRows", "CategoryRows", "StageRows", "Diagnosis", "Scope", "DiagnosisNote", "ConfusionRows", "Filter", "DetailRows",
    "DetailPages", "DetailPage", "DetailCount", "DetailNext", "DetailPrevious",
    "Source", "GalleryId", "Lookup", "GalleryPanel", "LocalPanel", "Parent", "NewLabel", "AddLabel",
    "QualityPanel", "QualityNote", "QualityTable", "QualityRows", "Template", "Import", "Annotations", "ResetAnnotations",
    "AccuracyNote", "RootPanel", "CategoryPanel", "Threshold", "ThresholdField", "Match",
  ].map((name) => [name, document.getElementById(`eval${name}`)]));
  const api = "./evaluation-api";
  const browserHeader = { "X-ClassifyAnything-Evaluation": "1" };
  const devices = [...elements.Form.querySelectorAll('input[name="evalDevice"]')];
  const deviceNames = { cpu: "CPU", cuda: "GPU" };
  const strategyNames = { "cpu-fixed": "固定类目", "cpu-sjh": "36 类双语原型" };
  const runName = (run) => strategyNames[run.key] ? `CPU · ${strategyNames[run.key]}` : deviceNames[run.device];
  const concurrencyFor = (device) => device === "cpu" ? 1 : 2;
  const timingRefreshMs = 5000;
  const detailPageSize = 200;
  const latencyStages = [
    ["decode", "图像解码"], ["preprocess", "预处理"], ["vision", "视觉推理"],
    ["text", "标签编码"], ["match", "匹配与排序"],
  ];
  const imageExtension = /\.(?:jpe?g|jfif|pic|png|webp|gif|bmp|tiff?|ico|heic|heif|avif)$/i;
  const imageBrands = new Set(["avif", "avis", "heic", "heix", "hevc", "hevx", "mif1", "msf1"]);
  const labelIndent = "  ";
  const normalise = (name) => name.trim().normalize("NFC").toLowerCase();
  const show = (element, visible) => element.classList.toggle("hidden", !visible);
  const percent = (correct, total) => total ? `${(100 * correct / total).toFixed(2)}%` : "—";
  const collator = new Intl.Collator("zh-CN", { numeric: true });
  const rootLabel = (label) => label.split(" / ", 1)[0];
  const resultLabels = {
    correct: "完整类别正确", "root-error": "跨一级错分", "second-error": "二级错分",
    "deeper-error": "更深层级错分", failed: "请求失败", predicted: "已分类", unmatched: "未命中",
  };

  let images = [];
  let folders = new Map();
  const manualMapping = new Map();
  let importedLabels = "";
  let scanning = false;
  let controller = null;
  const runs = new Map();
  const gallery = new LiveGallery();
  let detailView = null;
  const isGallery = () => elements.Source.value === "gallery";

  const multiLabelMode = () => elements.Strategy.value === "labels";

  function folderParts(path) {
    const parts = path.split("/");
    const leaf = parts.pop();
    return { parent: parts.join("/"), leaf };
  }

  function addLabelPath(labels, path) {
    let parent = "";
    for (const name of path.split("/").map((part) => part.trim())) {
      const prefix = parent ? `${parent}/${name}` : name;
      const key = normalise(prefix);
      if (!labels.has(key)) labels.set(key, prefix);
      parent = labels.get(key);
    }
  }

  function labelPathsFromInput() {
    const labels = new Map();
    const declared = new Set();
    const parents = [];
    const lines = elements.Labels.value.split(/\r?\n/);
    for (const [index, line] of lines.entries()) {
      if (!line.trim()) continue;
      const indent = line.match(/^[ \t]*/)[0].replaceAll("\t", labelIndent).length;
      const depth = indent / labelIndent.length;
      if (!Number.isInteger(depth) || depth > parents.length) {
        throw new Error(`候选标签第 ${index + 1} 行的层级无效。每深入一级缩进两个空格。`);
      }
      const names = line.trim().split("/").map((name) => name.trim());
      if (names.includes("")) throw new Error(`候选标签第 ${index + 1} 行包含空类别。`);
      parents.length = depth;
      parents.push(...names);
      const path = parents.join("/");
      const key = normalise(path);
      if (declared.has(key)) throw new Error(`候选标签重复：${path}。`);
      declared.add(key);
      addLabelPath(labels, path);
    }
    return labels;
  }

  function formatLabelTree(labels) {
    const branches = new Map();
    for (const path of labels.values()) {
      const { parent, leaf } = folderParts(path);
      if (!branches.has(parent)) branches.set(parent, []);
      branches.get(parent).push({ path, leaf });
    }
    const lines = [];
    function writeBranch(parent, indentation) {
      for (const { path, leaf } of branches.get(parent) ?? []) {
        lines.push(indentation + leaf);
        writeBranch(path, indentation + labelIndent);
      }
    }
    writeBranch("", "");
    return lines.join("\n");
  }

  function candidatesFor(labels) {
    const includeParents = multiLabelMode();
    const parents = new Set([...labels.values()].map((path) => normalise(folderParts(path).parent)));
    const samplePaths = new Set([...folders.keys()].map(normalise));
    for (const path of manualMapping.values()) samplePaths.add(path);
    const candidates = new Map();
    for (const [key, path] of labels) {
      if (includeParents || !parents.has(key) || samplePaths.has(key)) {
        candidates.set(key, path.split("/").join(" / "));
      }
    }
    return candidates;
  }

  function status(message, error = false) {
    elements.Status.textContent = message;
    elements.Status.classList.toggle("eval-error", error);
    show(elements.Feedback, Boolean(message));
  }

  function updateControls() {
    const busy = Boolean(controller);
    const gpu = devices.some((option) => option.checked && option.value === "cuda");
    elements.ChooseFolder.disabled = busy || scanning;
    elements.Labels.disabled = busy;
    elements.Source.disabled = busy || scanning;
    elements.GalleryId.disabled = busy || scanning;
    elements.Lookup.disabled = busy || scanning || !elements.GalleryId.value.trim();
    for (const input of [elements.Parent, elements.NewLabel, elements.AddLabel]) input.disabled = busy;
    elements.Strategy.querySelector('[value="fixed"]').disabled = isGallery();
    if (isGallery() && elements.Strategy.value === "fixed") elements.Strategy.value = "labels";
    for (const device of devices) device.disabled = busy;
    elements.Strategy.disabled = busy || gpu;
    if (gpu) elements.Strategy.value = "labels";
    show(elements.DescriptionPanel, multiLabelMode());
    elements.Descriptions.disabled = busy || !multiLabelMode();
    show(elements.ThresholdField, multiLabelMode());
    elements.Threshold.disabled = busy || !multiLabelMode();
    elements.UseFolders.disabled = busy || scanning || !folders.size;
    elements.Start.disabled = busy || scanning || !images.length;
    show(elements.Stop, busy);
  }

  function clearProgress() {
    show(elements.Progress, false);
    show(elements.Backend, false);
    status("");
  }

  function clearResults() {
    gallery.clear();
    runs.clear();
    detailView = null;
    elements.Scope.value = "";
    elements.Filter.value = "all";
    clearProgress();
    renderOverview();
    renderResultDevices();
  }

  function appendCell(row, value) {
    const cell = row.insertCell();
    cell.textContent = value;
    return cell;
  }

  function appendFolderCell(row, path, { parent, leaf }) {
    const cell = row.insertCell();
    cell.className = "eval-path";
    cell.title = path;
    if (parent) {
      const prefix = document.createElement("span");
      prefix.className = "eval-category-parent";
      prefix.textContent = `${parent}/`;
      cell.append(prefix);
    }
    cell.append(leaf);
  }

  function mappedLabel(path, labels) {
    return labels.get(manualMapping.get(path)) ?? labels.get(normalise(path));
  }

  function renderMapping() {
    let labels = new Map();
    try {
      const paths = labelPathsFromInput();
      const previous = elements.Parent.value;
      elements.Parent.replaceChildren(new Option("一级分类", ""));
      for (const path of paths.values()) elements.Parent.add(new Option(path.split("/").join(" / "), path));
      if (paths.has(normalise(previous))) elements.Parent.value = paths.get(normalise(previous));
      labels = candidatesFor(paths);
    } catch (error) {
      status(error.message, true);
    }
    elements.MappingRows.replaceChildren();
    for (const [path, folder] of folders) {
      const row = elements.MappingRows.insertRow();
      appendFolderCell(row, path, folder);
      appendCell(row, folder.count).classList.add("num");
      const select = document.createElement("select");
      select.setAttribute("aria-label", `${path}的真实标签`);
      const automatic = labels.get(normalise(path));
      select.add(new Option(automatic ? `自动匹配 · ${automatic}` : "请选择标签", ""));
      for (const [key, label] of labels) select.add(new Option(label, key));
      const manual = manualMapping.get(path);
      select.value = labels.has(manual) ? manual : "";
      select.disabled = Boolean(controller) || !labels.size;
      select.addEventListener("change", () => {
        if (select.value) manualMapping.set(path, select.value);
        else manualMapping.delete(path);
        clearResults();
      });
      row.insertCell().append(select);
    }
    show(elements.Mapping, folders.size > 0);
  }

  function groupImages(selected) {
    const classes = new Map();
    for (const { folder: path } of selected) {
      if (!classes.has(path)) {
        classes.set(path, { ...folderParts(path), count: 0 });
      }
      classes.get(path).count += 1;
    }
    folders = new Map([...classes].sort(([a], [b]) => collator.compare(a, b)));
  }

  function addFolderLabels() {
    const labels = labelPathsFromInput();
    const previousSize = labels.size;
    const candidates = candidatesFor(labels);
    for (const path of folders.keys()) {
      if (!mappedLabel(path, candidates)) addLabelPath(labels, path);
    }
    if (labels.size === previousSize) return false;
    elements.Labels.value = formatLabelTree(labels);
    return true;
  }

  async function isImage(file) {
    if (file.type.startsWith("image/") || imageExtension.test(file.name)) return true;
    const bytes = new Uint8Array(await file.slice(0, 12).arrayBuffer());
    if (bytes.length < 12) return false;
    const header = String.fromCharCode(...bytes);
    return header.startsWith("\xff\xd8\xff") || header.startsWith("\x89PNG\r\n\x1a\n")
      || (header.startsWith("RIFF") && header.endsWith("WEBP")) || /^GIF8[79]a/.test(header)
      || /^(?:BM|II\*\x00|MM\x00\*|\x00\x00\x01\x00)/.test(header)
      || (header.slice(4, 8) === "ftyp" && imageBrands.has(header.slice(8, 12)));
  }

  async function readFolder() {
    const files = Array.from(elements.Files.files);
    if (!files.length) return;
    elements.Files.value = "";
    clearResults();
    images = [];
    folders.clear();
    manualMapping.clear();
    scanning = true;
    renderMapping();
    updateControls();
    const root = files[0].webkitRelativePath.split("/")[0];
    elements.FolderName.textContent = root;
    elements.ChooseFolder.setAttribute("aria-label", `更换测试集文件夹（当前为 ${root}）`);
    show(elements.Dataset, true);
    elements.Dataset.textContent = "正在检查测试集文件…";
    const selected = [];
    let skipped = 0;
    for (let offset = 0; offset < files.length; offset += 64) {
      const candidates = await Promise.all(files.slice(offset, offset + 64).map(async (file) => {
        const parts = file.webkitRelativePath.split("/");
        if (parts.length < 3 || file.name.startsWith(".")) return null;
        // Keep unreadable files in the evaluation so they appear as failures.
        const accepted = await isImage(file).catch(() => true);
        return accepted ? { file, folder: parts.slice(1, -1).join("/"), path: file.webkitRelativePath } : null;
      }));
      for (const candidate of candidates) {
        if (candidate) selected.push(candidate);
        else skipped += 1;
      }
    }
    images = selected.sort((a, b) => collator.compare(a.path, b.path));
    scanning = false;
    groupImages(images);
    if (folders.size && (!elements.Labels.value.trim() || elements.Labels.value === importedLabels)) {
      elements.Labels.value = "";
      addFolderLabels();
      importedLabels = elements.Labels.value;
    }
    renderMapping();
    updateControls();
    const rootCategories = new Set([...folders.keys()].map((path) => path.split("/", 1)[0])).size;
    elements.Dataset.textContent = images.length
      ? `${rootCategories} 个一级类别 · ${folders.size} 个有图类别 · ${images.length} 张图片${skipped ? ` · 已跳过 ${skipped} 个文件` : ""}`
      : `在子文件夹中未找到图片（已跳过 ${skipped} 个文件）。`;
  }

  function resetDataset() {
    images = [];
    folders.clear();
    manualMapping.clear();
    clearResults();
    show(elements.Dataset, false);
    elements.FolderName.textContent = "选择文件夹";
    elements.ChooseFolder.setAttribute("aria-label", "选择文件夹");
    renderMapping();
    updateControls();
  }

  async function lookupGallery() {
    const galleryId = elements.GalleryId.value.trim();
    if (scanning || controller || !galleryId) return;
    resetDataset();
    scanning = true;
    updateControls();
    status("正在查询图库…");
    try {
      const data = await fetchJson("gallery", { method: "POST",
        headers: { ...browserHeader, "Content-Type": "application/json" },
        body: JSON.stringify({ gallery_id: galleryId }) });
      images = data.images;
      const skipped = data.skipped ? ` · 跳过 ${data.skipped} 条无效地址` : "";
      elements.Dataset.textContent = `图库 ${galleryId} · ${images.length} 张图片${skipped}`;
      show(elements.Dataset, true);
      status(images.length ? "" : "该 gallery_id 下未找到可读取的图片地址。");
    } catch (error) {
      status(error.message, true);
    } finally {
      scanning = false;
      updateControls();
    }
  }

  function addManualLabel() {
    try {
      const paths = labelPathsFromInput();
      const name = elements.NewLabel.value.trim();
      if (!name || name.includes("/")) throw new Error("请输入单级分类名称，名称中不能包含 /。");
      const path = [elements.Parent.value, name].filter(Boolean).join("/");
      if (paths.has(normalise(path))) throw new Error(`分类已存在：${path}。`);
      addLabelPath(paths, path);
      elements.Labels.value = formatLabelTree(paths);
      elements.NewLabel.value = "";
      clearResults();
      renderMapping();
      elements.NewLabel.focus();
    } catch (error) {
      status(error.message, true);
    }
  }

  function descriptionMap(labels) {
    const descriptions = Object.create(null);
    for (const line of elements.Descriptions.value.split(/\r?\n/)) {
      if (!line.trim()) continue;
      const pos = line.indexOf("=");
      const path = labels.get(normalise(line.slice(0, pos).split("/").map(x => x.trim()).join("/")));
      const text = line.slice(pos + 1).trim();
      if (pos < 1 || !path || !text || [...text].length > 120) {
        throw new Error(`请按“完整路径 = 描述”填写已存在的类别，描述限 120 字。请检查“${line}”。`);
      }
      if (path in descriptions) throw new Error(`分类描述重复：${path}`);
      descriptions[path] = text;
    }
    return Object.keys(descriptions).length ? descriptions : undefined;
  }

  function getPlan() {
    const labels = candidatesFor(labelPathsFromInput());
    if (!labels.size || labels.size > 500) throw new Error("请填写 1 到 500 个可用于分类的候选标签。");
    const mapping = new Map();
    for (const path of folders.keys()) {
      const label = mappedLabel(path, labels);
      if (!label) throw new Error(`请为「${path}」选择真实标签，或点击「补齐目录标签」。`);
      mapping.set(path, label);
    }
    const fixedRoots = elements.Strategy.value === "fixed";
    const candidates = [...labels.values()];
    const roots = new Set(candidates.map(rootLabel));
    if (fixedRoots && (roots.size !== 2 || !roots.has("其他") || !roots.has("涉黄"))) {
      throw new Error("固定类目试验仅适用于一级类别为「其他」和「涉黄」的测试集，可保留这两类下的子目录。");
    }
    const multiLabel = multiLabelMode();
    const threshold = multiLabel && elements.Threshold.value !== "" ? elements.Threshold.valueAsNumber : undefined;
    return { labels: candidates, descriptions: multiLabel ? descriptionMap(labels) : undefined, mapping, fixedRoots, multiLabel, threshold, useSjh: elements.Strategy.value === "sjh",
      device: devices.find((option) => option.checked).value };
  }

  async function fetchJson(path, options) {
    let response;
    try {
      response = await fetch(`${api}/${path}`, options);
    } catch (error) {
      if (options.signal?.aborted) throw error;
      throw new Error("无法连接评测服务，请通过本地报告服务器打开此页面。");
    }
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const error = new Error(data?.message ?? `请求失败（HTTP ${response.status}）`);
      error.code = data?.error_code;
      throw error;
    }
    if (path === "classify" && data) data.reused = response.headers.get("X-File-Result-Reused") === "true";
    return data;
  }

  function usesDevice(state, device) {
    const backend = state?.runtime_backend ?? "";
    return state?.active_device === device && (device === "cuda"
      ? backend.startsWith("ort-cuda-")
      : /^(openvino-.+-cpu|ort-cpu-.+|torch-chinese-clip-cpu)$/.test(backend));
  }

  async function prepareDevice(device, signal) {
    const ready = await fetchJson("readyz", { signal, cache: "no-store" });
    if (ready?.status !== "ready") throw new Error("分类服务尚未就绪。");
    if (usesDevice(ready, device)) return ready;
    const name = deviceNames[device];
    if (!ready.available_devices?.includes(device)) {
      throw new Error(`本地分类服务未提供 ${name} 推理。`);
    }
    status(`正在启动 ${name} 推理后端…`);
    const active = await fetchJson("device", {
      method: "POST",
      headers: { ...browserHeader, "Content-Type": "application/json" },
      body: JSON.stringify({ device }),
      signal,
    });
    if (!usesDevice(active, device)) {
      const hint = device === "cuda" ? "请检查 NVIDIA 驱动与 CUDA 运行环境。" : "";
      throw new Error(`无法启用 ${name} 推理。实际后端为 ${active?.runtime_backend ?? "未知"}。${hint}`);
    }
    return active;
  }

  async function classify(image, plan, run, reuseScope, signal) {
    const topK = plan.multiLabel ? plan.labels.length : 1;
    if (image.url) {
      return fetchJson("classify-url", { method: "POST", signal,
        headers: { ...browserHeader, "Content-Type": "application/json" },
        body: JSON.stringify({ image_url: image.url, signature: image.signature,
          top_k: topK, multi_label: plan.multiLabel, threshold: plan.threshold,
          use_embedding_cache: false, ...(run.taxonomy ? { taxonomy_id: run.taxonomy.taxonomy_id } : { labels: plan.labels, descriptions: plan.descriptions }) }),
      });
    }
    const body = new FormData();
    body.append("file", image.file);
    if (run.taxonomy) body.append("taxonomy_id", run.taxonomy.taxonomy_id);
    else body.append("labels", plan.serialisedLabels);
    if (plan.descriptions) body.append("descriptions", JSON.stringify(plan.descriptions));
    body.append("top_k", String(topK));
    body.append("multi_label", String(plan.multiLabel));
    if (plan.threshold !== undefined) body.append("threshold", String(plan.threshold));
    body.append("expected_backend", run.backend);
    if (run.key === "cpu-fixed") body.append("fixed_roots", "true");
    if (reuseScope) body.append("reuse_scope", reuseScope);
    return fetchJson("classify", { method: "POST", headers: browserHeader, body, signal });
  }

  function* scheduleUploads(groupBySize) {
    if (!groupBySize) {
      yield* images.keys();
      return;
    }
    const groups = new Map();
    for (const [index, { file }] of images.entries()) {
      const prior = groups.get(file.size);
      if (prior === undefined) groups.set(file.size, index);
      else if (Array.isArray(prior)) prior.push(index);
      else groups.set(file.size, [prior, index]);
    }
    for (const [size, group] of groups) {
      groups.delete(size);
      yield group;
    }
  }

  function timings(values) {
    const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
    if (!sorted.length) return {};
    const mean = sorted.reduce((total, value) => total + value, 0) / sorted.length;
    const variance = sorted.reduce((total, value) => total + (value - mean) ** 2, 0) / sorted.length;
    function percentile(fraction) {
      const position = (sorted.length - 1) * fraction;
      const index = Math.floor(position);
      return sorted[index] + (sorted[Math.ceil(position)] - sorted[index]) * (position - index);
    }
    return { mean, p50: percentile(0.5), p95: percentile(0.95), p99: percentile(0.99),
      min: sorted[0], max: sorted.at(-1), stddev: Math.sqrt(variance) };
  }

  const milliseconds = (value) => Number.isFinite(value) ? `${value.toFixed(2)} ms` : "—";
  const requestLatency = (record) => elements.LatencyScope.value === "server" ? record.latency?.total : record.clientMs;

  // Walk the parent chain even when only a third-level label crossed the threshold.
  function* ancestorPaths(paths) {
    for (const path of [...paths]) {
      let parent = path;
      while (parent.includes(" / ")) {
        parent = parent.slice(0, parent.lastIndexOf(" / "));
        yield parent;
      }
    }
  }

  function matchedLabels(data, run) {
    // The API returns fallback rankings for unknown images. These are not matches.
    if (run.multiLabel && data.is_unknown) return new Map();
    if (!data.predictions?.length) throw new Error("接口未返回分类结果。");
    const matches = new Map();
    for (const { name, parent_name, score } of data.predictions) {
      if (!name) throw new Error("接口返回了空分类名称。");
      const path = run.taxonomy && parent_name ? `${parent_name} / ${name}` : name;
      matches.set(path, score);
    }
    if (run.multiLabel) {
      for (const path of ancestorPaths(matches.keys())) {
        if (!matches.has(path)) matches.set(path, null);
      }
    }
    return matches;
  }

  function compareLabels(expected, matches) {
    if (!expected) return { state: matches.size ? "predicted" : "unmatched" };
    const parts = expected.split(" / ");
    const paths = [...matches.keys()];
    const firstCorrect = paths.some((path) => rootLabel(path) === parts[0]);
    const second = parts.slice(0, 2).join(" / ");
    const secondCorrect = parts.length > 1
      ? paths.some((path) => path === second || path.startsWith(`${second} / `))
      : null;
    let state = "correct";
    if (!matches.size) state = "unmatched";
    else if (!firstCorrect) state = "root-error";
    else if (secondCorrect === false) state = "second-error";
    else if (!matches.has(expected)) state = "deeper-error";
    return { firstCorrect, secondCorrect, state };
  }

  function emptyStats() {
    return { processed: 0, count: 0, failed: 0, unknown: 0, unmatched: 0, reused: 0,
      firstCorrect: 0, acceptedFirstCorrect: 0, secondCount: 0, secondCorrect: 0, correct: 0, acceptedCorrect: 0 };
  }

  function countSample(stats, record) {
    stats.processed += 1;
    stats.count += Number(record.state !== "failed");
    stats.failed += Number(record.state === "failed");
    stats.unknown += Number(Boolean(record.unknown));
    stats.unmatched += Number(record.state === "unmatched");
    stats.reused += Number(Boolean(record.reused));
    stats.firstCorrect += Number(record.firstCorrect === true);
    stats.acceptedFirstCorrect += Number(record.firstCorrect === true && record.unknown === false);
    stats.secondCount += Number(Boolean(record.expected?.includes(" / ")));
    stats.secondCorrect += Number(record.secondCorrect === true);
    stats.correct += Number(record.state === "correct");
    stats.acceptedCorrect += Number(record.state === "correct" && record.unknown === false);
  }

  function sampleStats(records) {
    const stats = emptyStats();
    for (const record of records) countSample(stats, record);
    return stats;
  }

  function overviewStats(run) {
    const { stats } = run;
    const now = performance.now();
    const elapsed = ((run.endedAt ?? now) - run.startedAt) / 1000;
    const scope = elements.LatencyScope.value;
    const previous = run.timingSnapshots.get(scope);
    if (!previous || (previous.processed !== stats.processed &&
      (run.endedAt != null || previous.processed === 0 || now - previous.measuredAt >= timingRefreshMs))) {
      const successful = run.records.filter((record) => record && record.state !== "failed");
      if (run.visionSnapshot?.processed !== stats.processed) {
        run.visionSnapshot = { processed: stats.processed,
          summary: timings(successful.map((record) => record.reused ? null : record.latency?.vision)) };
      }
      const measured = successful.filter((record) => !record.reused).map(requestLatency).filter(Number.isFinite);
      const limit = run.device === "cpu" ? 50 : 10;
      run.timingSnapshots.set(scope, { processed: stats.processed, measuredAt: now,
        latency: timings(measured), measured: measured.length,
        overLimit: measured.filter((value) => value > limit).length, vision: run.visionSnapshot.summary });
    }
    const { latency, vision, overLimit, measured } = run.timingSnapshots.get(scope);
    return {
      run, ...stats, elapsed, latency, vision, overLimit, measured,
      throughput: elapsed > 0 && stats.processed ? stats.count / elapsed : null,
    };
  }

  function dashboardText(tag, className, text) {
    const element = document.createElement(tag);
    element.className = className;
    element.textContent = text;
    return element;
  }

  function metricCard(title, results, format, comparison = "", compact = false) {
    const card = document.createElement("article");
    card.className = "kpi-card";
    const heading = document.createElement("div");
    heading.className = "kpi-top";
    heading.append(dashboardText("h3", "kpi-label", title));
    if (comparison) heading.append(dashboardText("span", "kpi-delta neutral", comparison));
    const sides = document.createElement("div");
    sides.className = "kpi-dual";
    for (const stats of results) {
      const { device } = stats.run;
      const [value, note] = format(stats);
      const side = document.createElement("div");
      side.className = `kpi-side ${device === "cpu" ? "cpu" : "gpu"}`;
      side.append(
        dashboardText("div", "kpi-side-tag", runName(stats.run)),
        dashboardText("div", compact ? "kpi-val compact" : "kpi-val", value),
        dashboardText("div", "kpi-sub", note),
      );
      sides.append(side);
    }
    card.append(heading, sides);
    return card;
  }

  function predictionAgreement(cpu, gpu) {
    let comparable = 0;
    let same = 0;
    for (const [index, result] of cpu.records.entries()) {
      const other = gpu.records[index];
      if (!result?.matches || !other?.matches) continue;
      comparable += 1;
      if (result.matches.size === other.matches.size && [...result.matches.keys()].every((path) => other.matches.has(path))) {
        same += 1;
      }
    }
    return comparable ? `预测一致率 ${percent(same, comparable)}` : "";
  }

  function speedComparison(cpu, gpu, lowerIsFaster = false) {
    if (!(cpu > 0 && gpu > 0)) return "";
    const ratio = lowerIsFaster ? cpu / gpu : gpu / cpu;
    const speedup = Math.max(ratio, 1 / ratio).toFixed(2);
    return speedup === "1.00" ? "" : `${ratio > 1 ? "GPU" : "CPU"} 快 ${speedup}×`;
  }

  function renderOverview() {
    const results = ["cuda", "cpu", "cpu-fixed", "cpu-sjh"].filter((key) => runs.has(key)).map((key) => overviewStats(runs.get(key)));
    show(elements.OverviewControls, results.length > 0);
    show(elements.RunSummary, results.length > 0);
    if (!results.length) {
      elements.OverviewNote.textContent = "选择测试集并开始评测后，这里会显示实测指标。";
      elements.RunSummary.replaceChildren();
      elements.RunCards.replaceChildren();
      return;
    }

    const sourceName = isGallery() ? `图库 ${elements.GalleryId.value.trim()}` : elements.FolderName.textContent;
    elements.OverviewNote.textContent = `${sourceName} · ${images.length} 张图片`
      + ` · 总耗时包含标签准备时间，单张耗时排除复用结果`;
    elements.RunSummary.replaceChildren(...results.map(({ run, processed, count, failed, unknown, reused }) =>
      dashboardText("span", "meta-chip", `${runName(run)} · ${run.state} · ${run.backend}`
        + ` · 并发 ${concurrencyFor(run.device)} · 标签准备 ${milliseconds(run.preparationMs)} · 已处理 ${processed} / ${run.records.length} · 成功率 ${percent(count, processed)}`
        + ` · 请求失败 ${failed} 张 · 低于阈值 ${unknown} 张`
        + (run.grouped ? ` · 内容复用 ${reused} 张` : "")),
    ));

    const gpu = results.find(({ run }) => run.key === "cuda");
    const cpu = results.find(({ run }) => run.key === "cpu");
    const paired = cpu?.run.state === "评测完成" && gpu?.run.state === "评测完成";
    elements.RunCards.replaceChildren(
      ...(isGallery() ? [] : [metricCard("一级分类命中率", results, ({ firstCorrect, processed }) => [
        percent(firstCorrect, processed), `正确 ${firstCorrect} / ${processed} 张`,
      ]),
      metricCard("二级分类命中率", results, ({ secondCorrect, secondCount }) => [
        percent(secondCorrect, secondCount), secondCount ? `正确 ${secondCorrect} / ${secondCount} 张` : "无可计入的二级样本",
      ]),
      metricCard("完整类别命中率", results, ({ correct, processed }) => [
        percent(correct, processed), `完整路径正确 ${correct} / ${processed} 张`,
      ], paired ? predictionAgreement(cpu.run, gpu.run) : ""),
      metricCard("完整类别正确且通过阈值", results, ({ acceptedCorrect, processed }) => [
        percent(acceptedCorrect, processed), `正确且通过 ${acceptedCorrect} / ${processed} 张`,
      ])]),
      metricCard("处理速度 (成功吞吐量)", results, ({ throughput, latency }) => [
        throughput == null ? "—" : `${throughput.toFixed(2)} 张/秒`, `单张平均 ${milliseconds(latency.mean)}`,
      ], paired ? speedComparison(cpu.throughput, gpu.throughput) : ""),
      metricCard("全量总耗时", results, ({ elapsed, count, failed }) => [
        `${elapsed.toFixed(2)} 秒`, `成功 ${count} 张 · 失败 ${failed} 张`,
      ], paired ? speedComparison(cpu.elapsed, gpu.elapsed, true) : ""),
      metricCard("单张超时", results, ({ run, overLimit, measured }) => [
        `${overLimit} / ${measured} 张`, `${deviceNames[run.device]} 单张上限 ${run.device === "cpu" ? 50 : 10} ms`,
      ]),
      metricCard("单张耗时 P50", results, ({ latency }) => [
        milliseconds(latency.p50), `平均 ${milliseconds(latency.mean)} · P95 ${milliseconds(latency.p95)}`,
      ], paired ? speedComparison(cpu.latency.p50, gpu.latency.p50, true) : ""),
      metricCard("单张最短 ~ 最长", results, ({ latency }) => [
        latency.min == null ? "—" : `${latency.min.toFixed(2)} ~ ${milliseconds(latency.max)}`,
        `P99 ${milliseconds(latency.p99)} · 标准差 ${milliseconds(latency.stddev)}`,
      ], "", true),
      metricCard("纯视觉推理 P50", results, ({ vision }) => [
        milliseconds(vision.p50), `平均 ${milliseconds(vision.mean)} · 最短 ${milliseconds(vision.min)}`,
      ], paired ? speedComparison(cpu.vision.p50, gpu.vision.p50, true) : ""),
    );
  }

  function selectedRun() {
    return runs.get(elements.ResultDevice.value);
  }

  function inSelectedScope(record) {
    const scope = elements.Scope.value;
    return !scope || scope === `folder:${record.folder}` || scope === `root:${rootLabel(record.expected)}`;
  }

  function isMisclassified({ state }) {
    return ["root-error", "second-error", "deeper-error"].includes(state);
  }

  function renderDetails() {
    const run = selectedRun();
    if (!run) return;
    const filter = elements.Filter.value;
    const scope = elements.Scope.value;
    const match = elements.Match.value;
    if (detailView?.run !== run || detailView.scope !== scope || detailView.filter !== filter || detailView.match !== match) {
      const records = run.records.filter((record) => {
        if (!record || !inSelectedScope(record)) return false;
        if (match && !record.matches?.has(match)) return false;
        if (filter === "incorrect") return isMisclassified(record);
        if (filter === "child-error") return isMisclassified(record) && record.firstCorrect;
        return filter === "all" || filter === record.state;
      });
      detailView = { run, scope, filter, match, records, page: 1 };
    }
    const { records, page } = detailView;
    const first = (page - 1) * detailPageSize;
    const last = Math.min(first + detailPageSize, records.length);
    const pages = Math.max(1, Math.ceil(records.length / detailPageSize));
    elements.DetailPage.max = String(pages);
    elements.DetailPage.value = String(page);
    elements.DetailPrevious.disabled = page === 1;
    elements.DetailNext.disabled = page === pages;
    elements.DetailCount.textContent = `第 ${first + 1}–${last} 条，共 ${records.length} 条 · ${pages} 页`;
    show(elements.DetailPages, records.length > detailPageSize);
    elements.DetailRows.replaceChildren();
    for (const result of records.slice(first, last)) {
      const row = elements.DetailRows.insertRow();
      appendCell(row, result.path);
      appendCell(row, result.expected ?? "—");
      const predictions = row.insertCell();
      if (!result.matches?.size) predictions.textContent = "—";
      for (const [path, score] of result.matches ?? []) {
        const item = dashboardText("div", "eval-prediction", path);
        item.append(dashboardText("small", "", score == null ? "子类归入" : String(score)));
        predictions.append(item);
      }
      appendCell(row, milliseconds(requestLatency(result))).classList.add("num");
      const label = resultLabels[result.state];
      const note = result.error ?? (result.unknown ? "低于阈值" : "");
      const style = isMisclassified(result) ? "incorrect" : result.state;
      appendCell(row, note ? `${label} · ${note}` : label).classList.add(`eval-${style}`);
    }
    if (!elements.DetailRows.rows.length) {
      appendCell(elements.DetailRows.insertRow(), "没有符合筛选条件的图片。").colSpan = 5;
    }
    elements.DetailRows.closest(".eval-details").scrollTop = 0;
  }

  function goToDetailPage(page) {
    if (!detailView) return;
    const pages = Math.max(1, Math.ceil(detailView.records.length / detailPageSize));
    if (Number.isInteger(page)) detailView.page = Math.min(Math.max(page, 1), pages);
    renderDetails();
  }

  function addAnalysisButton(row, scope, label, errors) {
    const cell = row.insertCell();
    if (!errors) {
      cell.textContent = "—";
      return;
    }
    const button = dashboardText("button", "btn btn-outline btn-sm", "查看错分");
    button.type = "button";
    button.setAttribute("aria-label", `查看「${label}」的错分`);
    button.addEventListener("click", () => {
      elements.Match.value = "";
      elements.Scope.value = scope;
      elements.Filter.value = scope.startsWith("root:") ? "root-error" : "incorrect";
      renderDiagnosis();
      elements.Diagnosis.scrollIntoView({ block: "nearest" });
      elements.Scope.focus({ preventScroll: true });
    });
    cell.append(button);
  }

  function renderRootCategories(rootCategories) {
    const ranked = [...rootCategories].map(([label, { total, samples }]) => {
      const stats = sampleStats(samples);
      const errors = stats.count - stats.unmatched - stats.firstCorrect;
      return { label, total, ...stats, errors, rate: stats.processed ? errors / stats.processed : -1 };
    });
    ranked.sort((a, b) => b.rate - a.rate || b.errors - a.errors || collator.compare(a.label, b.label));
    elements.RootRows.replaceChildren();
    for (const { label, processed, total, firstCorrect, acceptedFirstCorrect, errors, failed } of ranked) {
      const row = elements.RootRows.insertRow();
      appendCell(row, label);
      for (const value of [`${processed} / ${total}`, firstCorrect, errors, failed,
        percent(firstCorrect, processed), percent(errors, processed), percent(acceptedFirstCorrect, processed)]) {
        appendCell(row, value).classList.add("num");
      }
      addAnalysisButton(row, `root:${label}`, label, errors);
    }
  }

  function renderCategories(run, records) {
    const categories = new Map();
    const rootCategories = new Map();
    for (const path of run.mapping.keys()) categories.set(path, []);
    for (const result of records) {
      categories.get(result.folder).push(result);
    }
    elements.CategoryRows.replaceChildren();
    for (const [path, samples] of categories) {
      const row = elements.CategoryRows.insertRow();
      const folder = folders.get(path);
      const { processed, count, correct, firstCorrect, secondCorrect, secondCount, failed, unmatched } = sampleStats(samples);
      const successful = samples.filter(({ state }) => state !== "failed");
      const expected = run.mapping.get(path);
      const root = rootLabel(expected);
      if (!rootCategories.has(root)) rootCategories.set(root, { total: 0, samples: [] });
      const rootCategory = rootCategories.get(root);
      rootCategory.total += folder.count;
      for (const sample of samples) rootCategory.samples.push(sample);
      appendFolderCell(row, path, folder);
      appendCell(row, expected);
      for (const value of [`${processed} / ${folder.count}`, percent(firstCorrect, processed),
        percent(secondCorrect, secondCount), percent(correct, processed), failed,
        milliseconds(timings(successful.map(requestLatency)).p50)]) {
        appendCell(row, value).classList.add("num");
      }
      addAnalysisButton(row, `folder:${path}`, expected, count - unmatched - correct);
    }
    renderRootCategories(rootCategories);
    return rootCategories;
  }

  function renderScope(run, rootCategories) {
    const previous = elements.Scope.value;
    const options = [["", "全部类别"]];
    for (const label of [...rootCategories.keys()].sort(collator.compare)) {
      options.push([`root:${label}`, `一级 · ${label}`]);
    }
    for (const [path, expected] of run.mapping) {
      options.push([`folder:${path}`, `目录 · ${expected === path.split("/").join(" / ") ? expected : path}`]);
    }
    elements.Scope.replaceChildren();
    for (const [key, label] of options) elements.Scope.add(new Option(label, key));
    elements.Scope.value = options.some(([key]) => key === previous) ? previous : "";
  }

  function renderStages(records) {
    const successful = records.filter(({ state, reused }) => state !== "failed" && !reused);
    elements.StageRows.replaceChildren();
    const stages = isGallery() ? [["fetch", "图片下载"], ...latencyStages] : latencyStages;
    for (const [key, name] of stages) {
      const latency = timings(successful.map((record) => record.latency?.[key]));
      const row = elements.StageRows.insertRow();
      appendCell(row, name);
      for (const value of [latency.mean, latency.p50, latency.p95]) {
        appendCell(row, milliseconds(value)).classList.add("num");
      }
    }
  }

  function renderDiagnosis() {
    const run = selectedRun();
    if (!run) return;
    const crossOnly = elements.Scope.value.startsWith("root:");
    const records = run.records.filter((result) => result && inSelectedScope(result));
    const { count, correct, firstCorrect, secondCorrect, secondCount, failed, unmatched } = sampleStats(records);
    const firstErrors = count - unmatched - firstCorrect;
    elements.DiagnosisNote.textContent = `已处理 ${records.length} 张 · 请求失败 ${failed} 张 · 未命中 ${unmatched} 张 · 跨一级错分 ${firstErrors} 张`
      + ` · 一级正确、下级错分 ${firstCorrect - correct} 张`
      + (secondCount ? ` · 二级命中率 ${percent(secondCorrect, secondCount)}` : "");
    const pairs = new Map();
    for (const result of records) {
      if (!isMisclassified(result) || (crossOnly && result.firstCorrect)) continue;
      const { state } = result;
      const expected = crossOnly ? rootLabel(result.expected) : result.expected;
      const names = [...result.matches.keys()];
      const destinations = crossOnly ? [...new Set(names.map(rootLabel))] : names;
      const prediction = destinations.sort(collator.compare).join("、");
      const key = JSON.stringify([expected, prediction, state]);
      if (!pairs.has(key)) pairs.set(key, { expected, prediction, state, count: 0 });
      pairs.get(key).count += 1;
    }
    elements.ConfusionRows.replaceChildren();
    if (!pairs.size) {
      const message = crossOnly ? "当前一级类别没有跨一级错分。" : "当前范围没有错分。";
      appendCell(elements.ConfusionRows.insertRow(), message).colSpan = 3;
    }
    for (const { expected, prediction, state, count } of [...pairs.values()].sort((a, b) => b.count - a.count)) {
      const row = elements.ConfusionRows.insertRow();
      appendCell(row, `${expected} → ${prediction}`);
      appendCell(row, resultLabels[state]);
      appendCell(row, count).classList.add("num");
    }
    renderDetails();
  }

  function expandedPaths(paths) {
    return new Set([...paths, ...ancestorPaths(paths)]);
  }

  function renderQuality(run) {
    show(elements.QualityPanel, run.multiLabel);
    if (!run.multiLabel) return;
    const rows = new Map(run.labels.map((path) => [path, { tp: 0, fp: 0, fn: 0 }]));
    let evaluated = 0;
    const seen = new Set();
    for (const record of run.records) {
      if (!record) continue;
      const labels = run.annotations ? run.annotations.get(record.path) : record.expected && [record.expected];
      if (!labels || seen.has(record.path)) continue;
      seen.add(record.path);
      evaluated++;
      const truth = expandedPaths(labels);
      const matches = expandedPaths([...(record.matches?.keys() ?? [])]);
      for (const path of truth) {
        if (matches.has(path)) rows.get(path).tp++;
        else rows.get(path).fn++;
      }
      for (const path of matches) {
        if (!truth.has(path) && rows.has(path)) rows.get(path).fp++;
      }
    }
    show(elements.ResetAnnotations, Boolean(run.annotations));
    show(elements.QualityTable, evaluated > 0);
    elements.QualityRows.replaceChildren();
    if (!evaluated) {
      elements.QualityNote.textContent = "图库需要独立标注。下载模板，逐图填写全部适用的类别路径，再导入 JSON 文件。";
      return;
    }
    let passed = 0;
    for (const [path, { tp, fp, fn }] of rows) {
      const enough = tp + fp > 0 && tp + fn > 0;
      const ok = enough && tp / (tp + fp) >= 0.9 && tp / (tp + fn) >= 0.9;
      if (ok) passed++;
      const row = elements.QualityRows.insertRow();
      for (const value of [path, tp + fn, tp, fp, fn, percent(tp, tp + fp), percent(tp, tp + fn),
        percent(2 * tp, 2 * tp + fp + fn), enough ? (ok ? "是" : "否") : "缺少数据"]) {
        appendCell(row, value);
      }
    }
    const source = run.annotations ? run.annotationSource : "目录标签估算，缺失的其他有效标签可能被计为误报";
    elements.QualityNote.textContent = `${source} · 已统计 ${evaluated} 条路径 · 两项均达 90% 的类别 ${passed} / ${rows.size} · 失败图片计入已知正类漏报`;
  }

  function downloadTemplate() {
    const run = selectedRun();
    const paths = new Set(run.records.filter(Boolean).map((record) => record.path));
    const items = [...paths].map((path) => ({ path, labels: null }));
    const content = JSON.stringify({ categories: run.labels, items }, null, 2);
    const link = document.createElement("a");
    link.download = "多标签人工标注.json";
    link.href = URL.createObjectURL(new Blob([content], { type: "application/json" }));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  async function importAnnotations() {
    const run = selectedRun();
    const file = elements.Annotations.files[0];
    elements.Annotations.value = "";
    if (!run || !file) return;
    try {
      const { items, categories, source } = JSON.parse((await file.text()).replace(/^\uFEFF/, ""));
      const candidates = new Set(run.labels);
      if (!Array.isArray(items) || !Array.isArray(categories) || new Set(categories).size !== candidates.size
          || categories.some((path) => !candidates.has(path))) throw new Error("请使用当前候选分类的标注模板。");
      const paths = new Set(run.records.filter(Boolean).map((record) => record.path));
      const annotations = new Map();
      for (const { path, labels } of items) {
        if (!paths.delete(path)) throw new Error(`重复或未知图片路径 ${path}`);
        if (labels === null) continue;
        if (!Array.isArray(labels) || labels.some((label) => !candidates.has(label))) {
          throw new Error(`请检查 ${path} 的标签，需填写候选类别完整路径数组。`);
        }
        annotations.set(path, labels);
      }
      if (!annotations.size) throw new Error("模板中尚无标注。请把 labels 填成数组，空数组代表确认无匹配类别。");
      run.annotations = annotations;
      run.annotationSource = source === "ai_reference" ? "AI 参考标注，待人工复核" : "已导入标注";
      if (selectedRun() === run) renderQuality(run);
    } catch (error) {
      if (selectedRun() === run) elements.QualityNote.textContent = `导入失败，保留原统计。${error.message}`;
    }
  }

  function renderSelectedRun() {
    const run = selectedRun();
    if (!run) {
      detailView = null;
      for (const table of [elements.RootRows, elements.CategoryRows, elements.StageRows, elements.ConfusionRows, elements.DetailRows]) {
        table.replaceChildren();
      }
      return;
    }
    const records = run.records.filter(Boolean);
    const counts = new Map(run.labels.map((path) => [path, 0]));
    for (const record of records) {
      for (const path of record.matches?.keys() ?? []) counts.set(path, (counts.get(path) ?? 0) + 1);
    }
    elements.Match.replaceChildren(new Option("全部命中类别", ""));
    for (const [path, count] of counts) elements.Match.add(new Option(`${path}（${count} 张）`, path));
    renderQuality(run);
    renderStages(records);
    if (isGallery()) {
      renderDetails();
    } else {
      renderScope(run, renderCategories(run, records));
      renderDiagnosis();
    }
  }

  function renderResultDevices(preferred = elements.ResultDevice.value) {
    const options = [...runs.values()].filter((run) => run.endedAt != null && run.stats.processed > 0);
    show(elements.Results, options.length > 0);
    elements.ResultDevice.replaceChildren();
    for (const run of options) elements.ResultDevice.add(new Option(`${runName(run)} 结果`, run.key));
    elements.ResultDevice.value = options.some(({ key }) => key === preferred) ? preferred : options[0]?.key ?? "";
    renderSelectedRun();
  }

  function exportResults() {
    const run = selectedRun();
    if (!run) return;
    const headers = ["设备", "实际后端", "文件路径", "真实标签", "预测标签", "一级正确", "二级正确",
      "完整类别正确", "分类结果", "端到端耗时 (ms)", "服务端耗时 (ms)", "视觉推理耗时 (ms)", "错误",
      "分类方式", "低于阈值", "内容复用", "分类数量", "预测明细（路径、得分或归入来源）", "命中阈值", "标注来源", "标注路径（JSON）"];
    const rows = [headers];
    const correctText = (correct) => correct == null ? "" : correct ? "是" : "否";
    for (const result of run.records) {
      if (!result) continue;
      const predictions = [...(result.matches ?? [])];
      const paths = predictions.map(([path]) => path).join("\n");
      const details = predictions.map(([path, score]) => `${path}（${score ?? "子类归入"}）`).join("\n");
      rows.push([deviceNames[run.device], run.backend, result.path, result.expected, paths,
        correctText(result.firstCorrect), correctText(result.secondCorrect),
        correctText(!result.expected || result.state === "failed" ? null : result.state === "correct"), resultLabels[result.state],
        result.clientMs?.toFixed(2), result.latency?.total, result.latency?.vision, result.error,
        strategyNames[run.key] ?? "候选标签（多标签）", correctText(result.unknown), correctText(result.reused),
        result.matches?.size, details, run.threshold ?? "服务默认", run.annotationSource ?? "", JSON.stringify(run.annotations?.get(result.path))]);
    }
    function csvCell(value) {
      const text = String(value ?? "");
      const safe = /^[\t\r\n]|^\s*[=+\-@]/.test(text) ? `'${text}` : text;
      return `"${safe.replaceAll('"', '""')}"`;
    }
    const csv = "\uFEFF" + rows.map((row) => row.map(csvCell).join(",")).join("\r\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const download = document.createElement("a");
    download.href = url;
    download.download = `图片分类评测-${run.key}.csv`;
    download.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function runEvaluation(event) {
    event.preventDefault();
    if (controller || scanning || !images.length) return;
    if (location.protocol === "file:") {
      status("请通过本地报告服务器（默认端口 8899）打开页面并运行评测。", true);
      return;
    }
    let plan;
    try {
      plan = getPlan();
    } catch (error) {
      if (error.message.startsWith("请为「")) elements.Mapping.open = true;
      status(error.message, true);
      return;
    }

    clearProgress();
    controller = new AbortController();
    const { signal } = controller;
    let run;
    updateControls();
    renderMapping();
    status("正在连接分类服务…");
    try {
      const runtime = await prepareDevice(plan.device, signal);
      if (signal.aborted) {
        status("已停止评测。");
        return;
      }
      const backend = runtime.runtime_backend;
      if (plan.descriptions && !runtime.label_descriptions && backend !== "torch-chinese-clip-cpu") {
        const ready = await fetchJson("readyz", { signal, cache: "no-store" });
        if (!ready.label_descriptions) throw new Error("当前服务尚未支持分类描述，请重启新版分类服务。");
      }
      let taxonomy = null;
      if (plan.useSjh) {
        const response = await fetch("./sjh_36_v1.json", { signal, cache: "no-store" });
        if (!response.ok) throw new Error("无法读取宋建辉 36 类配置。");
        taxonomy = await response.json();
        const paths = new Set(taxonomy.categories.map((c) => [c.parent_name, c.name].filter(Boolean).join(" / ")));
        if (paths.size !== plan.labels.length || !plan.labels.every((label) => paths.has(label))) {
          throw new Error("此分类方式需要与已注册的宋建辉 36 类完全一致的候选标签。");
        }
      }
      if (plan.fixedRoots && !runtime.fixed_roots_available) {
        throw new Error("本地服务尚未提供固定类目模型，请检查 CPU 配置和模型文件。");
      }
      elements.Backend.className = `badge badge-${plan.device === "cpu" ? "cpu" : "gpu"}`;
      elements.Backend.textContent = backend === "torch-chinese-clip-cpu" ? "Chinese-CLIP · CPU 试验" : backend;
      show(elements.Backend, true);
      elements.Progress.max = images.length;
      elements.Progress.value = 0;
      show(elements.Progress, true);
      status(`正在评测 0 / ${images.length} 张图片…`);

      plan.serialisedLabels = JSON.stringify(plan.labels);
      run = {
        key: taxonomy ? "cpu-sjh" : plan.fixedRoots ? "cpu-fixed" : plan.device,
        taxonomy, taxonomyVersion: null, labels: plan.labels, multiLabel: plan.multiLabel, threshold: plan.threshold,
        device: plan.device, backend, grouped: !isGallery() && backend === "openvino-int8-cpu", mapping: plan.mapping,
        records: new Array(images.length), state: "评测进行中", startedAt: performance.now(), endedAt: null,
        stats: emptyStats(), timingSnapshots: new Map(),
      };
      runs.set(run.key, run);
      gallery.start(run, images);
      renderOverview();
      renderResultDevices();

      if (plan.multiLabel && runtime.adaptive_multilabel) {
        status(`正在准备 ${plan.labels.length} 个候选标签…`);
        const start = performance.now();
        await fetchJson("prepare-labels", { method: "POST", signal,
          headers: { ...browserHeader, "Content-Type": "application/json" },
          body: JSON.stringify({ labels: plan.labels, descriptions: plan.descriptions, threshold: plan.threshold }) });
        run.preparationMs = performance.now() - start;
        status(`正在评测 0 / ${images.length} 张图片…`);
      }
      const uploads = scheduleUploads(run.grouped);
      const reuseScope = run.grouped
        ? Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("")
        : null;
      let lastUpdate = run.startedAt;
      let runtimeError = "";
      async function evaluateImage(index, scope) {
        const image = images[index];
        const { path, folder } = image;
        const expected = plan.mapping.get(folder);
        const startedAt = performance.now();
        try {
          const data = await classify(image, plan, run, scope, signal);
          if (signal.aborted) return;
          if (data?.runtime_backend !== backend) {
            runtimeError = `推理后端发生变化（${data?.runtime_backend ?? "未知"}），评测已停止。`;
            controller.abort();
            return;
          }
          if (taxonomy) {
            run.taxonomyVersion ??= data.taxonomy_version;
            if (data.taxonomy_id !== taxonomy.taxonomy_id || data.taxonomy_version !== run.taxonomyVersion) {
              runtimeError = "评测期间类目版本已更改，请重新开始评测。";
              controller.abort();
              return;
            }
          }
          const matches = matchedLabels(data, run);
          const meta = data.image_meta;
          const aspectRatio = meta?.width && meta?.height ? meta.width / meta.height : 1;
          run.records[index] = { path, folder, expected, matches, aspectRatio, unknown: data.is_unknown, reused: data.reused,
            ...compareLabels(expected, matches),
            clientMs: performance.now() - startedAt, latency: data.latency_ms };
        } catch (error) {
          if (signal.aborted) return;
          if (error.code === "ERR_EVALUATION_RUNTIME_CHANGED" || error.code === "ERR_FIXED_ROOTS_UNAVAILABLE"
              || (taxonomy && error.code === "ERR_TAXONOMY_NOT_FOUND")) {
            runtimeError = error.message;
            controller.abort();
            return;
          }
          run.records[index] = { path, folder, expected, state: "failed",
            clientMs: performance.now() - startedAt, error: error.message };
        }
        const record = run.records[index];
        countSample(run.stats, record);
        if (record.matches && !run.multiLabel) {
          record.parents = [...ancestorPaths(record.matches.keys())];
        }
        gallery.add(index, record);
        const completed = run.stats.processed;
        elements.Progress.value = completed;
        if (performance.now() - lastUpdate >= 250) {
          lastUpdate = performance.now();
          status(`正在评测 ${completed} / ${images.length} 张图片…`);
          renderOverview();
        }
      }
      async function worker() {
        for (const group of uploads) {
          if (signal.aborted) return;
          if (Array.isArray(group)) {
            for (const index of group) {
              if (signal.aborted) return;
              await evaluateImage(index, reuseScope);
            }
          } else {
            await evaluateImage(group, null);
          }
        }
      }
      await Promise.all(Array.from({ length: concurrencyFor(plan.device) }, worker));
      run.endedAt = performance.now();
      run.state = signal.aborted ? "已停止 · 部分结果" : "评测完成";
      const summary = `已处理 ${run.stats.processed} / ${images.length} 张图片`;
      status(runtimeError ? `${runtimeError} ${summary}` : `${signal.aborted ? "已停止" : "评测完成"} · ${summary}`,
        Boolean(runtimeError));
    } catch (error) {
      if (run) run.state = "评测中断";
      if (signal.aborted) status("已停止评测。");
      else status(error.message, true);
    } finally {
      if (run) {
        run.endedAt ??= performance.now();
        gallery.render();
        renderOverview();
        renderResultDevices(run.key);
      }
      controller = null;
      elements.Stop.disabled = false;
      updateControls();
      renderMapping();
    }
  }

  elements.Source.addEventListener("change", () => {
    const useGallery = isGallery();
    show(elements.LocalPanel, !useGallery);
    show(elements.GalleryPanel, useGallery);
    for (const panel of [elements.UseFolders, elements.RootPanel, elements.CategoryPanel, elements.AccuracyNote, elements.Diagnosis]) {
      show(panel, !useGallery);
    }
    for (const option of elements.Filter.options) option.hidden = useGallery && !["all", "failed", "unmatched"].includes(option.value);
    resetDataset();
  });
  elements.GalleryId.addEventListener("input", resetDataset);
  elements.Lookup.addEventListener("click", lookupGallery);
  elements.AddLabel.addEventListener("click", addManualLabel);
  for (const [input, action] of [[elements.GalleryId, lookupGallery], [elements.NewLabel, addManualLabel]]) {
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.isComposing) {
        event.preventDefault();
        action();
      }
    });
  }
  elements.ChooseFolder.addEventListener("click", () => elements.Files.click());
  elements.Files.addEventListener("change", readFolder);
  elements.Descriptions.addEventListener("input", clearResults);
  elements.Labels.addEventListener("input", () => {
    clearResults();
    renderMapping();
  });
  for (const device of devices) device.addEventListener("change", () => {
    clearProgress();
    updateControls();
    renderMapping();
  });
  elements.Strategy.addEventListener("change", () => {
    clearProgress();
    updateControls();
    renderMapping();
  });
  elements.Threshold.addEventListener("input", clearResults);
  elements.Match.addEventListener("change", renderDetails);
  elements.UseFolders.addEventListener("click", () => {
    try {
      if (!addFolderLabels()) return;
    } catch (error) {
      status(error.message, true);
      return;
    }
    clearResults();
    renderMapping();
  });
  elements.Form.addEventListener("submit", runEvaluation);
  elements.Stop.addEventListener("click", () => {
    controller?.abort();
    elements.Stop.disabled = true;
  });
  elements.LatencyScope.addEventListener("change", () => {
    renderOverview();
    renderSelectedRun();
  });
  elements.ResultDevice.addEventListener("change", renderSelectedRun);
  elements.Scope.addEventListener("change", () => {
    elements.Filter.value = elements.Scope.value.startsWith("root:") ? "root-error" : "all";
    renderDiagnosis();
  });
  elements.Template.addEventListener("click", downloadTemplate);
  elements.Import.addEventListener("click", () => elements.Annotations.click());
  elements.Annotations.addEventListener("change", importAnnotations);
  elements.ResetAnnotations.addEventListener("click", () => {
    const run = selectedRun();
    delete run.annotations;
    delete run.annotationSource;
    renderQuality(run);
  });
  elements.Export.addEventListener("click", exportResults);
  elements.Filter.addEventListener("change", renderDetails);
  elements.DetailPrevious.addEventListener("click", () => goToDetailPage(detailView.page - 1));
  elements.DetailNext.addEventListener("click", () => goToDetailPage(detailView.page + 1));
  elements.DetailPage.addEventListener("change", () => goToDetailPage(elements.DetailPage.valueAsNumber));
})();

