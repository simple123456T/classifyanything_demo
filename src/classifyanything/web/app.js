// ClassifyAnything Interactive Demo Console (Zero-Build ES6)

const state = {
  mode: "taxonomy", // "taxonomy" | "adhoc"
  activeDevice: null,
  availableDevices: [],
  switchingDevice: false,
  taxonomies: [],
  currentTaxonomy: null,
  datasetHierarchy: {},
  samples: [],
  selectedSample: null,
};

const $ = (id) => document.getElementById(id);

async function apiFetch(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.message || data.detail || `HTTP ${resp.status}`);
  }
  return data;
}

// ---------- Runtime Health, Device Switch & Cache Status ----------
function renderDeviceSwitch() {
  const btnCuda = $("btnDeviceCuda");
  const btnCpu = $("btnDeviceCpu");
  if (!btnCuda || !btnCpu) return;

  const hasCuda = state.availableDevices.includes("cuda");
  const hasCpu = state.availableDevices.includes("cpu");
  btnCuda.classList.toggle("active", state.activeDevice === "cuda");
  btnCpu.classList.toggle("active", state.activeDevice === "cpu");
  btnCuda.disabled = state.switchingDevice || !hasCuda;
  btnCpu.disabled = state.switchingDevice || !hasCpu;
  btnCuda.title = hasCuda
    ? "切换至 GPU 推理（ORT CUDA Graph FP16 + 自适应 P-State 保活）"
    : "当前主机未检测到可用 CUDA GPU";
  btnCpu.title = "切换至纯 CPU 推理（OpenVINO INT8，零降频抖动）";
}

async function switchInferenceDevice(targetDevice) {
  if (state.switchingDevice || targetDevice === state.activeDevice) return;
  state.switchingDevice = true;
  renderDeviceSwitch();

  const pill = $("pillStatus");
  const label = targetDevice === "cuda" ? "GPU (CUDA Graph FP16)" : "CPU (OpenVINO INT8)";
  pill.textContent = `切换至 ${label}...`;
  pill.className = "pill pill-warn";

  try {
    const res = await apiFetch("/v1/runtime/device", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device: targetDevice }),
    });
    state.activeDevice = res.active_device;
    state.availableDevices = res.available_devices || state.availableDevices;
    await refreshStatus();
    const pillNow = $("pillStatus");
    const modeTag = res.cached ? "热切换" : "首次加载";
    pillNow.textContent = `READY (${modeTag} ${res.switch_ms}ms)`;
    pillNow.className = "pill pill-ok";
  } catch (err) {
    alert(`切换推理设备失败: ${err.message}`);
    await refreshStatus();
  } finally {
    state.switchingDevice = false;
    renderDeviceSwitch();
  }
}

async function refreshStatus() {
  try {
    const info = await apiFetch("/readyz");
    const pill = $("pillStatus");
    pill.textContent = info.status === "ready" ? "READY (预热完成)" : "WARMING UP";
    pill.className = "pill " + (info.status === "ready" ? "pill-ok" : "pill-warn");

    state.activeDevice = info.active_device || (String(info.runtime_backend || "").includes("cuda") ? "cuda" : "cpu");
    state.availableDevices = Array.isArray(info.available_devices)
      ? info.available_devices
      : (info.cuda_available ? ["cuda", "cpu"] : ["cpu"]);
    renderDeviceSwitch();

    const kaTag = info.gpu_keepalive_active ? " · 保活ON" : "";
    $("pillBackend").textContent = `Backend: ${info.runtime_backend}${kaTag}`;
    $("pillModel").textContent = `Model: ${info.model_id}`;
    const c = info.cache || {};
    const hitPct = ((c.embedding_cache_hit_rate || 0) * 100).toFixed(0);
    $("pillCache").textContent = `3KB向量缓存: ${c.embedding_cache_entries || 0} (命中率 ${hitPct}%)`;
  } catch (err) {
    $("pillStatus").textContent = "未连接";
    $("pillStatus").className = "pill pill-warn";
  }
}

// ---------- Taxonomy Workbench ----------
async function loadTaxonomies(selectId = null) {
  try {
    state.taxonomies = await apiFetch("/v1/taxonomies");
    const sel = $("taxonomySelect");
    sel.innerHTML = "";
    if (!state.taxonomies.length) {
      sel.innerHTML = `<option value="">(暂无托管类目，请点击右侧“40类预设”或新建)</option>`;
      state.currentTaxonomy = null;
      renderTaxonomyPreview();
      return;
    }
    for (const t of state.taxonomies) {
      const opt = document.createElement("option");
      opt.value = t.taxonomy_id;
      opt.textContent = `${t.name} (${t.category_count}类 · v${t.version})`;
      sel.appendChild(opt);
    }
    const targetId = selectId && state.taxonomies.some((x) => x.taxonomy_id === selectId)
      ? selectId
      : state.taxonomies[0].taxonomy_id;
    sel.value = targetId;
    await loadTaxonomyDetail(targetId);
  } catch (err) {
    $("taxonomyMeta").textContent = `加载类目失败: ${err.message}`;
  }
}

async function loadTaxonomyDetail(taxId) {
  if (!taxId) return;
  try {
    state.currentTaxonomy = await apiFetch(`/v1/taxonomies/${encodeURIComponent(taxId)}`);
    renderTaxonomyPreview();
  } catch (err) {
    $("taxonomyMeta").textContent = `读取详情失败: ${err.message}`;
  }
}

function renderTaxonomyPreview() {
  const t = state.currentTaxonomy;
  const preview = $("taxonomyCategoryPreview");
  preview.innerHTML = "";
  if (!t) {
    $("taxonomyMeta").textContent = "尚未加载托管类目体系";
    return;
  }
  $("taxonomyMeta").textContent = `ID: ${t.taxonomy_id} | 版本: v${t.version} | 类目数: ${t.category_count} | 默认阈值: ${t.default_threshold}`;
  for (const c of t.categories) {
    const span = document.createElement("span");
    span.className = "cat-chip";
    span.title = c.aliases?.length ? `别名: ${c.aliases.join(", ")}` : c.name;
    span.innerHTML = c.parent_name
      ? `<span class="parent-tag">${c.parent_name}</span>${c.name}`
      : c.name;
    preview.appendChild(span);
  }
}

function loadCurrentIntoEditor() {
  const t = state.currentTaxonomy;
  if (!t) return;
  $("editTaxId").value = t.taxonomy_id;
  $("editTaxName").value = t.name;
  const lines = t.categories.map((c) => {
    const parts = [c.name];
    parts.push(c.parent_name || "");
    parts.push((c.aliases || []).join(", "));
    if (c.threshold !== null && c.threshold !== undefined) parts.push(String(c.threshold));
    return parts.join(" | ").replace(/(\s*\|\s*)+$/, "");
  });
  $("editTaxLines").value = lines.join("\n");
  $("taxonomyEditorBox").open = true;
}

async function saveTaxonomyFromEditor() {
  const taxId = $("editTaxId").value.trim() || `custom_${Date.now().toString(36)}`;
  const name = $("editTaxName").value.trim() || taxId;
  const rawLines = $("editTaxLines").value.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (!rawLines.length) {
    $("taxEditorMsg").textContent = "请至少输入一行类目名称";
    return;
  }
  const categories = rawLines.map((line, idx) => {
    const parts = line.split("|").map((p) => p.trim());
    const catName = parts[0];
    const parentName = parts[1] || null;
    const aliases = parts[2] ? parts[2].split(/[,，]/).map((a) => a.trim()).filter(Boolean) : [];
    const threshold = parts[3] && !Number.isNaN(Number(parts[3])) ? Number(parts[3]) : null;
    return {
      id: `cat_${String(idx + 1).padStart(2, "0")}`,
      name: catName,
      parent_id: parentName,
      parent_name: parentName,
      aliases,
      threshold,
    };
  });

  $("taxEditorMsg").textContent = "正在编译类目文本向量矩阵并原子发布...";
  try {
    const saved = await apiFetch("/v1/taxonomies", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        taxonomy_id: taxId,
        name,
        default_threshold: Number($("paramThreshold").value),
        categories,
      }),
    });
    $("taxEditorMsg").textContent = `发布成功！版本 v${saved.version}，编译 ${saved.category_count} 个类目耗时 ${saved.compile_ms} ms`;
    await loadTaxonomies(saved.taxonomy_id);
    await refreshStatus();
  } catch (err) {
    $("taxEditorMsg").textContent = `发布失败: ${err.message}`;
  }
}

// ---------- Local 662-Image Dataset Browser ----------
async function loadDatasetSummary() {
  try {
    const summary = await apiFetch("/v1/demo/dataset/summary");
    $("datasetTotalCount").textContent = String(summary.total_images || 0);
    state.datasetHierarchy = summary.hierarchy || {};
    const parentSel = $("filterParent");
    parentSel.innerHTML = `<option value="">全部一级大类 (${summary.parent_count || 0})</option>`;
    for (const p of Object.keys(state.datasetHierarchy)) {
      const opt = document.createElement("option");
      opt.value = p;
      opt.textContent = p;
      parentSel.appendChild(opt);
    }
    updateLeafOptions();
    await loadSamples();
  } catch (err) {
    $("sampleGallery").innerHTML = `<div class="hint">未检测到本地测试集 (${err.message})</div>`;
  }
}

function updateLeafOptions() {
  const parent = $("filterParent").value;
  const leafSel = $("filterLeaf");
  leafSel.innerHTML = `<option value="">全部二级子类</option>`;
  const leaves = parent
    ? (state.datasetHierarchy[parent] || [])
    : Object.values(state.datasetHierarchy).flat();
  for (const item of leaves) {
    const opt = document.createElement("option");
    opt.value = item.leaf;
    opt.textContent = `${item.leaf} (${item.count})`;
    leafSel.appendChild(opt);
  }
}

async function loadSamples() {
  const p = $("filterParent").value;
  const l = $("filterLeaf").value;
  const qs = new URLSearchParams({ limit: "24", random_order: "true" });
  if (p) qs.set("parent_category", p);
  if (l) qs.set("leaf_category", l);
  const data = await apiFetch(`/v1/demo/dataset/samples?${qs.toString()}`);
  state.samples = data.items || [];
  renderSampleGallery();
}

function renderSampleGallery() {
  const box = $("sampleGallery");
  box.innerHTML = "";
  if (!state.samples.length) {
    box.innerHTML = `<div class="hint">当前筛选无样本</div>`;
    return;
  }
  for (const s of state.samples) {
    const card = document.createElement("div");
    card.className = "sample-card";
    const extText = s.file_ext || "(无后缀)";
    card.innerHTML = `
      <span class="ext-badge">${extText}</span>
      <img src="${s.image_url}" loading="lazy" alt="${s.leaf_category}" />
      <div class="card-info" title="${s.parent_category} / ${s.leaf_category} (${Math.round(s.size_bytes / 1024)} KB)">
        ${s.parent_category}/${s.leaf_category}
      </div>
    `;
    card.addEventListener("click", () => {
      document.querySelectorAll(".sample-card.selected").forEach((el) => el.classList.remove("selected"));
      card.classList.add("selected");
      state.selectedSample = s;
      $("imageUrlInput").value = s.image_url;
      classifyCurrentUrl(false);
    });
    box.appendChild(card);
  }
}

// ---------- Classification Requests ----------
function getCommonClassifyParams() {
  const params = {
    top_k: Number($("paramTopK").value),
    threshold: Number($("paramThreshold").value),
    multi_label: $("paramMultiLabel").checked,
    use_embedding_cache: $("paramUseCache").checked,
  };
  if (state.mode === "taxonomy") {
    const tid = $("taxonomySelect").value;
    if (!tid) throw new Error("请先选择或创建托管类目体系，或切换到“临时动态标签”模式");
    params.taxonomy_id = tid;
  } else {
    const labels = $("adhocLabelsInput").value
      .split(/[,，\r\n]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (!labels.length) throw new Error("请输入至少一个临时自定义类目名称");
    params.labels = labels;
  }
  return params;
}

async function classifyCurrentUrl(compareColdWarm = false) {
  const url = $("imageUrlInput").value.trim();
  if (!url) {
    alert("请输入图片 URL 或点击下方测试样本");
    return;
  }
  let params;
  try {
    params = getCommonClassifyParams();
  } catch (e) {
    alert(e.message);
    return;
  }

  $("coldWarmCompare").classList.add("hidden");
  try {
    if (compareColdWarm) {
      await apiFetch("/v1/cache/embeddings/clear", { method: "POST" });
      const coldRes = await apiFetch("/v1/classify/url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...params, image_url: url, use_embedding_cache: true }),
      });
      const warmRes = await apiFetch("/v1/classify/url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...params, image_url: url, use_embedding_cache: true }),
      });
      renderResult(coldRes, url, state.selectedSample);
      const cmp = $("coldWarmCompare");
      const speedup = (coldRes.latency_ms.total / Math.max(warmRes.latency_ms.total, 0.05)).toFixed(1);
      cmp.textContent = `冷/热双测对比：首次冷图 = ${coldRes.latency_ms.total.toFixed(2)} ms (fetch ${coldRes.latency_ms.fetch} + decode ${coldRes.latency_ms.decode} + vision ${coldRes.latency_ms.vision})  ->  二次 3KB 向量缓存命中 = ${warmRes.latency_ms.total.toFixed(2)} ms (加速 ${speedup}x)`;
      cmp.classList.remove("hidden");
    } else {
      const res = await apiFetch("/v1/classify/url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...params, image_url: url }),
      });
      const matchedSample = state.selectedSample && state.selectedSample.image_url === url
        ? state.selectedSample
        : null;
      renderResult(res, url, matchedSample);
    }
    await refreshStatus();
  } catch (err) {
    alert(`分类失败: ${err.message}`);
  }
}

async function classifyLocalFile(file) {
  let params;
  try {
    params = getCommonClassifyParams();
  } catch (e) {
    alert(e.message);
    return;
  }
  const fd = new FormData();
  fd.append("file", file);
  if (params.taxonomy_id) fd.append("taxonomy_id", params.taxonomy_id);
  if (params.labels) fd.append("labels", JSON.stringify(params.labels));
  fd.append("top_k", String(params.top_k));
  fd.append("threshold", String(params.threshold));
  fd.append("multi_label", String(params.multi_label));

  const previewUrl = URL.createObjectURL(file);
  $("coldWarmCompare").classList.add("hidden");
  try {
    const res = await apiFetch("/v1/classify/file", { method: "POST", body: fd });
    renderResult(res, previewUrl, null);
    await refreshStatus();
  } catch (err) {
    alert(`文件分类失败: ${err.message}`);
  }
}

async function runBatchDemo() {
  let params;
  try {
    params = getCommonClassifyParams();
  } catch (e) {
    alert(e.message);
    return;
  }
  const count = Number($("batchCountSelect").value);
  $("batchStats").textContent = "正在并发拉图并批量推理...";
  try {
    const sampleResp = await apiFetch(`/v1/demo/dataset/samples?limit=${count}&random_order=true`);
    const sampleItems = sampleResp.items || [];
    if (!sampleItems.length) {
      $("batchStats").textContent = "本地测试库为空";
      return;
    }
    const sampleMap = Object.fromEntries(sampleItems.map((s) => [String(s.id), s]));
    const batchResp = await apiFetch("/v1/classify/batch-urls", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...params,
        items: sampleItems.map((s) => ({ record_id: String(s.id), image_url: s.image_url })),
      }),
    });

    let leafHit = 0;
    let parentHit = 0;
    const grid = $("batchGrid");
    grid.innerHTML = "";
    for (const r of batchResp.results) {
      const gt = sampleMap[r.record_id];
      const top1 = r.ok && r.predictions?.length ? r.predictions[0] : null;
      const isLeafOk = gt && top1 && top1.name === gt.leaf_category;
      const isParentOk = gt && top1 && top1.parent_name === gt.parent_category;
      if (isLeafOk) leafHit++;
      if (isParentOk) parentHit++;

      const card = document.createElement("div");
      card.className = "batch-card";
      const predLabel = top1
        ? `${top1.parent_name ? top1.parent_name + "/" : ""}${top1.name} (${(top1.score * 100).toFixed(1)}%)`
        : (r.error || "Unknown");
      const statusCls = isLeafOk ? "match-ok" : (isParentOk ? "match-ok" : "match-miss");
      const statusTxt = isLeafOk ? "子类命中" : (isParentOk ? "大类命中" : `真值: ${gt?.leaf_category || "-"}`);
      card.innerHTML = `
        <img src="${r.image_url}" loading="lazy" />
        <div class="batch-card-body">
          <div class="batch-card-pred">${predLabel}</div>
          <div class="batch-card-meta">
            <span class="${statusCls}">${statusTxt}</span>
            <span>${r.ok ? r.latency_ms.total.toFixed(1) + "ms" : "ERR"}</span>
          </div>
        </div>
      `;
      grid.appendChild(card);
    }

    const n = Math.max(batchResp.succeeded, 1);
    $("batchStats").textContent =
      `完成 ${batchResp.succeeded}/${batchResp.total_items} 张 | 批次总耗时 ${batchResp.batch_total_ms.toFixed(1)} ms | 均摊 ${batchResp.avg_ms_per_item.toFixed(2)} ms/张 | 大类Top1 ${(parentHit * 100 / n).toFixed(0)}% | 子类Top1 ${(leafHit * 100 / n).toFixed(0)}%`;
    await refreshStatus();
  } catch (err) {
    $("batchStats").textContent = `批量分类失败: ${err.message}`;
  }
}

// ---------- Result & 50ms Waterfall Renderer ----------
function renderResult(res, previewUrl, groundTruthSample) {
  $("resultEmpty").classList.add("hidden");
  $("resultContent").classList.remove("hidden");
  $("resultPreviewImg").src = previewUrl;

  const metaBox = $("resultImageMeta");
  metaBox.innerHTML = "";
  const tags = [`后端: ${res.runtime_backend}`];
  if (res.image_meta) {
    tags.push(`格式: ${res.image_meta.format}`);
    tags.push(`原图: ${res.image_meta.width}x${res.image_meta.height}`);
    tags.push(`解码: ${res.image_meta.decoded_width}x${res.image_meta.decoded_height}`);
    tags.push(`${res.image_meta.decoder_tier}`);
    tags.push(`${(res.image_meta.bytes_size / 1024).toFixed(1)} KB`);
  }
  for (const t of tags) {
    const el = document.createElement("span");
    el.className = "meta-tag";
    el.textContent = t;
    metaBox.appendChild(el);
  }

  const gtEl = $("resultGroundTruth");
  if (groundTruthSample) {
    const top1 = res.predictions?.[0];
    const hitLeaf = top1 && top1.name === groundTruthSample.leaf_category;
    const hitParent = top1 && top1.parent_name === groundTruthSample.parent_category;
    const badge = hitLeaf ? "[子类精准命中]" : (hitParent ? "[一级大类命中]" : "[未命中真值]");
    gtEl.textContent = `数据真值: ${groundTruthSample.parent_category} / ${groundTruthSample.leaf_category}  ${badge}`;
    gtEl.classList.remove("hidden");
  } else {
    gtEl.classList.add("hidden");
  }

  // SLA Waterfall
  const lat = res.latency_ms;
  $("slaTotalMs").textContent = `${lat.total.toFixed(2)} ms`;
  const pass = lat.total <= 50.0;
  const slaBadge = $("slaBadge");
  slaBadge.textContent = pass ? "PASS ≤ 50ms" : "OVER > 50ms";
  slaBadge.className = "sla-badge " + (pass ? "sla-pass" : "sla-over");
  $("cacheHitBadge").classList.toggle("hidden", !res.embedding_cache_hit);
  $("slaComputeSummary").textContent = `纯计算 compute=${lat.compute.toFixed(2)} ms | 网络拉图 fetch=${lat.fetch.toFixed(2)} ms`;

  // Scale track: 50ms marker is fixed at 83.33% => full bar = 60ms
  const scaleMax = 60.0;
  const stages = [
    { key: "fetch", label: "Fetch(URL)", cls: "wf-fetch", val: lat.fetch },
    { key: "decode", label: "Decode", cls: "wf-decode", val: lat.decode },
    { key: "preprocess", label: "Preproc", cls: "wf-preprocess", val: lat.preprocess },
    { key: "vision", label: "Vision", cls: "wf-vision", val: lat.vision },
    { key: "text", label: "Text", cls: "wf-text", val: lat.text },
    { key: "match", label: "Match", cls: "wf-match", val: lat.match },
  ];

  const bars = $("waterfallBars");
  const legend = $("waterfallLegend");
  bars.innerHTML = "";
  legend.innerHTML = "";
  for (const st of stages) {
    const pct = Math.min(100, (st.val / scaleMax) * 100);
    if (st.val > 0) {
      const seg = document.createElement("div");
      seg.className = `wf-seg ${st.cls}`;
      seg.style.width = `${Math.max(pct, 0.8)}%`;
      seg.title = `${st.label}: ${st.val.toFixed(2)} ms`;
      bars.appendChild(seg);
    }
    const item = document.createElement("span");
    item.className = "legend-item";
    item.innerHTML = `<span class="legend-dot ${st.cls}"></span>${st.label}: ${st.val.toFixed(2)}ms`;
    legend.appendChild(item);
  }

  // Predictions (normalize visual bar width relative to top1 when SigLIP2 scores are small)
  $("unknownBanner").classList.toggle("hidden", !res.is_unknown);
  const predBox = $("predictionsList");
  predBox.innerHTML = "";
  const maxScore = Math.max(...res.predictions.map((x) => x.score), 0.0001);
  res.predictions.forEach((p, idx) => {
    const pct = Math.max(0, Math.min(100, p.score * 100));
    const barPct = maxScore < 0.25 ? Math.min(100, (p.score / maxScore) * 100) : pct;
    const row = document.createElement("div");
    row.className = "pred-row";
    const parentHtml = p.parent_name ? `<span class="pred-parent">${p.parent_name}</span>` : "";
    row.innerHTML = `
      <div class="pred-head">
        <span class="pred-name">${idx + 1}. ${parentHtml}${p.name}</span>
        <span class="pred-score">${pct.toFixed(2)}% <span class="hint">(cos ${p.raw_cosine.toFixed(3)})</span></span>
      </div>
      <div class="pred-bar-bg">
        <div class="pred-bar-fill ${idx === 0 ? "top1" : ""}" style="width: ${Math.max(barPct, 2.0)}%"></div>
      </div>
    `;
    predBox.appendChild(row);
  });
}

// ---------- Wire Events ----------
function bindEvents() {
  // Runtime GPU / CPU switch
  document.querySelectorAll("#deviceSwitch .dev-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchInferenceDevice(btn.dataset.device);
    });
  });

  // Mode switch
  document.querySelectorAll("#modeSwitch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#modeSwitch .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.mode = btn.dataset.mode;
      $("panelTaxonomyMode").classList.toggle("hidden", state.mode !== "taxonomy");
      $("panelAdhocMode").classList.toggle("hidden", state.mode !== "adhoc");
    });
  });

  // Tabs
  document.querySelectorAll("#inputTabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#inputTabs .tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  $("taxonomySelect").addEventListener("change", (e) => loadTaxonomyDetail(e.target.value));
  $("btnImportPreset").addEventListener("click", async () => {
    try {
      const tax = await apiFetch("/v1/taxonomies/presets/dataset", { method: "POST" });
      await loadTaxonomies(tax.taxonomy_id);
      await refreshStatus();
    } catch (err) {
      alert(`导入预设失败: ${err.message}`);
    }
  });
  $("btnLoadCurrentToEditor").addEventListener("click", loadCurrentIntoEditor);
  $("btnSaveTaxonomy").addEventListener("click", saveTaxonomyFromEditor);
  $("btnDeleteTaxonomy").addEventListener("click", async () => {
    const tid = $("taxonomySelect").value;
    if (!tid || !confirm(`确定删除类目体系 "${tid}" 吗？`)) return;
    await apiFetch(`/v1/taxonomies/${encodeURIComponent(tid)}`, { method: "DELETE" });
    await loadTaxonomies();
  });

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("adhocLabelsInput").value = btn.dataset.labels;
    });
  });

  $("paramTopK").addEventListener("input", (e) => { $("topKVal").textContent = e.target.value; });
  $("paramThreshold").addEventListener("input", (e) => { $("threshVal").textContent = Number(e.target.value).toFixed(3); });

  $("filterParent").addEventListener("change", () => { updateLeafOptions(); loadSamples(); });
  $("filterLeaf").addEventListener("change", loadSamples);
  $("btnShuffleSamples").addEventListener("click", loadSamples);

  $("btnClassifyUrl").addEventListener("click", () => classifyCurrentUrl(false));
  $("btnCompareColdWarm").addEventListener("click", () => classifyCurrentUrl(true));
  $("imageUrlInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") classifyCurrentUrl(false);
  });

  $("btnClearCache").addEventListener("click", async () => {
    await apiFetch("/v1/cache/embeddings/clear", { method: "POST" });
    await refreshStatus();
  });

  // Dropzone
  const dz = $("dropzone");
  const fi = $("fileInput");
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files?.length) classifyLocalFile(e.dataTransfer.files[0]);
  });
  fi.addEventListener("change", (e) => {
    if (e.target.files?.length) {
      classifyLocalFile(e.target.files[0]);
      // Reset input so re-selecting the same image after GPU/CPU switch fires change cleanly
      e.target.value = "";
    }
  });

  $("btnRunBatch").addEventListener("click", runBatchDemo);
}

// ---------- Boot ----------
async function init() {
  bindEvents();
  await Promise.all([refreshStatus(), loadTaxonomies(), loadDatasetSummary()]);
}

init();
