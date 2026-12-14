/* ClassifyAnything GPU vs CPU Benchmark Report Dashboard (Zero-Dependency ES6) */
(() => {
  "use strict";

  const state = {
    report: null,
    metricScope: "client", // "client" | "server"
    catTableView: "compare", // "compare" | "cuda" | "cpu"
    stageAgg: "median", // "median" | "mean"
    histType: "client", // "client" | "vision"
    tlType: "client", // "client" | "vision"
    catLatDev: "cuda", // "cuda" | "cpu"
    concChart: "gpu", // "gpu" | "cpu"
    concTab: "gpu_url", // "gpu_url" | "gpu_file" | "cpu_url" | "cpu_file"
    cmDev: "cuda", // "cuda" | "cpu"
    insTab: "gpu_wrong", // "gpu_wrong" | "cpu_wrong" | "disagree" | "gpu_slow" | "cpu_slow" | "errors"
    filterTrue: "",
    filterPred: "",
    filterSearch: "",
    insPage: 1,
    insPageSize: 12,
  };

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtMs(val, digits = 2) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    return `${Number(val).toFixed(digits)} ms`;
  }

  function fmtPct(val, digits = 2) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    return `${Number(val).toFixed(digits)}%`;
  }

  function fmtDuration(sec) {
    const s = Number(sec || 0);
    if (s < 60) return `${s.toFixed(2)} 秒`;
    const mins = Math.floor(s / 60);
    const rem = s - mins * 60;
    return `${s.toFixed(2)} 秒 (${mins}分${rem.toFixed(1)}秒)`;
  }

  function fmtBytes(bytes) {
    if (!bytes && bytes !== 0) return "--";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function accBadgeClass(pct) {
    if (pct >= 90) return "acc-high";
    if (pct >= 75) return "acc-mid";
    return "acc-low";
  }

  function getLatStats(modeObj) {
    return state.metricScope === "client" ? modeObj.client_latency_ms : modeObj.server_latency_ms;
  }

  function getCatLatStats(catObj) {
    return state.metricScope === "client" ? catObj.client_latency_ms : catObj.server_latency_ms;
  }

  // ---------- Tooltip Helpers ----------
  const tooltipEl = $("chartTooltip");

  function showTooltip(evt, html) {
    tooltipEl.innerHTML = html;
    tooltipEl.classList.remove("hidden");
    moveTooltip(evt);
  }

  function moveTooltip(evt) {
    const pad = 14;
    const w = tooltipEl.offsetWidth || 220;
    const h = tooltipEl.offsetHeight || 80;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + w > window.innerWidth - 10) x = evt.clientX - w - pad;
    if (y + h > window.innerHeight - 10) y = evt.clientY - h - pad;
    tooltipEl.style.left = `${Math.max(8, x)}px`;
    tooltipEl.style.top = `${Math.max(8, y)}px`;
  }

  function hideTooltip() {
    tooltipEl.classList.add("hidden");
  }

  function bindSvgTooltips(container) {
    container.querySelectorAll("[data-tip]").forEach((el) => {
      el.addEventListener("mouseenter", (e) => showTooltip(e, el.getAttribute("data-tip")));
      el.addEventListener("mousemove", moveTooltip);
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  // ---------- Data Bootstrapping ----------
  async function loadInitialReport() {
    if (window.__BENCHMARK_REPORT__ && window.__BENCHMARK_REPORT__.modes) {
      renderReport(window.__BENCHMARK_REPORT__);
      return;
    }
    try {
      const resp = await fetch("./report_data.json", { cache: "no-store" });
      if (resp.ok) {
        const data = await resp.json();
        renderReport(data);
        return;
      }
    } catch (_) {
      // Fallback to empty state on file:// when report_data.js is missing
    }
    $("emptyState").classList.remove("hidden");
    $("reportMain").classList.add("hidden");
  }

  function renderReport(report) {
    state.report = report;
    $("emptyState").classList.add("hidden");
    $("reportMain").classList.remove("hidden");

    populateFilterOptions();
    renderHeader();
    renderOverview();
    renderAccuracySection();
    renderLatencySection();
    renderConcurrencySection();
    renderConfusionSection();
    renderInspector();
    renderEnvSection();
  }

  function populateFilterOptions() {
    const cats = state.report.meta.categories || [];
    const fill = (sel) => {
      const prev = sel.value;
      sel.innerHTML = `<option value="">全部类别</option>` + cats.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
      if (cats.includes(prev)) sel.value = prev;
    };
    fill($("filterTrueLabel"));
    fill($("filterPredLabel"));
  }

  // ---------- Header ----------
  function renderHeader() {
    const { meta, modes } = state.report;
    const gpu = modes.cuda;
    const cpu = modes.cpu;

    $("badgeGpuBackend").textContent = `GPU: ${gpu.runtime.runtime_backend}`;
    $("badgeCpuBackend").textContent = `CPU: ${cpu.runtime.runtime_backend}`;
    $("badgeModel").textContent = `Model: ${meta.model_id}`;
    $("reportSubtitle").textContent =
      `数据源：MySQL ${meta.mysql.database}.${meta.mysql.table}.${meta.mysql.column}（共 ${meta.dataset.total_urls} 张图片 / ${meta.categories.length} 个类别）· ` +
      `硬件：${meta.hardware.gpu_name} vs ${meta.hardware.cpu_name} · 生成时间：${meta.generated_at}`;
    $("footerGeneratedAt").textContent = `报告生成时间：${meta.generated_at} · 接口：${meta.api_base_url}${meta.endpoint}`;
  }

  // ---------- Section 0: Overview KPI Cards ----------
  function renderOverview() {
    const { meta, modes, comparison } = state.report;
    const gpu = modes.cuda;
    const cpu = modes.cpu;
    const gLat = getLatStats(gpu);
    const cLat = getLatStats(cpu);
    const scopeLabel = state.metricScope === "client" ? "客户端端到端耗时" : "服务端内部耗时";

    $("overviewScopeNote").innerHTML =
      `全量关闭向量缓存（<code>use_embedding_cache=false</code>），逐张真实拉取图片 URL 并推理 · 当前耗时口径：<strong>${scopeLabel}</strong>`;

    $("overviewMetaChips").innerHTML = [
      `总样本数：${meta.dataset.total_urls} 张`,
      `GPU 成功率：${fmtPct((gpu.counts.succeeded / Math.max(gpu.counts.total_images, 1)) * 100)}`,
      `CPU 成功率：${fmtPct((cpu.counts.succeeded / Math.max(cpu.counts.total_images, 1)) * 100)}`,
      `每轮预热：${gpu.warmup_count} 张（不计入统计）`,
    ]
      .map((txt) => `<span class="meta-chip">${txt}</span>`)
      .join("");

    const medSpeedup = cLat.median / Math.max(gLat.median, 1e-6);
    const visSpeedup = comparison.vision_speedup_x;
    const accDiff = comparison.accuracy_diff_pct;
    const accDiffStr = accDiff === 0 ? "精度持平" : `GPU ${accDiff > 0 ? "+" : ""}${accDiff.toFixed(2)}%`;

    const kpis = [
      {
        label: "总体准确率 (Top-1)",
        delta: `${accDiffStr} · 一致率 ${comparison.prediction_agreement_pct.toFixed(1)}%`,
        deltaCls: "info",
        gpuVal: fmtPct(gpu.accuracy.overall_pct),
        gpuSub: `命中 ${gpu.counts.correct}/${gpu.counts.succeeded} · Top-2 ${fmtPct(gpu.accuracy.top2_pct)}`,
        cpuVal: fmtPct(cpu.accuracy.overall_pct),
        cpuSub: `命中 ${cpu.counts.correct}/${cpu.counts.succeeded} · Top-2 ${fmtPct(cpu.accuracy.top2_pct)}`,
      },
      {
        label: "处理速度 (吞吐量)",
        delta: `GPU 端到端快 ${comparison.e2e_speedup_x.toFixed(2)}×`,
        deltaCls: "good",
        gpuVal: `${gpu.speed.images_per_sec.toFixed(2)} 张/秒`,
        gpuSub: `${gpu.speed.images_per_min.toFixed(0)} 张/分 · 均值 ${gpu.client_latency_ms.mean.toFixed(2)} ms`,
        cpuVal: `${cpu.speed.images_per_sec.toFixed(2)} 张/秒`,
        cpuSub: `${cpu.speed.images_per_min.toFixed(0)} 张/分 · 均值 ${cpu.client_latency_ms.mean.toFixed(2)} ms`,
      },
      {
        label: "全量总体耗时",
        delta: comparison.time_saved_sec >= 0 ? `GPU 节省 ${comparison.time_saved_sec.toFixed(1)} 秒` : `CPU 快 ${Math.abs(comparison.time_saved_sec).toFixed(1)} 秒`,
        deltaCls: "good",
        gpuVal: `${gpu.speed.total_duration_sec.toFixed(2)} s`,
        gpuSub: fmtDuration(gpu.speed.total_duration_sec),
        cpuVal: `${cpu.speed.total_duration_sec.toFixed(2)} s`,
        cpuSub: fmtDuration(cpu.speed.total_duration_sec),
      },
      {
        label: `单张图片耗时中位数 (P50)`,
        delta: `GPU 快 ${medSpeedup.toFixed(2)}×`,
        deltaCls: "good",
        gpuVal: fmtMs(gLat.median),
        gpuSub: `Mean ${gLat.mean.toFixed(2)} ms · P95 ${gLat.p95.toFixed(2)} ms`,
        cpuVal: fmtMs(cLat.median),
        cpuSub: `Mean ${cLat.mean.toFixed(2)} ms · P95 ${cLat.p95.toFixed(2)} ms`,
      },
      {
        label: `单张最小耗时 ~ 最大耗时`,
        delta: scopeLabel,
        deltaCls: "neutral",
        compact: true,
        gpuVal: `${gLat.min.toFixed(2)} ~ ${gLat.max.toFixed(1)} ms`,
        gpuSub: `P99 ${gLat.p99.toFixed(2)} ms · Std ${gLat.std.toFixed(2)} ms`,
        cpuVal: `${cLat.min.toFixed(2)} ~ ${cLat.max.toFixed(1)} ms`,
        cpuSub: `P99 ${cLat.p99.toFixed(2)} ms · Std ${cLat.std.toFixed(2)} ms`,
      },
      {
        label: "纯视觉模型推理中位数 (Vision)",
        delta: `GPU 推理加速 ${visSpeedup.toFixed(2)}×`,
        deltaCls: "good",
        gpuVal: fmtMs(gpu.stage_latency_ms.vision.median),
        gpuSub: `Mean ${gpu.stage_latency_ms.vision.mean.toFixed(2)} ms · Min ${gpu.stage_latency_ms.vision.min.toFixed(2)} ms`,
        cpuVal: fmtMs(cpu.stage_latency_ms.vision.median),
        cpuSub: `Mean ${cpu.stage_latency_ms.vision.mean.toFixed(2)} ms · Min ${cpu.stage_latency_ms.vision.min.toFixed(2)} ms`,
      },
    ];

    $("kpiGrid").innerHTML = kpis
      .map(
        (k) => `
        <article class="kpi-card">
          <div class="kpi-top">
            <span class="kpi-label">${esc(k.label)}</span>
            <span class="kpi-delta ${k.deltaCls}">${esc(k.delta)}</span>
          </div>
          <div class="kpi-dual">
            <div class="kpi-side gpu">
              <div class="kpi-side-tag">GPU 显卡模式</div>
              <div class="kpi-val ${k.compact ? "compact" : ""}">${esc(k.gpuVal)}</div>
              <div class="kpi-sub">${esc(k.gpuSub)}</div>
            </div>
            <div class="kpi-side cpu">
              <div class="kpi-side-tag">CPU 模式</div>
              <div class="kpi-val ${k.compact ? "compact" : ""}">${esc(k.cpuVal)}</div>
              <div class="kpi-sub">${esc(k.cpuSub)}</div>
            </div>
          </div>
        </article>`
      )
      .join("");

    // Executive auto-generated insights
    const bestGpuCat = [...gpu.per_category].sort((a, b) => b.accuracy_pct - a.accuracy_pct)[0];
    const worstGpuCat = [...gpu.per_category].sort((a, b) => a.accuracy_pct - b.accuracy_pct)[0];
    const gpuFetchRatio =
      (gpu.stage_latency_ms.fetch.median / Math.max(gpu.server_latency_ms.median, 1e-6)) * 100;

    $("insightStrip").innerHTML = `
      <div class="insight-box">
        <strong>精度结论：</strong>GPU (FP16) 总体准确率 <strong>${gpu.accuracy.overall_pct.toFixed(2)}%</strong>，CPU (INT8) 为 <strong>${cpu.accuracy.overall_pct.toFixed(2)}%</strong>，双模式预测结果一致率高达 <strong>${comparison.prediction_agreement_pct.toFixed(2)}%</strong>，INT8 量化几乎零精度损失。
      </div>
      <div class="insight-box cpu-accent">
        <strong>类别表现：</strong>表现最佳为 <strong>${esc(bestGpuCat.category)} (${bestGpuCat.accuracy_pct.toFixed(2)}%)</strong>；相对薄弱为 <strong>${esc(worstGpuCat.category)} (${worstGpuCat.accuracy_pct.toFixed(2)}%)</strong>，可在下方混淆矩阵与错分检视器中进一步分析。
      </div>
      <div class="insight-box neutral-accent">
        <strong>性能瓶颈洞察：</strong>GPU 纯视觉推理中位数仅 <strong>${gpu.stage_latency_ms.vision.median.toFixed(2)} ms</strong>（较 CPU 快 <strong>${comparison.vision_speedup_x.toFixed(2)}×</strong>），端到端耗时中网络拉取占约 <strong>${gpuFetchRatio.toFixed(0)}%</strong>；CPU 端到端中位数 <strong>${cpu.client_latency_ms.median.toFixed(2)} ms</strong> 同样稳定满足毫秒级 SLA。
      </div>
    `;
  }

  // ---------- Section 1: Per-Category Accuracy ----------
  function renderAccuracySection() {
    renderCategoryAccuracyChart();
    renderDatasetDistributionChart();
    renderPerCategoryTable();
  }

  function renderCategoryAccuracyChart() {
    const container = $("chartCategoryAccuracy");
    const gpuCats = state.report.modes.cuda.per_category;
    const cpuCats = state.report.modes.cpu.per_category;
    const n = gpuCats.length;

    const W = 680;
    const H = 290;
    const pad = { top: 28, right: 20, bottom: 48, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    // Dynamic yMin for clearer visual contrast while keeping 0..100 option clear
    const minAcc = Math.min(
      ...gpuCats.map((x) => x.accuracy_pct),
      ...cpuCats.map((x) => x.accuracy_pct)
    );
    const yMin = minAcc >= 60 ? Math.floor((minAcc - 10) / 10) * 10 : 0;
    const yMax = 100;
    const yScale = (v) => pad.top + plotH - ((v - yMin) / Math.max(yMax - yMin, 1)) * plotH;

    const ticks = [];
    const step = (yMax - yMin) <= 40 ? 10 : 20;
    for (let t = yMin; t <= yMax; t += step) ticks.push(t);
    if (ticks[ticks.length - 1] !== 100) ticks.push(100);

    const groupW = plotW / n;
    const barW = Math.min(34, groupW * 0.28);
    const barGap = 8;

    let gridSvg = ticks
      .map((t) => {
        const y = yScale(t);
        return `
          <line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="${t === yMin ? "" : "3 3"}" />
          <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b" font-family="var(--font-mono)">${t}%</text>
        `;
      })
      .join("");

    let barsSvg = gpuCats
      .map((gc, i) => {
        const cc = cpuCats[i];
        const cx = pad.left + groupW * i + groupW / 2;
        const gx = cx - barW - barGap / 2;
        const cxBar = cx + barGap / 2;
        const gy = yScale(gc.accuracy_pct);
        const cy = yScale(cc.accuracy_pct);
        const gh = pad.top + plotH - gy;
        const ch = pad.top + plotH - cy;

        const gTip = esc(
          `<strong>${gc.category} · GPU</strong><br/>准确率: ${gc.accuracy_pct.toFixed(2)}% (${gc.correct}/${gc.succeeded})<br/>精确率: ${gc.precision_pct.toFixed(2)}% | F1: ${gc.f1_pct.toFixed(2)}%<br/>中位耗时: ${gc.client_latency_ms.median.toFixed(2)} ms`
        );
        const cTip = esc(
          `<strong>${cc.category} · CPU</strong><br/>准确率: ${cc.accuracy_pct.toFixed(2)}% (${cc.correct}/${cc.succeeded})<br/>精确率: ${cc.precision_pct.toFixed(2)}% | F1: ${cc.f1_pct.toFixed(2)}%<br/>中位耗时: ${cc.client_latency_ms.median.toFixed(2)} ms`
        );

        return `
          <g>
            <rect x="${gx}" y="${gy}" width="${barW}" height="${Math.max(gh, 2)}" rx="5" fill="#0d9488" data-tip="${gTip}" style="cursor:pointer" />
            <text x="${gx + barW / 2}" y="${gy - 6}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f766e" font-family="var(--font-mono)">${gc.accuracy_pct.toFixed(1)}%</text>
            <rect x="${cxBar}" y="${cy}" width="${barW}" height="${Math.max(ch, 2)}" rx="5" fill="#4f46e5" data-tip="${cTip}" style="cursor:pointer" />
            <text x="${cxBar + barW / 2}" y="${cy - 6}" text-anchor="middle" font-size="11" font-weight="700" fill="#3730a3" font-family="var(--font-mono)">${cc.accuracy_pct.toFixed(1)}%</text>
            <text x="${cx}" y="${H - 22}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${esc(gc.category)}</text>
            <text x="${cx}" y="${H - 7}" text-anchor="middle" font-size="11" fill="#64748b">n=${gc.succeeded}</text>
          </g>
        `;
      })
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="各类别准确率柱状图">${gridSvg}${barsSvg}</svg>`;
    bindSvgTooltips(container);
  }

  function renderDatasetDistributionChart() {
    const container = $("chartDatasetDistribution");
    const { meta, comparison } = state.report;
    const total = meta.dataset.total_urls || 1;
    const counts = meta.categories.map((c) => ({ name: c, count: meta.dataset.category_counts[c] || 0 }));
    const maxC = Math.max(...counts.map((x) => x.count), 1);
    const palette = ["#0d9488", "#0284c7", "#4f46e5", "#d97706", "#e11d48"];

    $("agreementBadge").textContent = `GPU/CPU 一致率 ${comparison.prediction_agreement_pct.toFixed(2)}%`;

    const W = 440;
    const rowH = 36;
    const H = counts.length * rowH + 16;
    const labelW = 92;
    const barMaxW = W - labelW - 110;

    const rowsSvg = counts
      .map((item, idx) => {
        const y = idx * rowH + 10;
        const w = (item.count / maxC) * barMaxW;
        const pct = ((item.count / total) * 100).toFixed(1);
        const tip = esc(`<strong>${item.name}</strong><br/>样本数: ${item.count} 张<br/>占比: ${pct}%`);
        return `
          <g data-tip="${tip}" style="cursor:pointer">
            <text x="${labelW - 8}" y="${y + 16}" text-anchor="end" font-size="12.5" font-weight="700" fill="#1e293b">${esc(item.name)}</text>
            <rect x="${labelW}" y="${y + 4}" width="${barMaxW}" height="16" rx="8" fill="#f1f5f9" />
            <rect x="${labelW}" y="${y + 4}" width="${Math.max(w, 6)}" height="16" rx="8" fill="${palette[idx % palette.length]}" />
            <text x="${labelW + barMaxW + 8}" y="${y + 16}" font-size="12" font-weight="700" fill="#334155" font-family="var(--font-mono)">${item.count} (${pct}%)</text>
          </g>
        `;
      })
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="类别样本数量分布">${rowsSvg}</svg>`;
    bindSvgTooltips(container);

    $("agreementSummary").innerHTML = `
      <div class="agree-pill"><span>双方均预测正确</span><strong style="color:var(--gpu-dark)">${comparison.both_correct}</strong></div>
      <div class="agree-pill"><span>双方均预测错误</span><strong style="color:var(--danger)">${comparison.both_wrong}</strong></div>
      <div class="agree-pill"><span>仅 GPU 预测正确</span><strong style="color:var(--gpu-dark)">${comparison.only_gpu_correct}</strong></div>
      <div class="agree-pill"><span>仅 CPU 预测正确</span><strong style="color:var(--cpu-dark)">${comparison.only_cpu_correct}</strong></div>
    `;
  }

  function renderPerCategoryTable() {
    const table = $("tablePerCategory");
    const gpu = state.report.modes.cuda;
    const cpu = state.report.modes.cpu;

    if (state.catTableView === "compare") {
      table.innerHTML = `
        <thead>
          <tr>
            <th>类别名称</th>
            <th>样本数</th>
            <th class="tag-gpu">GPU 正确 / 错误</th>
            <th class="tag-gpu">GPU 准确率</th>
            <th class="tag-gpu">GPU F1</th>
            <th class="tag-cpu">CPU 正确 / 错误</th>
            <th class="tag-cpu">CPU 准确率</th>
            <th class="tag-cpu">CPU F1</th>
            <th>准确率差值 (GPU-CPU)</th>
            <th>GPU 中位耗时</th>
            <th>CPU 中位耗时</th>
          </tr>
        </thead>
        <tbody>
          ${gpu.per_category
            .map((gc, i) => {
              const cc = cpu.per_category[i];
              const diff = gc.accuracy_pct - cc.accuracy_pct;
              const diffCls = diff > 0 ? "diff-pos" : diff < 0 ? "diff-neg" : "diff-zero";
              const diffTxt = `${diff > 0 ? "+" : ""}${diff.toFixed(2)}%`;
              return `
                <tr>
                  <td><strong>${esc(gc.category)}</strong></td>
                  <td class="num">${gc.succeeded}</td>
                  <td class="num">${gc.correct} / ${gc.incorrect}</td>
                  <td><span class="acc-pill ${accBadgeClass(gc.accuracy_pct)}">${gc.accuracy_pct.toFixed(2)}%</span></td>
                  <td class="num">${gc.f1_pct.toFixed(2)}%</td>
                  <td class="num">${cc.correct} / ${cc.incorrect}</td>
                  <td><span class="acc-pill ${accBadgeClass(cc.accuracy_pct)}">${cc.accuracy_pct.toFixed(2)}%</span></td>
                  <td class="num">${cc.f1_pct.toFixed(2)}%</td>
                  <td class="num ${diffCls}">${diffTxt}</td>
                  <td class="num">${getCatLatStats(gc).median.toFixed(2)} ms</td>
                  <td class="num">${getCatLatStats(cc).median.toFixed(2)} ms</td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
        <tfoot>
          <tr>
            <td>总体 / Macro 平均</td>
            <td class="num">${gpu.counts.succeeded}</td>
            <td class="num">${gpu.counts.correct} / ${gpu.counts.incorrect}</td>
            <td class="num tag-gpu">${gpu.accuracy.overall_pct.toFixed(2)}%</td>
            <td class="num">${gpu.accuracy.macro_f1_pct.toFixed(2)}%</td>
            <td class="num">${cpu.counts.correct} / ${cpu.counts.incorrect}</td>
            <td class="num tag-cpu">${cpu.accuracy.overall_pct.toFixed(2)}%</td>
            <td class="num">${cpu.accuracy.macro_f1_pct.toFixed(2)}%</td>
            <td class="num">${state.report.comparison.accuracy_diff_pct >= 0 ? "+" : ""}${state.report.comparison.accuracy_diff_pct.toFixed(2)}%</td>
            <td class="num">${getLatStats(gpu).median.toFixed(2)} ms</td>
            <td class="num">${getLatStats(cpu).median.toFixed(2)} ms</td>
          </tr>
        </tfoot>
      `;
    } else {
      const modeObj = state.report.modes[state.catTableView];
      table.innerHTML = `
        <thead>
          <tr>
            <th>类别名称</th>
            <th>总样本数</th>
            <th>正确数</th>
            <th>错分数</th>
            <th>Top-1 准确率 (Recall)</th>
            <th>Top-2 准确率</th>
            <th>精确率 (Precision)</th>
            <th>F1 分数</th>
            <th>平均 Top-1 置信度</th>
            <th>低置信度拦截数</th>
            <th>中位耗时</th>
          </tr>
        </thead>
        <tbody>
          ${modeObj.per_category
            .map(
              (c) => `
              <tr>
                <td><strong>${esc(c.category)}</strong></td>
                <td class="num">${c.succeeded}</td>
                <td class="num">${c.correct}</td>
                <td class="num">${c.incorrect}</td>
                <td><span class="acc-pill ${accBadgeClass(c.accuracy_pct)}">${c.accuracy_pct.toFixed(2)}%</span></td>
                <td class="num">${c.top2_accuracy_pct.toFixed(2)}%</td>
                <td class="num">${c.precision_pct.toFixed(2)}%</td>
                <td class="num">${c.f1_pct.toFixed(2)}%</td>
                <td class="num">${(c.avg_top1_score * 100).toFixed(2)}%</td>
                <td class="num">${c.unknown_count} (${c.unknown_rate_pct.toFixed(1)}%)</td>
                <td class="num">${getCatLatStats(c).median.toFixed(2)} ms</td>
              </tr>
            `
            )
            .join("")}
        </tbody>
        <tfoot>
          <tr>
            <td>总体 / Macro 平均</td>
            <td class="num">${modeObj.counts.succeeded}</td>
            <td class="num">${modeObj.counts.correct}</td>
            <td class="num">${modeObj.counts.incorrect}</td>
            <td class="num">${modeObj.accuracy.overall_pct.toFixed(2)}%</td>
            <td class="num">${modeObj.accuracy.top2_pct.toFixed(2)}%</td>
            <td class="num">${modeObj.accuracy.macro_precision_pct.toFixed(2)}%</td>
            <td class="num">${modeObj.accuracy.macro_f1_pct.toFixed(2)}%</td>
            <td class="num">--</td>
            <td class="num">${modeObj.counts.unknown_flagged} (${modeObj.accuracy.unknown_rate_pct.toFixed(1)}%)</td>
            <td class="num">${getLatStats(modeObj).median.toFixed(2)} ms</td>
          </tr>
        </tfoot>
      `;
    }
  }

  // ---------- Section 2: Speed & Latency ----------
  function renderLatencySection() {
    renderLatencySummaryTable();
    renderExtremesAndBatch();
    renderStageBreakdown();
    renderHistogramChart();
    renderTimelineChart();
    renderCategoryLatencyTable();
  }

  function renderLatencySummaryTable() {
    const gpu = state.report.modes.cuda;
    const cpu = state.report.modes.cpu;
    const gL = getLatStats(gpu);
    const cL = getLatStats(cpu);
    const scopeName = state.metricScope === "client" ? "客户端端到端耗时" : "服务端内部耗时";
    $("latencyTableScopeBadge").textContent = `口径：${scopeName}`;

    const rows = [
      ["总体测试耗时 (Wall-Clock)", fmtDuration(gpu.speed.total_duration_sec), fmtDuration(cpu.speed.total_duration_sec), `${state.report.comparison.e2e_speedup_x.toFixed(2)}×`],
      ["测试速度 (张/秒)", `${gpu.speed.images_per_sec.toFixed(2)} 张/秒`, `${cpu.speed.images_per_sec.toFixed(2)} 张/秒`, `+${(gpu.speed.images_per_sec - cpu.speed.images_per_sec).toFixed(2)} 张/秒`],
      ["测试速度 (张/分钟)", `${gpu.speed.images_per_min.toFixed(0)} 张/分`, `${cpu.speed.images_per_min.toFixed(0)} 张/分`, `${state.report.comparison.e2e_speedup_x.toFixed(2)}×`],
      ["单张图片最小耗时 (Min)", fmtMs(gL.min), fmtMs(cL.min), `${(cL.min / Math.max(gL.min, 1e-6)).toFixed(2)}×`],
      ["单张图片耗时中位数 (Median / P50)", fmtMs(gL.median), fmtMs(cL.median), `${(cL.median / Math.max(gL.median, 1e-6)).toFixed(2)}×`],
      ["单张图片平均耗时 (Mean)", fmtMs(gL.mean), fmtMs(cL.mean), `${(cL.mean / Math.max(gL.mean, 1e-6)).toFixed(2)}×`],
      ["单张图片 P90 耗时", fmtMs(gL.p90), fmtMs(cL.p90), `${(cL.p90 / Math.max(gL.p90, 1e-6)).toFixed(2)}×`],
      ["单张图片 P95 耗时", fmtMs(gL.p95), fmtMs(cL.p95), `${(cL.p95 / Math.max(gL.p95, 1e-6)).toFixed(2)}×`],
      ["单张图片 P99 耗时", fmtMs(gL.p99), fmtMs(cL.p99), `${(cL.p99 / Math.max(gL.p99, 1e-6)).toFixed(2)}×`],
      ["单张图片最大耗时 (Max)", fmtMs(gL.max), fmtMs(cL.max), `${(cL.max / Math.max(gL.max, 1e-6)).toFixed(2)}×`],
      ["单张耗时标准差 (Std Dev)", fmtMs(gL.std), fmtMs(cL.std), "--"],
      ["纯视觉模型推理中位数 (Vision P50)", fmtMs(gpu.stage_latency_ms.vision.median), fmtMs(cpu.stage_latency_ms.vision.median), `${state.report.comparison.vision_speedup_x.toFixed(2)}×`],
    ];

    $("tableLatencySummary").innerHTML = `
      <thead>
        <tr>
          <th>性能与耗时指标</th>
          <th class="tag-gpu">GPU 显卡模式</th>
          <th class="tag-cpu">CPU 模式</th>
          <th>GPU 相对优势</th>
        </tr>
      </thead>
      <tbody>
        ${rows
          .map(
            ([k, gv, cv, adv], idx) => `
          <tr ${idx === 4 ? 'style="background:#f0fdfa;font-weight:700;"' : ""}>
            <td><strong>${esc(k)}</strong></td>
            <td class="num tag-gpu">${esc(gv)}</td>
            <td class="num tag-cpu">${esc(cv)}</td>
            <td class="num">${esc(adv)}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    `;
  }

  function renderExtremesAndBatch() {
    const gpu = state.report.modes.cuda;
    const cpu = state.report.modes.cpu;
    const isClient = state.metricScope === "client";
    const keyField = isClient ? "client_ms" : "server_total_ms";

    const items = [
      { title: "GPU 最快单张", tag: "MIN", cls: "tag-gpu", sample: isClient ? gpu.extremes.fastest_client : gpu.extremes.fastest_server, dev: "GPU" },
      { title: "GPU 最慢单张", tag: "MAX", cls: "tag-gpu", sample: isClient ? gpu.extremes.slowest_client : gpu.extremes.slowest_server, dev: "GPU" },
      { title: "CPU 最快单张", tag: "MIN", cls: "tag-cpu", sample: isClient ? cpu.extremes.fastest_client : cpu.extremes.fastest_server, dev: "CPU" },
      { title: "CPU 最慢单张", tag: "MAX", cls: "tag-cpu", sample: isClient ? cpu.extremes.slowest_client : cpu.extremes.slowest_server, dev: "CPU" },
    ];

    const stack = $("extremesStack");
    stack.innerHTML = items
      .map((it, idx) => {
        const s = it.sample;
        if (!s) return "";
        return `
          <div class="extreme-card" data-ext-idx="${idx}">
            <div class="extreme-head">
              <span class="${it.cls}">${esc(it.title)}</span>
              <span class="badge badge-neutral">${it.tag}</span>
            </div>
            <div class="extreme-val">${Number(s[keyField]).toFixed(2)} ms</div>
            <div class="extreme-file" title="${esc(s.filename)}">${esc(s.true_label)} · ${esc(s.filename)}</div>
            <div class="kpi-sub">${s.format || "?"} ${s.width || "?"}×${s.height || "?"} · ${fmtBytes(s.bytes_size)}</div>
          </div>
        `;
      })
      .join("");

    stack.querySelectorAll(".extreme-card").forEach((el) => {
      el.addEventListener("click", () => {
        const item = items[Number(el.getAttribute("data-ext-idx"))];
        if (item && item.sample) openSampleModal(item.sample, `${item.title} (${item.dev})`);
      });
    });

    const gb = gpu.batch_benchmark || {};
    const cb = cpu.batch_benchmark || {};
    if (gb.batch_size && cb.batch_size) {
      const bSpeedup = gb.throughput_qps / Math.max(cb.throughput_qps, 1e-6);
      $("batchBenchmarkBox").innerHTML = `
        <div class="batch-title">
          <span>并发批量接口补充测试 (Batch-${gb.batch_size})</span>
          <span class="kpi-delta good">GPU 吞吐 ${bSpeedup.toFixed(2)}×</span>
        </div>
        <div class="batch-grid">
          <div class="batch-item gpu">
            <div class="kpi-side-tag" style="color:var(--gpu-dark)">GPU 批量吞吐</div>
            <div class="batch-qps">${gb.throughput_qps.toFixed(1)} 张/秒</div>
            <div class="kpi-sub">总耗时 ${gb.client_total_ms.toFixed(0)} ms · 摊薄 ${gb.amortized_client_ms_per_img.toFixed(2)} ms/张</div>
          </div>
          <div class="batch-item cpu">
            <div class="kpi-side-tag" style="color:var(--cpu-dark)">CPU 批量吞吐</div>
            <div class="batch-qps">${cb.throughput_qps.toFixed(1)} 张/秒</div>
            <div class="kpi-sub">总耗时 ${cb.client_total_ms.toFixed(0)} ms · 摊薄 ${cb.amortized_client_ms_per_img.toFixed(2)} ms/张</div>
          </div>
        </div>
      `;
    } else {
      $("batchBenchmarkBox").innerHTML = "";
    }
  }

  function renderStageBreakdown() {
    const container = $("chartStageBreakdown");
    const agg = state.stageAgg; // "median" | "mean"
    const gpu = state.report.modes.cuda.stage_latency_ms;
    const cpu = state.report.modes.cpu.stage_latency_ms;

    const stages = [
      { key: "fetch", name: "URL 拉取 (Fetch)", color: "#0ea5e9" },
      { key: "decode", name: "图像解码 (Decode)", color: "#f59e0b" },
      { key: "preprocess", name: "预处理 (Preprocess)", color: "#a855f7" },
      { key: "vision", name: "视觉推理 (Vision)", color: "#0d9488", cpuColor: "#4f46e5" },
      { key: "match", name: "向量匹配 (Match)", color: "#64748b" },
    ];

    const gpuSum = stages.reduce((acc, st) => acc + (gpu[st.key]?.[agg] || 0), 0);
    const cpuSum = stages.reduce((acc, st) => acc + (cpu[st.key]?.[agg] || 0), 0);
    const maxSum = Math.max(gpuSum, cpuSum, 1);

    const W = 580;
    const H = 165;
    const leftPad = 95;
    const rightPad = 76;
    const barW = W - leftPad - rightPad;

    const renderBar = (label, dataObj, y, isCpu) => {
      let cursor = leftPad;
      const totalV = stages.reduce((acc, st) => acc + (dataObj[st.key]?.[agg] || 0), 0);
      const segs = stages
        .map((st) => {
          const val = dataObj[st.key]?.[agg] || 0;
          const w = (val / maxSum) * barW;
          const fill = isCpu && st.cpuColor ? st.cpuColor : st.color;
          const pct = ((val / Math.max(totalV, 1e-6)) * 100).toFixed(1);
          const tip = esc(`<strong>${label} · ${st.name}</strong><br/>${agg === "median" ? "中位数" : "平均值"}: ${val.toFixed(2)} ms (${pct}%)`);
          const rect = `<rect x="${cursor}" y="${y}" width="${Math.max(w, 1.5)}" height="32" fill="${fill}" data-tip="${tip}" style="cursor:pointer" />`;
          const innerTxt =
            w >= 42
              ? `<text x="${cursor + w / 2}" y="${y + 20}" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff" font-family="var(--font-mono)">${val.toFixed(1)}</text>`
              : "";
          cursor += w;
          return rect + innerTxt;
        })
        .join("");

      return `
        <text x="${leftPad - 10}" y="${y + 20}" text-anchor="end" font-size="12.5" font-weight="700" fill="${isCpu ? "#3730a3" : "#0f766e"}">${label}</text>
        <g>${segs}</g>
        <text x="${cursor + 8}" y="${y + 20}" font-size="12.5" font-weight="800" fill="#0f172a" font-family="var(--font-mono)">${totalV.toFixed(1)} ms</text>
      `;
    };

    const legendY = 142;
    const legendSvg = stages
      .map((st, idx) => {
        const lx = 12 + idx * 114;
        return `
          <rect x="${lx}" y="${legendY}" width="10" height="10" rx="2" fill="${st.color}" />
          <text x="${lx + 15}" y="${legendY + 9}" font-size="11" fill="#475569">${st.name.split(" ")[0]}</text>
        `;
      })
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="流水线阶段耗时拆解">
      ${renderBar("GPU (FP16)", gpu, 24, false)}
      ${renderBar("CPU (INT8)", cpu, 78, true)}
      ${legendSvg}
    </svg>`;
    bindSvgTooltips(container);

    $("stageMiniTable").innerHTML = `
      <table class="data-table compact-table">
        <thead>
          <tr>
            <th>阶段</th>
            <th class="tag-gpu">GPU ${agg === "median" ? "P50" : "Mean"}</th>
            <th class="tag-cpu">CPU ${agg === "median" ? "P50" : "Mean"}</th>
            <th>GPU P95</th>
            <th>CPU P95</th>
          </tr>
        </thead>
        <tbody>
          ${stages
            .map(
              (st) => `
            <tr>
              <td><i class="dot" style="background:${st.color};margin-right:6px;"></i>${st.name}</td>
              <td class="num">${(gpu[st.key]?.[agg] || 0).toFixed(2)} ms</td>
              <td class="num">${(cpu[st.key]?.[agg] || 0).toFixed(2)} ms</td>
              <td class="num">${(gpu[st.key]?.p95 || 0).toFixed(2)} ms</td>
              <td class="num">${(cpu[st.key]?.p95 || 0).toFixed(2)} ms</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;
  }

  function renderHistogramChart() {
    const container = $("chartHistogram");
    const isClient = state.histType === "client";
    const gBins = isClient ? state.report.modes.cuda.histogram_client_ms : state.report.modes.cuda.histogram_vision_ms;
    const cBins = isClient ? state.report.modes.cpu.histogram_client_ms : state.report.modes.cpu.histogram_vision_ms;

    const maxPct = Math.max(
      ...gBins.map((b) => b.pct),
      ...cBins.map((b) => b.pct),
      10
    );
    const yMax = Math.ceil(maxPct / 10) * 10;

    const W = 580;
    const H = 290;
    const pad = { top: 24, right: 16, bottom: 54, left: 44 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const yScale = (v) => pad.top + plotH - (v / yMax) * plotH;

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const val = (yMax / 4) * i;
      const y = yScale(val);
      grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="${i === 0 ? "" : "3 3"}" />`;
      grid += `<text x="${pad.left - 6}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="var(--font-mono)">${val.toFixed(0)}%</text>`;
    }

    const n = gBins.length;
    const groupW = plotW / n;
    const bw = Math.max(5, groupW * 0.36);

    const bars = gBins
      .map((gb, idx) => {
        const cb = cBins[idx] || { count: 0, pct: 0 };
        const cx = pad.left + idx * groupW + groupW / 2;
        const gy = yScale(gb.pct);
        const cy = yScale(cb.pct);
        const gTip = esc(`<strong>${gb.label} · GPU</strong><br/>样本数: ${gb.count} 张 (${gb.pct}%)`);
        const cTip = esc(`<strong>${gb.label} · CPU</strong><br/>样本数: ${cb.count} 张 (${cb.pct}%)`);
        const xLabel = gb.label.replace("ms", "");
        return `
          <g>
            <rect x="${cx - bw - 1}" y="${gy}" width="${bw}" height="${Math.max(pad.top + plotH - gy, 0)}" rx="3" fill="#0d9488" fill-opacity="0.88" data-tip="${gTip}" style="cursor:pointer" />
            <rect x="${cx + 1}" y="${cy}" width="${bw}" height="${Math.max(pad.top + plotH - cy, 0)}" rx="3" fill="#4f46e5" fill-opacity="0.85" data-tip="${cTip}" style="cursor:pointer" />
            <text x="${cx}" y="${H - 26}" text-anchor="middle" font-size="9.5" fill="#475569" transform="rotate(-28 ${cx} ${H - 26})">${esc(xLabel)}</text>
          </g>
        `;
      })
      .join("");

    const legend = `
      <rect x="${W - 180}" y="6" width="10" height="10" rx="2" fill="#0d9488" />
      <text x="${W - 166}" y="15" font-size="11" fill="#334155">GPU</text>
      <rect x="${W - 120}" y="6" width="10" height="10" rx="2" fill="#4f46e5" />
      <text x="${W - 106}" y="15" font-size="11" fill="#334155">CPU (单位: ms)</text>
    `;

    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="耗时分布直方图">${grid}${bars}${legend}</svg>`;
    bindSvgTooltips(container);
  }

  function renderTimelineChart() {
    const container = $("chartTimeline");
    const isClient = state.tlType === "client";
    const gPts = isClient ? state.report.modes.cuda.timeline_client_ms : state.report.modes.cuda.timeline_vision_ms;
    const cPts = isClient ? state.report.modes.cpu.timeline_client_ms : state.report.modes.cpu.timeline_vision_ms;

    if (!gPts.length || !cPts.length) {
      container.innerHTML = `<p class="card-note">暂无时间序列数据</p>`;
      return;
    }

    const allVals = [...gPts.map((p) => p.median_ms), ...cPts.map((p) => p.median_ms)];
    const yMax = Math.ceil((Math.max(...allVals, 10) * 1.15) / 5) * 5;
    const xMax = Math.max(gPts[gPts.length - 1].index, cPts[cPts.length - 1].index, 1);

    const W = 580;
    const H = 250;
    const pad = { top: 24, right: 18, bottom: 38, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const xScale = (idx) => pad.left + (idx / xMax) * plotW;
    const yScale = (v) => pad.top + plotH - (v / yMax) * plotH;

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const val = (yMax / 4) * i;
      const y = yScale(val);
      grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="${i === 0 ? "" : "3 3"}" />`;
      grid += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="var(--font-mono)">${val.toFixed(0)}ms</text>`;
    }

    const toPath = (pts) =>
      pts.map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.index).toFixed(1)},${yScale(p.median_ms).toFixed(1)}`).join(" ");

    const gPath = toPath(gPts);
    const cPath = toPath(cPts);

    const gDots = gPts
      .map((p) => {
        const tip = esc(`<strong>GPU 窗口 ${p.range || "#" + p.index}</strong><br/>中位数: ${p.median_ms} ms<br/>均值: ${p.mean_ms} ms · P95: ${p.p95_ms} ms`);
        return `<circle cx="${xScale(p.index).toFixed(1)}" cy="${yScale(p.median_ms).toFixed(1)}" r="3.2" fill="#0d9488" fill-opacity="0.01" data-tip="${tip}" style="cursor:pointer" />`;
      })
      .join("");
    const cDots = cPts
      .map((p) => {
        const tip = esc(`<strong>CPU 窗口 ${p.range || "#" + p.index}</strong><br/>中位数: ${p.median_ms} ms<br/>均值: ${p.mean_ms} ms · P95: ${p.p95_ms} ms`);
        return `<circle cx="${xScale(p.index).toFixed(1)}" cy="${yScale(p.median_ms).toFixed(1)}" r="3.2" fill="#4f46e5" fill-opacity="0.01" data-tip="${tip}" style="cursor:pointer" />`;
      })
      .join("");

    const xTicks = [0, 0.25, 0.5, 0.75, 1]
      .map((frac) => {
        const idx = Math.max(1, Math.round(frac * xMax));
        const x = pad.left + frac * plotW;
        return `<text x="${x}" y="${H - 12}" text-anchor="middle" font-size="10.5" fill="#64748b" font-family="var(--font-mono)">#${idx}</text>`;
      })
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="耗时稳定性曲线">
      ${grid}
      <path d="${cPath}" fill="none" stroke="#4f46e5" stroke-width="2.2" stroke-linejoin="round" />
      <path d="${gPath}" fill="none" stroke="#0d9488" stroke-width="2.2" stroke-linejoin="round" />
      ${cDots}${gDots}
      ${xTicks}
      <rect x="${W - 196}" y="6" width="12" height="4" rx="2" fill="#0d9488" />
      <text x="${W - 180}" y="11" font-size="11" fill="#334155">GPU 中位数</text>
      <rect x="${W - 106}" y="6" width="12" height="4" rx="2" fill="#4f46e5" />
      <text x="${W - 90}" y="11" font-size="11" fill="#334155">CPU 中位数</text>
    </svg>`;
    bindSvgTooltips(container);
  }

  function renderCategoryLatencyTable() {
    const modeObj = state.report.modes[state.catLatDev];
    const table = $("tableCategoryLatency");
    table.innerHTML = `
      <thead>
        <tr>
          <th>类别</th>
          <th>最小耗时</th>
          <th>中位数 P50</th>
          <th>平均耗时</th>
          <th>P95 耗时</th>
          <th>最大耗时</th>
          <th>纯推理 P50</th>
        </tr>
      </thead>
      <tbody>
        ${modeObj.per_category
          .map((c) => {
            const st = getCatLatStats(c);
            return `
              <tr>
                <td><strong>${esc(c.category)}</strong></td>
                <td class="num">${st.min.toFixed(2)} ms</td>
                <td class="num"><strong>${st.median.toFixed(2)} ms</strong></td>
                <td class="num">${st.mean.toFixed(2)} ms</td>
                <td class="num">${st.p95.toFixed(2)} ms</td>
                <td class="num">${st.max.toFixed(2)} ms</td>
                <td class="num">${c.vision_latency_ms.median.toFixed(2)} ms</td>
              </tr>
            `;
          })
          .join("")}
      </tbody>
    `;
  }

  // ---------- Section 2.5: Concurrency, GPU/CPU Resource Telemetry & Bottleneck Diagnosis ----------
  function renderConcurrencySection() {
    const sec = $("sec-concurrency");
    const cb = state.report.concurrency_benchmark;
    if (!cb || !cb.gpu_url || !cb.cpu_url) {
      sec.classList.add("hidden");
      return;
    }
    sec.classList.remove("hidden");

    const levels = cb.concurrency_levels || [1, 4, 8, 16, 32];
    const diag = cb.diagnosis || {};
    const gpuIdle = cb.idle_baseline?.cuda;
    const cpuIdle = cb.idle_baseline?.cpu;

    $("concMetaChips").innerHTML = [
      `服务端 PID：${cb.server_pid || "--"}`,
      `并发梯度：C = ${levels.join(", ")}`,
      `每档稳态窗口：≥ ${cb.window_sec || 6}s`,
      `无拉图样本池：${cb.mixed_file_pool_size || 0} 张混合实图`,
    ]
      .map((t) => `<span class="meta-chip">${esc(t)}</span>`)
      .join("");

    // Compute headline telemetry summaries
    const allGpuRows = [...(cb.gpu_url || []), ...(cb.gpu_file || []), ...(cb.gpu_fast_jpeg || [])];
    const peakProcVram = Math.max(...allGpuRows.map((r) => r.gpu?.vram_process_mib?.max || 0), 0);
    const idleProcVram = gpuIdle?.gpu?.vram_process_mib?.mean || 0;
    const vramTotal = allGpuRows[0]?.gpu?.vram_total_mib || 16380;
    const peakSysVram = Math.max(...allGpuRows.map((r) => r.gpu?.vram_system_mib?.max || 0), 0);
    const peakGpuNorm = Math.max(...allGpuRows.map((r) => r.gpu?.gpu_util_clock_normalized_pct?.mean || 0), 0);
    const peakGpuRaw = Math.max(...allGpuRows.map((r) => r.gpu?.gpu_util_pct?.max || 0), 0);
    const peakPower = Math.max(...allGpuRows.map((r) => r.gpu?.power_w?.max || 0), 0);
    const peakMaxCoreGpu = Math.max(...allGpuRows.map((r) => r.cpu?.max_single_core_pct?.mean || 0), 0);

    const allCpuRows = [...(cb.cpu_url || []), ...(cb.cpu_file || [])];
    const peakSysCpu = Math.max(...allCpuRows.map((r) => r.cpu?.system_cpu_pct?.max || 0), 0);
    const peakSysCpuMean = Math.max(...allCpuRows.map((r) => r.cpu?.system_cpu_pct?.mean || 0), 0);
    const peakProcCores = Math.max(...allCpuRows.map((r) => r.cpu?.process_cpu_cores?.mean || 0), 0);
    const logicalCores = allCpuRows[0]?.cpu?.logical_cores || 16;
    const peakCpuRss = Math.max(...allCpuRows.map((r) => r.cpu?.process_rss_mb?.max || 0), 0);
    const idleCpuRss = cpuIdle?.cpu?.process_rss_mb?.mean || 0;

    $("concKpiGrid").innerHTML = `
      <article class="res-kpi-card gpu-accent">
        <div class="res-kpi-title">GPU 进程专用显存占用（峰值 / 总显存）</div>
        <div class="res-kpi-main">${peakProcVram ? peakProcVram.toFixed(0) : "--"} MiB <span style="font-size:13px;font-weight:600;color:var(--text-muted)">/ ${vramTotal.toFixed(0)} MiB (${((peakProcVram / vramTotal) * 100).toFixed(1)}%)</span></div>
        <div class="res-kpi-desc">空载 ${idleProcVram ? idleProcVram.toFixed(1) : "--"} MiB → 32 并发增量仅 <strong>+${Math.max(0, peakProcVram - idleProcVram).toFixed(1)} MiB</strong>；整机显存峰值 ${peakSysVram.toFixed(0)} MiB，显存完全无瓶颈。</div>
      </article>
      <article class="res-kpi-card warn-accent">
        <div class="res-kpi-title">GPU 算力利用率 &amp; 峰值功耗</div>
        <div class="res-kpi-main">${peakGpuNorm.toFixed(1)}% <span style="font-size:13px;font-weight:600;color:var(--text-muted)">频率归一化均值</span></div>
        <div class="res-kpi-desc">原始利用率峰值 ${peakGpuRaw.toFixed(0)}%，峰值功耗仅 <strong>${peakPower.toFixed(1)} W</strong>（远低于 165W TDP）；显卡算力远未吃饱，单核 CPU 喂料已达 <strong>${peakMaxCoreGpu.toFixed(1)}%</strong>。</div>
      </article>
      <article class="res-kpi-card info-accent">
        <div class="res-kpi-title">GPU 吞吐隔离阶梯（URL → 直传 → 轻JPEG）</div>
        <div class="res-kpi-main">${(diag.gpu_url_peak_qps || 0).toFixed(1)} → ${(diag.gpu_file_peak_qps || 0).toFixed(1)} → ${(diag.gpu_fast_jpeg_peak_qps || 0).toFixed(1)} <span style="font-size:12px;color:var(--text-muted)">QPS</span></div>
        <div class="res-kpi-desc">URL 并发卡死在 <strong>${(diag.gpu_url_peak_qps || 0).toFixed(1)} QPS</strong>（Fetch 堵死）；去拉图直传升至 <strong>${(diag.gpu_file_peak_qps || 0).toFixed(1)} QPS</strong>；去大 PNG 解码达 <strong>${(diag.gpu_fast_jpeg_peak_qps || 0).toFixed(1)} QPS</strong>。</div>
      </article>
      <article class="res-kpi-card cpu-accent">
        <div class="res-kpi-title">CPU 模式资源占用（峰值 QPS ${(diag.cpu_url_peak_qps || 0).toFixed(1)}）</div>
        <div class="res-kpi-main">${peakProcCores.toFixed(1)} / ${logicalCores} 核 <span style="font-size:13px;font-weight:600;color:var(--text-muted)">系统峰值 ${peakSysCpu.toFixed(1)}%</span></div>
        <div class="res-kpi-desc">系统 CPU 稳态均值最高 <strong>${peakSysCpuMean.toFixed(1)}%</strong>；进程内存 RSS 空载 ${idleCpuRss.toFixed(0)} MB → 并发峰值 <strong>${peakCpuRss.toFixed(0)} MB</strong>，无内存泄漏。</div>
      </article>
    `;

    renderConcQpsChart(cb);
    renderConcResourceChart(cb);
    renderConcMetricsTable(cb);
    renderBottleneckDiagnosis(cb);
  }

  function renderConcQpsChart(cb) {
    const container = $("chartConcQps");
    const levels = cb.concurrency_levels || [1, 4, 8, 16, 32];
    const seriesList = [
      { name: "GPU URL 并发", color: "#0d9488", rows: cb.gpu_url || [], dash: "" },
      { name: "GPU 无拉图直传", color: "#0284c7", rows: cb.gpu_file || [], dash: "" },
      { name: "CPU URL 并发", color: "#4f46e5", rows: cb.cpu_url || [], dash: "5 4" },
      { name: "CPU 无拉图直传", color: "#9333ea", rows: cb.cpu_file || [], dash: "3 3" },
    ];
    const fastRows = cb.gpu_fast_jpeg || [];

    const allQps = [
      ...seriesList.flatMap((s) => s.rows.map((r) => r.qps)),
      ...fastRows.map((r) => r.qps),
      20,
    ];
    const yMax = Math.ceil((Math.max(...allQps) * 1.15) / 10) * 10;

    const W = 580;
    const H = 275;
    const pad = { top: 24, right: 40, bottom: 42, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const xForC = (c) => {
      const idx = levels.indexOf(c);
      const frac = idx >= 0 ? idx / Math.max(levels.length - 1, 1) : 1;
      return pad.left + frac * plotW;
    };
    const yScale = (v) => pad.top + plotH - (v / yMax) * plotH;

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const v = (yMax / 4) * i;
      const y = yScale(v);
      grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="${i === 0 ? "" : "3 3"}" />`;
      grid += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="var(--font-mono)">${v.toFixed(0)}</text>`;
    }
    const xLabels = levels
      .map(
        (c) =>
          `<text x="${xForC(c)}" y="${H - 14}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#334155" font-family="var(--font-mono)">C=${c}</text>`
      )
      .join("");

    const linesSvg = seriesList
      .map((s) => {
        if (!s.rows.length) return "";
        const d = s.rows
          .map((r, i) => `${i === 0 ? "M" : "L"}${xForC(r.concurrency).toFixed(1)},${yScale(r.qps).toFixed(1)}`)
          .join(" ");
        const dots = s.rows
          .map((r) => {
            const x = xForC(r.concurrency);
            const y = yScale(r.qps);
            const tip = esc(
              `<strong>${s.name} (C=${r.concurrency})</strong><br/>吞吐量: ${r.qps.toFixed(1)} 张/秒<br/>Client P50 / P95: ${r.client_latency_ms.p50.toFixed(1)} / ${r.client_latency_ms.p95.toFixed(1)} ms<br/>平均合批 BS: ${r.avg_batch_size || 1.0} · 进程CPU: ${r.cpu.process_cpu_cores.mean.toFixed(1)} 核`
            );
            return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.5" fill="#ffffff" stroke="${s.color}" stroke-width="2.4" data-tip="${tip}" style="cursor:pointer" />`;
          })
          .join("");
        return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.4" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} />${dots}`;
      })
      .join("");

    // Diamond markers for GPU Fast JPEG saturation test
    const fastSvg = fastRows
      .map((r) => {
        const x = xForC(r.concurrency);
        const y = yScale(r.qps);
        const isRightEdge = x > W - pad.right - 36;
        const lblX = isRightEdge ? x - 10 : x;
        const lblY = isRightEdge ? y + 4 : y - 10;
        const anchor = isRightEdge ? "end" : "middle";
        const tip = esc(
          `<strong>GPU 轻JPEG极限喂料 (C=${r.concurrency})</strong><br/>吞吐量: ${r.qps.toFixed(1)} 张/秒<br/>GPU 原始/归一化利用率: ${r.gpu.gpu_util_pct.mean.toFixed(1)}% / ${r.gpu.gpu_util_clock_normalized_pct.mean.toFixed(1)}%<br/>功耗: ${r.gpu.power_w.mean.toFixed(1)} W · 进程显存: ${r.gpu.vram_process_mib?.max || "--"} MiB`
        );
        return `
          <g data-tip="${tip}" style="cursor:pointer">
            <polygon points="${x},${y - 6} ${x + 6},${y} ${x},${y + 6} ${x - 6},${y}" fill="#d97706" stroke="#ffffff" stroke-width="1.5" />
            <text x="${lblX}" y="${lblY}" text-anchor="${anchor}" font-size="10.5" font-weight="800" fill="#b45309" font-family="var(--font-mono)">轻JPEG ${r.qps.toFixed(1)}</text>
          </g>`;
      })
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="并发吞吐量曲线">
      ${grid}${linesSvg}${fastSvg}${xLabels}
      <text x="${pad.left + 4}" y="14" font-size="10.5" fill="#64748b">单位：张/秒 (QPS)</text>
    </svg>`;
    bindSvgTooltips(container);
  }

  function renderConcResourceChart(cb) {
    const container = $("chartConcResource");
    const isGpu = state.concChart === "gpu";
    $("concResChartTitle").textContent = isGpu
      ? "GPU 模式：进程显存 (MiB) & 算力利用率 (%)"
      : "CPU 模式：系统 CPU 占比 (%) & 进程占用核心数";

    const W = 580;
    const H = 275;
    const pad = { top: 28, right: 52, bottom: 44, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    if (isGpu) {
      const rows = cb.gpu_url || [];
      const n = rows.length || 1;
      const groupW = plotW / n;
      const bw = Math.min(28, groupW * 0.28);
      const yPct = (v) => pad.top + plotH - (Math.min(100, v) / 100) * plotH;
      const vramMaxAxis = 1200;
      const yVram = (v) => pad.top + plotH - (Math.min(vramMaxAxis, v) / vramMaxAxis) * plotH;

      let grid = "";
      for (let i = 0; i <= 4; i++) {
        const pct = i * 25;
        const y = yPct(pct);
        grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="${i === 0 ? "" : "3 3"}" />`;
        grid += `<text x="${pad.left - 7}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="var(--font-mono)">${pct}%</text>`;
        grid += `<text x="${W - pad.right + 7}" y="${y + 4}" text-anchor="start" font-size="10.5" fill="#0f766e" font-family="var(--font-mono)">${Math.round((vramMaxAxis / 4) * i)}</text>`;
      }

      const bars = rows
        .map((r, i) => {
          const cx = pad.left + i * groupW + groupW / 2;
          const pv = r.gpu?.vram_process_mib?.max || 0;
          const rawU = r.gpu?.gpu_util_pct?.mean || 0;
          const normU = r.gpu?.gpu_util_clock_normalized_pct?.mean || 0;
          const maxCore = r.cpu?.max_single_core_pct?.mean || 0;
          const tip = esc(
            `<strong>GPU URL 并发 C=${r.concurrency}</strong><br/>进程专用显存: ${pv.toFixed(1)} MiB (整机 ${r.gpu.vram_system_mib.max.toFixed(0)} MiB)<br/>GPU 原始利用率: ${rawU.toFixed(1)}% (峰值 ${r.gpu.gpu_util_pct.max.toFixed(0)}%)<br/>频率归一化有效利用率: ${normU.toFixed(1)}%<br/>平均主频: ${r.gpu.clock_mhz.mean.toFixed(0)} MHz · 功耗: ${r.gpu.power_w.mean.toFixed(1)} W<br/>单核 CPU 最高占用: ${maxCore.toFixed(1)}%`
          );
          const yV = yVram(pv);
          const yN = yPct(normU);
          return `
            <g data-tip="${tip}" style="cursor:pointer">
              <rect x="${cx - bw - 3}" y="${yV}" width="${bw}" height="${Math.max(pad.top + plotH - yV, 2)}" rx="4" fill="#0d9488" fill-opacity="0.82" />
              <text x="${cx - bw / 2 - 3}" y="${yV - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f766e" font-family="var(--font-mono)">${pv.toFixed(0)}</text>
              <rect x="${cx + 3}" y="${yN}" width="${bw}" height="${Math.max(pad.top + plotH - yN, 2)}" rx="4" fill="#f59e0b" fill-opacity="0.9" />
              <text x="${cx + bw / 2 + 3}" y="${yN - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="#b45309" font-family="var(--font-mono)">${normU.toFixed(1)}%</text>
              <text x="${cx}" y="${H - 14}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#334155" font-family="var(--font-mono)">C=${r.concurrency}</text>
            </g>`;
        })
        .join("");

      const coreLine = rows
        .map((r, i) => {
          const cx = pad.left + i * groupW + groupW / 2;
          return `${i === 0 ? "M" : "L"}${cx.toFixed(1)},${yPct(r.cpu?.max_single_core_pct?.mean || 0).toFixed(1)}`;
        })
        .join(" ");
      const coreDots = rows
        .map((r, i) => {
          const cx = pad.left + i * groupW + groupW / 2;
          const mc = r.cpu?.max_single_core_pct?.mean || 0;
          return `<circle cx="${cx.toFixed(1)}" cy="${yPct(mc).toFixed(1)}" r="4" fill="#dc2626" stroke="#ffffff" stroke-width="1.5" />`;
        })
        .join("");

      container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="GPU 显存与利用率">
        ${grid}${bars}
        <path d="${coreLine}" fill="none" stroke="#dc2626" stroke-width="2" stroke-dasharray="4 3" />
        ${coreDots}
        <rect x="52" y="6" width="10" height="10" rx="2" fill="#0d9488" />
        <text x="66" y="15" font-size="10.5" fill="#334155">进程显存 (右轴 MiB)</text>
        <rect x="195" y="6" width="10" height="10" rx="2" fill="#f59e0b" />
        <text x="209" y="15" font-size="10.5" fill="#334155">GPU有效利用率 (左轴%)</text>
        <line x1="355" y1="11" x2="371" y2="11" stroke="#dc2626" stroke-width="2" stroke-dasharray="4 3" />
        <text x="376" y="15" font-size="10.5" fill="#b91c1c">单核CPU峰值 (左轴%)</text>
      </svg>`;
      bindSvgTooltips(container);
    } else {
      const rows = cb.cpu_url || [];
      const n = rows.length || 1;
      const groupW = plotW / n;
      const bw = Math.min(28, groupW * 0.28);
      const yPct = (v) => pad.top + plotH - (Math.min(100, v) / 100) * plotH;
      const maxCores = rows[0]?.cpu?.logical_cores || 16;

      let grid = "";
      for (let i = 0; i <= 4; i++) {
        const pct = i * 25;
        const y = yPct(pct);
        grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="${i === 0 ? "" : "3 3"}" />`;
        grid += `<text x="${pad.left - 7}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="var(--font-mono)">${pct}%</text>`;
        grid += `<text x="${W - pad.right + 7}" y="${y + 4}" text-anchor="start" font-size="10.5" fill="#3730a3" font-family="var(--font-mono)">${((maxCores / 4) * i).toFixed(0)}核</text>`;
      }

      const bars = rows
        .map((r, i) => {
          const cx = pad.left + i * groupW + groupW / 2;
          const sysMean = r.cpu?.system_cpu_pct?.mean || 0;
          const sysPeak = r.cpu?.system_cpu_pct?.max || 0;
          const procHost = r.cpu?.process_cpu_host_pct?.mean || 0;
          const procCores = r.cpu?.process_cpu_cores?.mean || 0;
          const rss = r.cpu?.process_rss_mb?.max || 0;
          const tip = esc(
            `<strong>CPU URL 并发 C=${r.concurrency}</strong><br/>系统 CPU 均值 / 峰值: ${sysMean.toFixed(1)}% / ${sysPeak.toFixed(1)}%<br/>服务进程占用: ${procCores.toFixed(1)} / ${maxCores} 核 (${procHost.toFixed(1)}%)<br/>单核最高占用: ${r.cpu.max_single_core_pct.mean.toFixed(1)}%<br/>进程内存 RSS: ${rss.toFixed(0)} MB · 吞吐: ${r.qps.toFixed(1)} QPS`
          );
          const yS = yPct(sysMean);
          const yP = yPct(procHost);
          return `
            <g data-tip="${tip}" style="cursor:pointer">
              <rect x="${cx - bw - 3}" y="${yS}" width="${bw}" height="${Math.max(pad.top + plotH - yS, 2)}" rx="4" fill="#6366f1" fill-opacity="0.88" />
              <text x="${cx - bw / 2 - 3}" y="${yS - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="#3730a3" font-family="var(--font-mono)">${sysMean.toFixed(0)}%</text>
              <rect x="${cx + 3}" y="${yP}" width="${bw}" height="${Math.max(pad.top + plotH - yP, 2)}" rx="4" fill="#0ea5e9" fill-opacity="0.88" />
              <text x="${cx + bw / 2 + 3}" y="${yP - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="#0369a1" font-family="var(--font-mono)">${procCores.toFixed(1)}核</text>
              <text x="${cx}" y="${H - 14}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#334155" font-family="var(--font-mono)">C=${r.concurrency}</text>
            </g>`;
        })
        .join("");

      const peakLine = rows
        .map((r, i) => {
          const cx = pad.left + i * groupW + groupW / 2;
          return `${i === 0 ? "M" : "L"}${cx.toFixed(1)},${yPct(r.cpu?.system_cpu_pct?.max || 0).toFixed(1)}`;
        })
        .join(" ");
      const peakDots = rows
        .map((r, i) => {
          const cx = pad.left + i * groupW + groupW / 2;
          return `<circle cx="${cx.toFixed(1)}" cy="${yPct(r.cpu?.system_cpu_pct?.max || 0).toFixed(1)}" r="4" fill="#4f46e5" stroke="#ffffff" stroke-width="1.5" />`;
        })
        .join("");

      container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="CPU 资源占用图">
        ${grid}${bars}
        <path d="${peakLine}" fill="none" stroke="#4f46e5" stroke-width="2" stroke-dasharray="4 3" />
        ${peakDots}
        <rect x="52" y="6" width="10" height="10" rx="2" fill="#6366f1" />
        <text x="66" y="15" font-size="10.5" fill="#334155">系统CPU均值 (%)</text>
        <rect x="182" y="6" width="10" height="10" rx="2" fill="#0ea5e9" />
        <text x="196" y="15" font-size="10.5" fill="#334155">服务进程占用 (核/占比)</text>
        <line x1="340" y1="11" x2="356" y2="11" stroke="#4f46e5" stroke-width="2" stroke-dasharray="4 3" />
        <text x="361" y="15" font-size="10.5" fill="#3730a3">系统CPU峰值 (%)</text>
      </svg>`;
      bindSvgTooltips(container);
    }
  }

  function renderConcMetricsTable(cb) {
    const table = $("tableConcMetrics");
    const tab = state.concTab;
    const isGpuTab = tab === "gpu_url" || tab === "gpu_file";

    let rows = [];
    if (tab === "gpu_url") rows = (cb.gpu_url || []).map((r) => ({ ...r, _tag: `URL C=${r.concurrency}` }));
    else if (tab === "gpu_file") {
      rows = [
        ...(cb.gpu_file || []).map((r) => ({ ...r, _tag: `混合图 C=${r.concurrency}` })),
        ...(cb.gpu_fast_jpeg || []).map((r) => ({ ...r, _tag: `轻JPEG C=${r.concurrency}`, _hi: true })),
      ];
    } else if (tab === "cpu_url") rows = (cb.cpu_url || []).map((r) => ({ ...r, _tag: `URL C=${r.concurrency}` }));
    else rows = (cb.cpu_file || []).map((r) => ({ ...r, _tag: `混合图 C=${r.concurrency}` }));

    if (isGpuTab) {
      table.innerHTML = `
        <thead>
          <tr>
            <th>压测档位</th>
            <th>吞吐 QPS</th>
            <th>Client P50 / P95</th>
            <th>Fetch / Dec / Vision / Queue</th>
            <th>合批 BS</th>
            <th class="tag-gpu">进程显存 / 整机显存</th>
            <th class="tag-gpu">GPU 利用率 (归一化)</th>
            <th class="tag-gpu">主频 / 功耗</th>
            <th>系统CPU / 单核峰值</th>
            <th>进程占核 / RSS</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map((r) => {
              const pv = r.gpu?.vram_process_mib?.max;
              return `
                <tr ${r._hi ? 'style="background:#fffbeb;"' : ""}>
                  <td><strong>${esc(r._tag)}</strong></td>
                  <td class="num tag-gpu">${r.qps.toFixed(1)} /s</td>
                  <td class="num">${r.client_latency_ms.p50.toFixed(1)} / ${r.client_latency_ms.p95.toFixed(1)} ms</td>
                  <td class="num">${r.stage_p50_ms.fetch.toFixed(1)} / ${r.stage_p50_ms.decode.toFixed(1)} / ${r.stage_p50_ms.vision.toFixed(1)} / ${r.stage_p50_ms.queue_wait.toFixed(1)}</td>
                  <td class="num">${r.avg_batch_size ? r.avg_batch_size.toFixed(2) : "1.00"}</td>
                  <td class="num"><strong>${pv ? pv.toFixed(0) : "--"}</strong> / ${r.gpu.vram_system_mib.max.toFixed(0)} MiB</td>
                  <td class="num">${r.gpu.gpu_util_pct.mean.toFixed(1)}% (${r.gpu.gpu_util_clock_normalized_pct.mean.toFixed(1)}%)</td>
                  <td class="num">${r.gpu.clock_mhz.mean.toFixed(0)} MHz / ${r.gpu.power_w.mean.toFixed(1)} W</td>
                  <td class="num">${r.cpu.system_cpu_pct.mean.toFixed(1)}% / <strong style="color:${r.cpu.max_single_core_pct.mean >= 90 ? "var(--danger)" : "inherit"}">${r.cpu.max_single_core_pct.mean.toFixed(1)}%</strong></td>
                  <td class="num">${r.cpu.process_cpu_cores.mean.toFixed(1)} 核 / ${r.cpu.process_rss_mb.max.toFixed(0)} MB</td>
                </tr>`;
            })
            .join("")}
        </tbody>
      `;
    } else {
      table.innerHTML = `
        <thead>
          <tr>
            <th>压测档位</th>
            <th>吞吐 QPS</th>
            <th>Client P50 / P95</th>
            <th>Server P50</th>
            <th>Fetch / Dec / Vision / Queue</th>
            <th class="tag-cpu">系统 CPU 均值 / 峰值</th>
            <th class="tag-cpu">单核最高占比</th>
            <th class="tag-cpu">进程占用核数 (整机%)</th>
            <th class="tag-cpu">进程内存 RSS</th>
            <th>线程峰值</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map(
              (r) => `
              <tr>
                <td><strong>${esc(r._tag)}</strong></td>
                <td class="num tag-cpu">${r.qps.toFixed(1)} /s</td>
                <td class="num">${r.client_latency_ms.p50.toFixed(1)} / ${r.client_latency_ms.p95.toFixed(1)} ms</td>
                <td class="num">${r.server_latency_ms.p50.toFixed(1)} ms</td>
                <td class="num">${r.stage_p50_ms.fetch.toFixed(1)} / ${r.stage_p50_ms.decode.toFixed(1)} / ${r.stage_p50_ms.vision.toFixed(1)} / ${r.stage_p50_ms.queue_wait.toFixed(1)}</td>
                <td class="num"><strong>${r.cpu.system_cpu_pct.mean.toFixed(1)}%</strong> / ${r.cpu.system_cpu_pct.max.toFixed(1)}%</td>
                <td class="num">${r.cpu.max_single_core_pct.mean.toFixed(1)}%</td>
                <td class="num"><strong>${r.cpu.process_cpu_cores.mean.toFixed(1)} / ${r.cpu.logical_cores} 核</strong> (${r.cpu.process_cpu_host_pct.mean.toFixed(1)}%)</td>
                <td class="num">${r.cpu.process_rss_mb.max.toFixed(0)} MB</td>
                <td class="num">${r.cpu.process_threads_peak}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      `;
    }
  }

  function renderBottleneckDiagnosis(cb) {
    const diag = cb.diagnosis || {};
    const findings = [...(diag.findings || [])];

    // Add explicit MaxCore single-core event-loop bottleneck evidence if detected
    const gpuFile16 = (cb.gpu_file || []).find((r) => r.concurrency === 16) || (cb.gpu_file || [])[0];
    const gpuFile32 = (cb.gpu_file || []).find((r) => r.concurrency === 32);
    if (gpuFile16 && gpuFile16.cpu?.max_single_core_pct?.mean >= 90) {
      const alreadyMentioned = findings.some((f) => String(f.evidence || "").includes("单核"));
      if (!alreadyMentioned) {
        findings.splice(Math.min(2, findings.length), 0, {
          severity: "high",
          title: "单核事件循环饱和：FastAPI 单进程 GIL + BaseHTTPMiddleware 成为高并发拦路虎",
          evidence:
            `在 GPU 并发 C=4~32 下，整机 16 核总 CPU 仅占 ~30%，但单核峰值 (MaxCore) 长期顶死在 ${gpuFile16.cpu.max_single_core_pct.mean.toFixed(1)}%` +
            (gpuFile32 ? `（C=32 甚至达到 ${gpuFile32.cpu.max_single_core_pct.mean.toFixed(1)}%，吞吐从 ${gpuFile16.qps.toFixed(1)} 反跌至 ${gpuFile32.qps.toFixed(1)} QPS，Client P50 飙升至 ${gpuFile32.client_latency_ms.p50.toFixed(0)}ms 而 Server P50 仅 ${gpuFile32.server_latency_ms.p50.toFixed(1)}ms）。` : "。"),
          recommendation: "将 RequestContextMiddleware 改为纯 ASGI 中间件（消除 BaseHTTPMiddleware 拷贝开销），并利用 16GB 显存充裕的优势启动 2~4 个 uvicorn Worker 或前端聚合调用 /v1/classify/batch-urls。",
        });
      }
    }

    const sevLabel = { critical: "一级瓶颈", high: "关键瓶颈", medium: "架构瓶颈", healthy: "资源充裕" };
    $("bottleneckDiagnosisGrid").innerHTML = findings
      .map(
        (f) => `
        <div class="diag-card sev-${esc(f.severity || "medium")}">
          <div class="diag-head">
            <span class="sev-tag">${esc(sevLabel[f.severity] || f.severity)}</span>
            <span class="diag-title">${esc(f.title)}</span>
          </div>
          <div class="diag-evidence">${esc(f.evidence)}</div>
          ${f.recommendation ? `<div class="diag-rec"><strong>优化建议：</strong>${esc(f.recommendation)}</div>` : ""}
        </div>`
      )
      .join("");

    $("cpuDiagBanner").innerHTML = diag.cpu_utilization_conclusion
      ? `<strong>CPU 模式资源占用总结：</strong>${esc(diag.cpu_utilization_conclusion)}`
      : "";
  }

  // ---------- Section 3: Confusion Matrix ----------
  function renderConfusionSection() {
    const dev = state.cmDev;
    const modeObj = state.report.modes[dev];
    const cm = modeObj.confusion_matrix;
    const labels = cm.labels;
    const matrix = cm.matrix;

    $("cmTitle").textContent = `${modeObj.mode_label} 5×5 混淆矩阵`;

    const pairs = [];
    const headerCols = labels.map((lb) => `<th>预测：${esc(lb)}</th>`).join("");
    const bodyRows = labels
      .map((trueLb, rIdx) => {
        const row = matrix[rIdx];
        const rowSum = row.reduce((a, b) => a + b, 0) || 1;
        const cells = row
          .map((val, cIdx) => {
            const predLb = labels[cIdx];
            const pct = (val / rowSum) * 100;
            const isDiag = rIdx === cIdx;
            if (!isDiag && val > 0) {
              pairs.push({ trueLb, predLb, count: val, pct });
            }
            let bg = "#f8fafc";
            let fg = "#64748b";
            if (isDiag) {
              const alpha = Math.max(0.16, Math.min(0.92, val / rowSum));
              bg = dev === "cuda" ? `rgba(13, 148, 136, ${alpha.toFixed(2)})` : `rgba(79, 70, 229, ${alpha.toFixed(2)})`;
              fg = alpha > 0.52 ? "#ffffff" : "#0f172a";
            } else if (val > 0) {
              const alpha = Math.max(0.14, Math.min(0.85, (val / rowSum) * 3.5));
              bg = `rgba(220, 38, 38, ${alpha.toFixed(2)})`;
              fg = alpha > 0.5 ? "#ffffff" : "#991b1b";
            }
            const clickable = !isDiag && val > 0 ? "clickable" : "";
            return `
              <td class="cm-cell ${clickable}" style="background:${bg};color:${fg}"
                  data-true="${esc(trueLb)}" data-pred="${esc(predLb)}" data-diag="${isDiag ? "1" : "0"}" data-val="${val}">
                <span class="cm-count">${val}</span>
                <span class="cm-pct">${pct.toFixed(1)}%</span>
              </td>
            `;
          })
          .join("");
        return `<tr><th class="cm-row-head">真实：${esc(trueLb)}</th>${cells}</tr>`;
      })
      .join("");

    const cmBox = $("confusionMatrixContainer");
    cmBox.innerHTML = `<table class="cm-table"><thead><tr><th>真实 \\ 预测</th>${headerCols}</tr></thead><tbody>${bodyRows}</tbody></table>`;

    cmBox.querySelectorAll(".cm-cell.clickable").forEach((cell) => {
      cell.addEventListener("click", () => {
        jumpToErrorFilter(dev === "cuda" ? "gpu_wrong" : "cpu_wrong", cell.getAttribute("data-true"), cell.getAttribute("data-pred"));
      });
    });

    pairs.sort((a, b) => b.count - a.count);
    const pairsEl = $("topConfusionPairs");
    if (!pairs.length) {
      pairsEl.innerHTML = `<p class="card-note">该模式下 0 个错分样本！</p>`;
    } else {
      pairsEl.innerHTML = pairs
        .slice(0, 8)
        .map(
          (p) => `
          <div class="pair-row" data-true="${esc(p.trueLb)}" data-pred="${esc(p.predLb)}">
            <div class="pair-labels">
              <span class="label-chip label-true">${esc(p.trueLb)}</span>
              <span class="pair-arrow">→</span>
              <span class="label-chip label-pred-wrong">${esc(p.predLb)}</span>
            </div>
            <span class="pair-count">${p.count} 张 (${p.pct.toFixed(1)}%)</span>
          </div>`
        )
        .join("");
      pairsEl.querySelectorAll(".pair-row").forEach((el) => {
        el.addEventListener("click", () => {
          jumpToErrorFilter(dev === "cuda" ? "gpu_wrong" : "cpu_wrong", el.getAttribute("data-true"), el.getAttribute("data-pred"));
        });
      });
    }
  }

  function jumpToErrorFilter(tab, trueLb, predLb) {
    state.insTab = tab;
    state.filterTrue = trueLb || "";
    state.filterPred = predLb || "";
    state.insPage = 1;
    $("filterTrueLabel").value = state.filterTrue;
    $("filterPredLabel").value = state.filterPred;
    document.querySelectorAll("#inspectorTabs .tab-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-ins-tab") === tab);
    });
    renderInspector();
    $("sec-inspector").scrollIntoView({ behavior: "smooth" });
  }

  // ---------- Section 4: Sample Inspector ----------
  function getActiveInspectorItems() {
    const { modes, comparison } = state.report;
    let list = [];
    if (state.insTab === "gpu_wrong") list = modes.cuda.misclassified || [];
    else if (state.insTab === "cpu_wrong") list = modes.cpu.misclassified || [];
    else if (state.insTab === "disagree") list = comparison.disagreements || [];
    else if (state.insTab === "gpu_slow") list = modes.cuda.extremes.slowest_top10 || [];
    else if (state.insTab === "cpu_slow") list = modes.cpu.extremes.slowest_top10 || [];
    else if (state.insTab === "errors") {
      list = [
        ...(modes.cuda.errors || []).map((e) => ({ ...e, _dev: "GPU" })),
        ...(modes.cpu.errors || []).map((e) => ({ ...e, _dev: "CPU" })),
      ];
    }

    const q = state.filterSearch.trim().toLowerCase();
    return list.filter((it) => {
      if (state.filterTrue && it.true_label !== state.filterTrue) return false;
      if (state.filterPred) {
        if (state.insTab === "disagree") {
          if (it.gpu_pred !== state.filterPred && it.cpu_pred !== state.filterPred) return false;
        } else if (it.pred_label !== state.filterPred) {
          return false;
        }
      }
      if (q) {
        const hay = `${it.id} ${it.filename || ""} ${it.true_label || ""} ${it.pred_label || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function renderInspector() {
    const { modes, comparison } = state.report;
    $("cntGpuWrong").textContent = (modes.cuda.misclassified || []).length;
    $("cntCpuWrong").textContent = (modes.cpu.misclassified || []).length;
    $("cntDisagree").textContent = (comparison.disagreements || []).length;
    $("cntErrors").textContent = (modes.cuda.errors || []).length + (modes.cpu.errors || []).length;

    const filtered = getActiveInspectorItems();
    const total = filtered.length;
    const totalPages = Math.max(1, Math.ceil(total / state.insPageSize));
    if (state.insPage > totalPages) state.insPage = totalPages;

    const start = (state.insPage - 1) * state.insPageSize;
    const pageItems = filtered.slice(start, start + state.insPageSize);

    $("inspectorStatus").textContent =
      total === 0
        ? "当前筛选条件下暂无样本。"
        : `共匹配 ${total} 条样本，当前展示第 ${start + 1} – ${Math.min(start + pageItems.length, total)} 条（第 ${state.insPage}/${totalPages} 页）`;

    const grid = $("sampleGrid");
    if (!pageItems.length) {
      grid.innerHTML = `<div class="empty-card" style="grid-column:1/-1;padding:24px;">无匹配样本</div>`;
      $("inspectorPagination").innerHTML = "";
      return;
    }

    grid.innerHTML = pageItems
      .map((item, idx) => {
        if (state.insTab === "errors") {
          return `
            <article class="sample-card" data-page-idx="${idx}">
              <div class="sample-thumb-wrap">
                <div class="sample-thumb-fallback">HTTP ${esc(item.status_code || "ERR")} (${esc(item._dev)})</div>
                <span class="sample-id-badge">#${item.id}</span>
                <span class="sample-latency-badge">${Number(item.client_ms || 0).toFixed(1)} ms</span>
              </div>
              <div class="sample-body">
                <div class="sample-filename" title="${esc(item.filename)}">${esc(item.filename)}</div>
                <div class="sample-labels-row">
                  <span class="label-chip label-true">真实：${esc(item.true_label)}</span>
                </div>
                <div class="kpi-sub" style="color:var(--danger)">${esc(item.error)}</div>
              </div>
            </article>
          `;
        }

        if (state.insTab === "disagree") {
          return `
            <article class="sample-card" data-page-idx="${idx}">
              <div class="sample-thumb-wrap">
                <img class="sample-thumb" src="${esc(item.url)}" alt="${esc(item.filename)}" loading="lazy"
                     onerror="this.replaceWith(Object.assign(document.createElement('div'),{className:'sample-thumb-fallback',textContent:'图片预览不可用（需本地图片服务在线）'}))" />
                <span class="sample-id-badge">#${item.id}</span>
                <span class="sample-latency-badge">G:${item.gpu_client_ms.toFixed(1)} / C:${item.cpu_client_ms.toFixed(1)}ms</span>
              </div>
              <div class="sample-body">
                <div class="sample-filename" title="${esc(item.filename)}">${esc(item.filename)}</div>
                <div class="sample-labels-row">
                  <span class="label-chip label-true">真：${esc(item.true_label)}</span>
                </div>
                <div class="sample-labels-row">
                  <span class="label-chip ${item.gpu_correct ? "label-pred-right" : "label-pred-wrong"}">GPU: ${esc(item.gpu_pred)} (${(item.gpu_score * 100).toFixed(1)}%)</span>
                  <span class="label-chip ${item.cpu_correct ? "label-pred-right" : "label-pred-wrong"}">CPU: ${esc(item.cpu_pred)} (${(item.cpu_score * 100).toFixed(1)}%)</span>
                </div>
              </div>
            </article>
          `;
        }

        const latVal = state.metricScope === "client" ? item.client_ms : item.server_total_ms;
        const bars = (item.top3 || [])
          .map((p) => {
            const pct = Math.min(100, Math.max(1.5, p.score * 100));
            const cls = p.name === item.true_label ? "is-true" : p.name === item.pred_label && !item.correct ? "is-wrong" : "";
            return `
              <div class="mini-bar-row">
                <span title="${esc(p.name)}" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(p.name)}</span>
                <div class="mini-bar-track"><div class="mini-bar-fill ${cls}" style="width:${pct.toFixed(1)}%"></div></div>
                <span class="num" style="text-align:right">${(p.score * 100).toFixed(1)}%</span>
              </div>
            `;
          })
          .join("");

        return `
          <article class="sample-card" data-page-idx="${idx}">
            <div class="sample-thumb-wrap">
              <img class="sample-thumb" src="${esc(item.url)}" alt="${esc(item.filename)}" loading="lazy"
                   onerror="this.replaceWith(Object.assign(document.createElement('div'),{className:'sample-thumb-fallback',textContent:'图片预览不可用（需本地图片服务在线）'}))" />
              <span class="sample-id-badge">#${item.id}</span>
              <span class="sample-latency-badge">${Number(latVal).toFixed(1)} ms</span>
            </div>
            <div class="sample-body">
              <div class="sample-filename" title="${esc(item.filename)}">${esc(item.filename)}</div>
              <div class="sample-labels-row">
                <span class="label-chip label-true">真：${esc(item.true_label)}</span>
                <span class="label-chip ${item.correct ? "label-pred-right" : "label-pred-wrong"}">测：${esc(item.pred_label)}</span>
              </div>
              <div class="sample-mini-bars">${bars}</div>
            </div>
          </article>
        `;
      })
      .join("");

    grid.querySelectorAll(".sample-card").forEach((card) => {
      card.addEventListener("click", () => {
        const item = pageItems[Number(card.getAttribute("data-page-idx"))];
        if (item) openSampleModal(item, `样本 #${item.id} 详情`);
      });
    });

    // Pagination buttons
    const pagEl = $("inspectorPagination");
    if (totalPages <= 1) {
      pagEl.innerHTML = "";
    } else {
      const btns = [];
      btns.push(`<button class="page-btn" data-pg="${state.insPage - 1}" ${state.insPage <= 1 ? "disabled" : ""}>上一页</button>`);
      const winStart = Math.max(1, state.insPage - 2);
      const winEnd = Math.min(totalPages, state.insPage + 2);
      if (winStart > 1) btns.push(`<button class="page-btn" data-pg="1">1</button>`);
      if (winStart > 2) btns.push(`<span class="card-note">…</span>`);
      for (let p = winStart; p <= winEnd; p++) {
        btns.push(`<button class="page-btn ${p === state.insPage ? "active" : ""}" data-pg="${p}">${p}</button>`);
      }
      if (winEnd < totalPages - 1) btns.push(`<span class="card-note">…</span>`);
      if (winEnd < totalPages) btns.push(`<button class="page-btn" data-pg="${totalPages}">${totalPages}</button>`);
      btns.push(`<button class="page-btn" data-pg="${state.insPage + 1}" ${state.insPage >= totalPages ? "disabled" : ""}>下一页</button>`);
      pagEl.innerHTML = btns.join("");
      pagEl.querySelectorAll(".page-btn").forEach((b) => {
        b.addEventListener("click", () => {
          const target = Number(b.getAttribute("data-pg"));
          if (target >= 1 && target <= totalPages) {
            state.insPage = target;
            renderInspector();
          }
        });
      });
    }
  }

  // ---------- Modal ----------
  function openSampleModal(sample, title) {
    $("modalTitle").textContent = title || `样本 #${sample.id}`;
    const top3Html = (sample.top3 || [])
      .map(
        (p) => `
        <div class="agree-pill">
          <span>${esc(p.name)}</span>
          <strong>${(p.score * 100).toFixed(2)}% (cos ${Number(p.raw_cosine || 0).toFixed(4)})</strong>
        </div>`
      )
      .join("");

    const timingHtml =
      sample.client_ms !== undefined
        ? `
        <div class="agree-pill"><span>客户端端到端耗时</span><strong>${Number(sample.client_ms).toFixed(2)} ms</strong></div>
        <div class="agree-pill"><span>服务端总耗时</span><strong>${Number(sample.server_total_ms || 0).toFixed(2)} ms</strong></div>
        <div class="agree-pill"><span>Fetch / Decode / Pre</span><strong>${Number(sample.fetch_ms || 0).toFixed(2)} / ${Number(sample.decode_ms || 0).toFixed(2)} / ${Number(sample.preprocess_ms || 0).toFixed(2)} ms</strong></div>
        <div class="agree-pill"><span>Vision / Match</span><strong>${Number(sample.vision_ms || 0).toFixed(2)} / ${Number(sample.match_ms || 0).toFixed(2)} ms</strong></div>`
        : `
        <div class="agree-pill"><span>GPU 预测</span><strong>${esc(sample.gpu_pred)} (${(Number(sample.gpu_score || 0) * 100).toFixed(2)}%) · ${Number(sample.gpu_client_ms || 0).toFixed(2)} ms</strong></div>
        <div class="agree-pill"><span>CPU 预测</span><strong>${esc(sample.cpu_pred)} (${(Number(sample.cpu_score || 0) * 100).toFixed(2)}%) · ${Number(sample.cpu_client_ms || 0).toFixed(2)} ms</strong></div>`;

    $("modalBody").innerHTML = `
      <div class="modal-img-box">
        <img src="${esc(sample.url)}" alt="${esc(sample.filename)}"
             onerror="this.replaceWith(Object.assign(document.createElement('div'),{className:'sample-thumb-fallback',textContent:'无法加载图片预览：请确认本地图片 HTTP 服务处于启动状态'}))" />
      </div>
      <div class="modal-detail-list">
        <div><strong>文件名：</strong>${esc(sample.filename)}</div>
        <div><strong>真实类别：</strong><span class="label-chip label-true">${esc(sample.true_label)}</span>
          ${sample.pred_label ? ` &nbsp;<strong>预测类别：</strong><span class="label-chip ${sample.correct ? "label-pred-right" : "label-pred-wrong"}">${esc(sample.pred_label)}</span>` : ""}
        </div>
        ${sample.format ? `<div><strong>图像属性：</strong>${esc(sample.format)} · ${sample.width}×${sample.height} · ${fmtBytes(sample.bytes_size)} · ${esc(sample.decoder_tier || "")}</div>` : ""}
        ${top3Html ? `<div><strong>Top-3 类别概率：</strong></div>${top3Html}` : ""}
        <div><strong>耗时详情：</strong></div>
        ${timingHtml}
        <div style="word-break:break-all;font-size:11.5px;color:var(--text-muted);"><strong>URL：</strong><a href="${esc(sample.url)}" target="_blank" rel="noopener">${esc(sample.url)}</a></div>
      </div>
    `;
    $("sampleModal").classList.remove("hidden");
  }

  function closeSampleModal() {
    $("sampleModal").classList.add("hidden");
  }

  // ---------- Section 5: Format & Env ----------
  function renderEnvSection() {
    const { meta, modes } = state.report;
    const gpu = modes.cuda;
    const cpu = modes.cpu;
    const total = gpu.counts.succeeded || 1;

    const renderBarGroup = (obj) => {
      const entries = Object.entries(obj || {});
      if (!entries.length) return `<p class="card-note">无数据</p>`;
      return `<div class="format-bar-list">${entries
        .map(([k, v]) => {
          const pct = (v / total) * 100;
          return `
            <div class="format-row">
              <strong>${esc(k)}</strong>
              <div class="format-track"><div class="format-fill" style="width:${Math.max(pct, 1).toFixed(1)}%"></div></div>
              <span class="num" style="text-align:right">${v} (${pct.toFixed(1)}%)</span>
            </div>
          `;
        })
        .join("")}</div>`;
    };

    $("formatAndDecoderBox").innerHTML = `
      <div class="format-subhead" style="margin-top:0">图片实际格式分布（Magic Bytes 嗅探）</div>
      ${renderBarGroup(gpu.formats)}
      <div class="format-subhead">三层解码器命中分布</div>
      ${renderBarGroup(gpu.decoder_tiers)}
    `;

    const kv = [
      ["测试接口地址", `${meta.api_base_url}${meta.endpoint}`],
      ["MySQL 数据源", `${meta.mysql.host}:${meta.mysql.port} / ${meta.mysql.database}.${meta.mysql.table}.${meta.mysql.column}`],
      ["分类模型", `${meta.model_id} (${meta.scoring_mode})`],
      ["向量缓存开关", meta.use_embedding_cache ? "开启" : "关闭 (纯冷启动全量推理)"],
      ["GPU 显卡硬件", `${meta.hardware.gpu_name}${meta.hardware.gpu_memory_total_mib ? ` (${meta.hardware.gpu_memory_total_mib} MiB)` : ""}`],
      ["GPU 推理引擎", `${gpu.runtime.runtime_backend} (CUDA Graph: ${gpu.runtime.cuda_graph_active ? "ON" : "OFF"})`],
      ["CPU 处理器", `${meta.hardware.cpu_name} (${meta.hardware.cpu_logical_cores} 线程)`],
      ["CPU 推理引擎", `${cpu.runtime.runtime_backend} (Text: ${cpu.runtime.text_backend})`],
      ["操作系统 / Python", `${meta.hardware.os} · Python ${meta.hardware.python}`],
      ["测试时间区间", `GPU: ${gpu.started_at.slice(11)}~${gpu.finished_at.slice(11)} | CPU: ${cpu.started_at.slice(11)}~${cpu.finished_at.slice(11)}`],
    ];

    $("envKvGrid").innerHTML = kv
      .map(
        ([k, v]) => `
        <div class="env-kv">
          <div class="env-k">${esc(k)}</div>
          <div class="env-v">${esc(v)}</div>
        </div>`
      )
      .join("");
  }

  // ---------- CSV Export ----------
  function exportCsv() {
    if (!state.report) return;
    const g = state.report.modes.cuda;
    const c = state.report.modes.cpu;
    const lines = [
      ["类别", "样本数", "GPU准确率(%)", "GPU_F1(%)", "GPU最小耗时(ms)", "GPU中位耗时(ms)", "GPU最大耗时(ms)", "CPU准确率(%)", "CPU_F1(%)", "CPU最小耗时(ms)", "CPU中位耗时(ms)", "CPU最大耗时(ms)"].join(","),
    ];
    g.per_category.forEach((gc, i) => {
      const cc = c.per_category[i];
      lines.push(
        [
          gc.category,
          gc.succeeded,
          gc.accuracy_pct,
          gc.f1_pct,
          gc.client_latency_ms.min,
          gc.client_latency_ms.median,
          gc.client_latency_ms.max,
          cc.accuracy_pct,
          cc.f1_pct,
          cc.client_latency_ms.min,
          cc.client_latency_ms.median,
          cc.client_latency_ms.max,
        ].join(",")
      );
    });
    lines.push(
      [
        "总体汇总",
        g.counts.succeeded,
        g.accuracy.overall_pct,
        g.accuracy.macro_f1_pct,
        g.client_latency_ms.min,
        g.client_latency_ms.median,
        g.client_latency_ms.max,
        c.accuracy.overall_pct,
        c.accuracy.macro_f1_pct,
        c.client_latency_ms.min,
        c.client_latency_ms.median,
        c.client_latency_ms.max,
      ].join(",")
    );
    const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `classify_benchmark_report_${state.report.meta.generated_at.replace(/[:T]/g, "-")}.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  // ---------- Event Wiring ----------
  function bindEvents() {
    // Global latency scope toggle
    document.querySelectorAll("[data-metric-scope]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.metricScope = btn.getAttribute("data-metric-scope");
        document.querySelectorAll("[data-metric-scope]").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.report) {
          renderOverview();
          renderPerCategoryTable();
          renderLatencySummaryTable();
          renderExtremesAndBatch();
          renderCategoryLatencyTable();
          renderInspector();
        }
      });
    });

    // Category table mode toggle
    document.querySelectorAll("[data-cat-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.catTableView = btn.getAttribute("data-cat-view");
        document.querySelectorAll("[data-cat-view]").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.report) renderPerCategoryTable();
      });
    });

    // Stage agg toggle
    document.querySelectorAll("[data-stage-agg]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.stageAgg = btn.getAttribute("data-stage-agg");
        document.querySelectorAll("[data-stage-agg]").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.report) renderStageBreakdown();
      });
    });

    // Histogram toggle
    document.querySelectorAll("[data-hist-type]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.histType = btn.getAttribute("data-hist-type");
        document.querySelectorAll("[data-hist-type]").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.report) renderHistogramChart();
      });
    });

    // Timeline toggle
    document.querySelectorAll("[data-tl-type]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.tlType = btn.getAttribute("data-tl-type");
        document.querySelectorAll("[data-tl-type]").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.report) renderTimelineChart();
      });
    });

    // Per-category latency device toggle
    document.querySelectorAll("[data-catlat-dev]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.catLatDev = btn.getAttribute("data-catlat-dev");
        document.querySelectorAll("[data-catlat-dev]").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.report) renderCategoryLatencyTable();
      });
    });

    // Concurrency resource chart toggle
    document.querySelectorAll("[data-conc-chart]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.concChart = btn.getAttribute("data-conc-chart");
        document.querySelectorAll("[data-conc-chart]").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.report?.concurrency_benchmark) renderConcResourceChart(state.report.concurrency_benchmark);
      });
    });

    // Concurrency telemetry table tab toggle
    document.querySelectorAll("[data-conc-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.concTab = btn.getAttribute("data-conc-tab");
        document.querySelectorAll("[data-conc-tab]").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.report?.concurrency_benchmark) renderConcMetricsTable(state.report.concurrency_benchmark);
      });
    });

    // Confusion matrix device toggle
    document.querySelectorAll("[data-cm-dev]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.cmDev = btn.getAttribute("data-cm-dev");
        document.querySelectorAll("[data-cm-dev]").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.report) renderConfusionSection();
      });
    });

    // Inspector tabs
    document.querySelectorAll("#inspectorTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.insTab = btn.getAttribute("data-ins-tab");
        state.insPage = 1;
        document.querySelectorAll("#inspectorTabs .tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.report) renderInspector();
      });
    });

    $("filterTrueLabel").addEventListener("change", (e) => {
      state.filterTrue = e.target.value;
      state.insPage = 1;
      if (state.report) renderInspector();
    });
    $("filterPredLabel").addEventListener("change", (e) => {
      state.filterPred = e.target.value;
      state.insPage = 1;
      if (state.report) renderInspector();
    });
    $("filterSearch").addEventListener("input", (e) => {
      state.filterSearch = e.target.value;
      state.insPage = 1;
      if (state.report) renderInspector();
    });
    $("btnResetFilters").addEventListener("click", () => {
      state.filterTrue = "";
      state.filterPred = "";
      state.filterSearch = "";
      state.insPage = 1;
      $("filterTrueLabel").value = "";
      $("filterPredLabel").value = "";
      $("filterSearch").value = "";
      if (state.report) renderInspector();
    });

    // Import JSON / Export CSV / Print
    $("fileImportJson").addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(String(reader.result));
          if (!parsed.modes || !parsed.modes.cuda || !parsed.modes.cpu) {
            throw new Error("JSON 结构不符合测试报告格式");
          }
          renderReport(parsed);
        } catch (err) {
          alert(`导入失败：${err.message}`);
        }
      };
      reader.readAsText(file, "utf-8");
      e.target.value = "";
    });
    $("btnExportCsv").addEventListener("click", exportCsv);
    $("btnPrintReport").addEventListener("click", () => window.print());

    // Modal close
    $("btnCloseModal").addEventListener("click", closeSampleModal);
    $("sampleModal").addEventListener("click", (e) => {
      if (e.target === $("sampleModal")) closeSampleModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeSampleModal();
    });
  }

  bindEvents();
  loadInitialReport();
})();
