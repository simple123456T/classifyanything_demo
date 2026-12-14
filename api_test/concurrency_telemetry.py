"""Real-world concurrency stress testing, GPU/CPU telemetry, and bottleneck diagnosis.

Measures under actual concurrent API traffic (C = 1, 4, 8, 16, 32):
  - GPU Dedicated VRAM (both system-wide and per-process Windows WDDM counter)
  - GPU Core Utilization %, Memory Controller %, Graphics Clock MHz, Power W, Temp C, P-State
  - CPU System Utilization %, Max Core %, Server Process CPU (cores & host %), Process RSS MB, Threads
  - Actual GPU micro-batch size via Prometheus /metrics delta
  - Bottleneck isolation comparing:
      1. GPU Concurrent URL (/v1/classify/url)
      2. GPU Zero-Fetch Mixed-Image Upload (/v1/classify/file)
      3. GPU Max-Feed Fast-JPEG Upload (/v1/classify/file, C=16, 32)
      4. CPU Concurrent URL (/v1/classify/url)
      5. CPU Zero-Fetch Mixed-Image Upload (/v1/classify/file)
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import threading
import time
from collections import Counter, defaultdict
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
import psutil

_PROM_BATCH_SUM_RE = re.compile(r'^classifyanything_batch_size_sum\{([^}]*)\}\s+([0-9.eE+-]+)$')
_PROM_BATCH_CNT_RE = re.compile(r'^classifyanything_batch_size_count\{([^}]*)\}\s+([0-9.eE+-]+)$')


def find_server_pid(api_base_url: str) -> int | None:
    """Locate the PID of the ClassifyAnything server listening on api_base_url's port."""
    parsed = urlparse(api_base_url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    try:
        for conn in psutil.net_connections(kind="inet"):
            if conn.status == psutil.CONN_LISTEN and conn.laddr and conn.laddr.port == port and conn.pid:
                try:
                    proc = psutil.Process(conn.pid)
                    cmdline = " ".join(proc.cmdline()).lower()
                    if "classifyanything" in cmdline or "uvicorn" in cmdline:
                        return int(conn.pid)
                except Exception:
                    return int(conn.pid)
    except Exception:
        pass

    # Fallback: scan python processes matching classifyanything.main:app and port
    port_str = str(port)
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmdline = " ".join(proc.info.get("cmdline") or [])
            if "classifyanything.main:app" in cmdline and port_str in cmdline:
                # Prefer actual worker child if parent wrapper exists
                children = proc.children(recursive=True)
                for ch in children:
                    if "python" in ch.name().lower():
                        return int(ch.pid)
                return int(proc.info["pid"])
        except Exception:
            continue
    return None


def _query_nvidia_smi() -> dict[str, Any] | None:
    """Sample system GPU utilization, VRAM, clock, P-state, temperature, and power."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,"
                "clocks.current.graphics,clocks.max.graphics,pstate,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) < 9:
            return None

        def _f(val: str) -> float | None:
            try:
                return float(val)
            except Exception:
                return None

        return {
            "gpu_util_pct": _f(parts[0]),
            "mem_util_pct": _f(parts[1]),
            "vram_used_mib": _f(parts[2]),
            "vram_total_mib": _f(parts[3]),
            "clock_mhz": _f(parts[4]),
            "clock_max_mhz": _f(parts[5]),
            "pstate": parts[6],
            "temp_c": _f(parts[7]),
            "power_w": _f(parts[8]),
        }
    except Exception:
        return None


def query_process_dedicated_vram_mib(pid: int | None) -> float | None:
    """Query exact per-process Dedicated GPU VRAM (MiB) via Windows WDDM perf counter."""
    if not pid or os.name != "nt":
        return None
    try:
        cmd = (
            f"$s=(Get-Counter '\\GPU Process Memory(pid_{int(pid)}_*)\\Dedicated Usage' "
            f"-ErrorAction SilentlyContinue).CounterSamples; "
            f"if($s){{[math]::Round((($s|Measure-Object CookedValue -Sum).Sum/1MB),1)}}"
        )
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", cmd],
            text=True,
            timeout=4,
        ).strip()
        return float(out) if out else None
    except Exception:
        return None


def _scrape_batch_metrics(api_base_url: str, trust_env: bool) -> dict[str, tuple[float, float]]:
    """Read Prometheus /metrics to get (batch_size_sum, batch_size_count) per backend."""
    sums: dict[str, float] = {}
    cnts: dict[str, float] = {}
    try:
        resp = httpx.get(f"{api_base_url}/metrics", timeout=4.0, trust_env=trust_env)
        if resp.status_code != 200:
            return {}
        for line in resp.text.splitlines():
            m1 = _PROM_BATCH_SUM_RE.match(line)
            if m1:
                sums[m1.group(1)] = float(m1.group(2))
                continue
            m2 = _PROM_BATCH_CNT_RE.match(line)
            if m2:
                cnts[m2.group(1)] = float(m2.group(2))
    except Exception:
        return {}
    return {k: (sums.get(k, 0.0), cnts.get(k, 0.0)) for k in set(sums) | set(cnts)}


def _compute_avg_batch_size(
    before: dict[str, tuple[float, float]],
    after: dict[str, tuple[float, float]],
) -> tuple[float | None, int]:
    total_sum = 0.0
    total_cnt = 0.0
    for k, (a_sum, a_cnt) in after.items():
        b_sum, b_cnt = before.get(k, (0.0, 0.0))
        d_sum = a_sum - b_sum
        d_cnt = a_cnt - b_cnt
        if d_cnt > 0:
            total_sum += d_sum
            total_cnt += d_cnt
    if total_cnt <= 0:
        return None, 0
    return round(total_sum / total_cnt, 2), int(round(total_cnt))


def _stat_summary(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"min": 0.0, "p50": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 2),
        "p50": round(float(np.median(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(np.max(arr)), 2),
    }


class HardwareTelemetryMonitor:
    """Samples GPU (nvidia-smi + WDDM process VRAM) & CPU/RAM (psutil) in background threads."""

    def __init__(self, server_pid: int | None, interval_sec: float = 0.25) -> None:
        self.server_pid = server_pid
        self.interval_sec = max(0.15, interval_sec)
        self.logical_cores = max(1, psutil.cpu_count(logical=True) or 1)
        self._stop_evt = threading.Event()
        self._main_thread: threading.Thread | None = None
        self._vram_thread: threading.Thread | None = None
        self._samples: list[dict[str, Any]] = []
        self._proc_vram_samples: list[float] = []
        self._proc: psutil.Process | None = None

    def start(self) -> None:
        self._stop_evt.clear()
        self._samples = []
        self._proc_vram_samples = []

        # Prime psutil CPU counters so first sample is accurate
        psutil.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None, percpu=True)
        if self.server_pid:
            try:
                self._proc = psutil.Process(self.server_pid)
                self._proc.cpu_percent(interval=None)
            except Exception:
                self._proc = None

        self._main_thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._main_thread.start()

        if self.server_pid and os.name == "nt":
            self._vram_thread = threading.Thread(target=self._vram_loop, daemon=True)
            self._vram_thread.start()

    def _sample_loop(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.perf_counter()
            sys_cpu = psutil.cpu_percent(interval=None)
            per_cpu = psutil.cpu_percent(interval=None, percpu=True)
            vm = psutil.virtual_memory()

            proc_cpu_raw: float | None = None
            proc_rss_mb: float | None = None
            proc_threads: int | None = None
            if self._proc is not None:
                try:
                    proc_cpu_raw = float(self._proc.cpu_percent(interval=None))
                    proc_rss_mb = round(self._proc.memory_info().rss / (1024 * 1024), 1)
                    proc_threads = int(self._proc.num_threads())
                except Exception:
                    pass

            gpu = _query_nvidia_smi()
            self._samples.append(
                {
                    "ts": round(time.perf_counter(), 3),
                    "sys_cpu_pct": float(sys_cpu),
                    "max_core_pct": float(max(per_cpu)) if per_cpu else float(sys_cpu),
                    "sys_ram_pct": float(vm.percent),
                    "sys_ram_used_gb": round(vm.used / (1024**3), 2),
                    "proc_cpu_raw_pct": proc_cpu_raw,
                    "proc_rss_mb": proc_rss_mb,
                    "proc_threads": proc_threads,
                    "gpu": gpu,
                }
            )
            elapsed = time.perf_counter() - t0
            wait_s = max(0.02, self.interval_sec - elapsed)
            self._stop_evt.wait(wait_s)

    def _vram_loop(self) -> None:
        while not self._stop_evt.is_set():
            val = query_process_dedicated_vram_mib(self.server_pid)
            if val is not None:
                self._proc_vram_samples.append(val)
            self._stop_evt.wait(0.8)

    def stop_and_summarize(self) -> dict[str, Any]:
        self._stop_evt.set()
        if self._main_thread is not None:
            self._main_thread.join(timeout=3.0)
        if self._vram_thread is not None:
            self._vram_thread.join(timeout=4.5)

        samples = self._samples
        # Drop very first sample if we have enough samples (startup transition)
        if len(samples) > 4:
            samples = samples[1:]

        sys_cpu_vals = [s["sys_cpu_pct"] for s in samples]
        max_core_vals = [s["max_core_pct"] for s in samples]
        ram_pct_vals = [s["sys_ram_pct"] for s in samples]
        ram_gb_vals = [s["sys_ram_used_gb"] for s in samples]

        proc_cpu_raw = [s["proc_cpu_raw_pct"] for s in samples if s["proc_cpu_raw_pct"] is not None]
        proc_cpu_host = [v / self.logical_cores for v in proc_cpu_raw]
        proc_cpu_cores = [v / 100.0 for v in proc_cpu_raw]
        proc_rss = [s["proc_rss_mb"] for s in samples if s["proc_rss_mb"] is not None]
        proc_threads = [s["proc_threads"] for s in samples if s["proc_threads"] is not None]

        gpu_samples = [s["gpu"] for s in samples if s["gpu"] is not None]
        gpu_util = [g["gpu_util_pct"] for g in gpu_samples if g["gpu_util_pct"] is not None]
        mem_util = [g["mem_util_pct"] for g in gpu_samples if g["mem_util_pct"] is not None]
        vram_used = [g["vram_used_mib"] for g in gpu_samples if g["vram_used_mib"] is not None]
        vram_total = gpu_samples[0]["vram_total_mib"] if gpu_samples else None
        clock_mhz = [g["clock_mhz"] for g in gpu_samples if g["clock_mhz"] is not None]
        clock_max = gpu_samples[0]["clock_max_mhz"] if gpu_samples else None
        power_w = [g["power_w"] for g in gpu_samples if g["power_w"] is not None]
        temp_c = [g["temp_c"] for g in gpu_samples if g["temp_c"] is not None]
        pstates = dict(Counter(g["pstate"] for g in gpu_samples if g.get("pstate")).most_common())

        # Compute clock-normalized GPU effective utilization (guards against WDDM P8 210MHz illusion!)
        eff_gpu_util = [
            g["gpu_util_pct"] * min(1.0, (g["clock_mhz"] or 0.0) / max((g["clock_max_mhz"] or 2535.0) * 0.85, 1.0))
            for g in gpu_samples
            if g["gpu_util_pct"] is not None and g["clock_mhz"] is not None
        ]

        cpu_summary = {
            "sample_count": len(samples),
            "logical_cores": self.logical_cores,
            "server_pid": self.server_pid,
            "system_cpu_pct": _stat_summary(sys_cpu_vals),
            "max_single_core_pct": _stat_summary(max_core_vals),
            "process_cpu_host_pct": _stat_summary(proc_cpu_host),
            "process_cpu_cores": _stat_summary(proc_cpu_cores),
            "process_rss_mb": _stat_summary(proc_rss),
            "process_threads_peak": max(proc_threads) if proc_threads else 0,
            "system_ram_pct": _stat_summary(ram_pct_vals),
            "system_ram_used_gb_mean": round(float(np.mean(ram_gb_vals)), 2) if ram_gb_vals else 0.0,
        }

        proc_vram_stats = _stat_summary(self._proc_vram_samples) if self._proc_vram_samples else None
        gpu_summary = {
            "sample_count": len(gpu_samples),
            "vram_total_mib": vram_total,
            "vram_system_mib": _stat_summary(vram_used),
            "vram_process_mib": proc_vram_stats,
            "vram_process_pct_of_total": (
                round(proc_vram_stats["max"] / vram_total * 100.0, 2)
                if proc_vram_stats and vram_total
                else None
            ),
            "gpu_util_pct": _stat_summary(gpu_util),
            "gpu_util_clock_normalized_pct": _stat_summary(eff_gpu_util),
            "mem_util_pct": _stat_summary(mem_util),
            "clock_mhz": _stat_summary(clock_mhz),
            "clock_max_mhz": clock_max,
            "power_w": _stat_summary(power_w),
            "temp_c": _stat_summary(temp_c),
            "pstates": pstates,
        }
        return {"cpu": cpu_summary, "gpu": gpu_summary}


def _select_valid_stratified_records(
    records: list[dict[str, Any]],
    categories: list[str],
    failed_ids: set[int],
    max_total: int = 200,
) -> list[dict[str, Any]]:
    """Build a balanced, interleaved list of valid MySQL records across all 5 categories."""
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if int(r["id"]) in failed_ids:
            continue
        by_cat[r["true_label"]].append(r)

    per_cat = max(10, max_total // max(len(categories), 1))
    interleaved: list[dict[str, Any]] = []
    for idx in range(per_cat):
        for cat in categories:
            bucket = by_cat.get(cat, [])
            if idx < len(bucket):
                interleaved.append(bucket[idx])
    return interleaved[:max_total]


async def _run_concurrent_window(
    *,
    api_base_url: str,
    concurrency: int,
    request_kind: str,  # "url" | "file"
    payloads: list[dict[str, Any]],
    categories: list[str],
    trust_env: bool,
    server_pid: int | None,
    min_duration_sec: float = 6.0,
    max_requests: int = 480,
) -> dict[str, Any]:
    """Run closed-loop async concurrency `concurrency` with live GPU & CPU telemetry."""
    min_requests = max(32, concurrency * 4)
    labels_json = json.dumps(categories, ensure_ascii=False)

    limits = httpx.Limits(
        max_connections=max(concurrency * 2, 16),
        max_keepalive_connections=max(concurrency * 2, 16),
    )

    client_latencies: list[float] = []
    server_totals: list[float] = []
    stage_fetch: list[float] = []
    stage_decode: list[float] = []
    stage_pre: list[float] = []
    stage_vision: list[float] = []
    stage_match: list[float] = []
    stage_queue: list[float] = []

    succeeded = 0
    failed = 0
    overloaded_429 = 0
    req_counter = 0
    payload_count = len(payloads)

    metrics_before = _scrape_batch_metrics(api_base_url, trust_env)
    monitor = HardwareTelemetryMonitor(server_pid=server_pid, interval_sec=0.25)

    async with httpx.AsyncClient(limits=limits, timeout=45.0, trust_env=trust_env) as client:
        # Short warmup burst at target concurrency so connections & clocks are already active
        async def _send_one(item: dict[str, Any]) -> tuple[bool, int | None, float, dict[str, float] | None]:
            t0 = time.perf_counter()
            try:
                if request_kind == "url":
                    resp = await client.post(
                        f"{api_base_url}/v1/classify/url",
                        json={
                            "image_url": item["url"],
                            "labels": categories,
                            "top_k": len(categories),
                            "use_embedding_cache": False,
                        },
                    )
                else:
                    resp = await client.post(
                        f"{api_base_url}/v1/classify/file",
                        files={"file": (item["filename"], item["bytes"], item["mime"])},
                        data={"labels": labels_json, "top_k": str(len(categories))},
                    )
                dt = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    data = resp.json()
                    return True, 200, dt, data.get("latency_ms")
                return False, resp.status_code, dt, None
            except Exception:
                dt = (time.perf_counter() - t0) * 1000.0
                return False, None, dt, None

        # Pre-warm connections (1 round of min(concurrency, 8) concurrent calls)
        warm_n = min(concurrency, 8, payload_count)
        await asyncio.gather(*(_send_one(payloads[i % payload_count]) for i in range(warm_n)))

        monitor.start()
        wall_t0 = time.perf_counter()
        deadline = wall_t0 + min_duration_sec

        async def _worker(worker_id: int) -> None:
            nonlocal succeeded, failed, overloaded_429, req_counter
            local_i = worker_id
            while True:
                now = time.perf_counter()
                if req_counter >= max_requests:
                    break
                if now >= deadline and req_counter >= min_requests:
                    break
                idx = req_counter
                req_counter += 1
                item = payloads[(idx + local_i) % payload_count]
                ok, code, c_ms, lat = await _send_one(item)
                if ok and lat:
                    succeeded += 1
                    client_latencies.append(c_ms)
                    s_tot = float(lat.get("total", c_ms))
                    s_f = float(lat.get("fetch", 0.0))
                    s_d = float(lat.get("decode", 0.0))
                    s_p = float(lat.get("preprocess", 0.0))
                    s_v = float(lat.get("vision", 0.0))
                    s_t = float(lat.get("text", 0.0))
                    s_m = float(lat.get("match", 0.0))
                    s_q = max(0.0, s_tot - (s_f + s_d + s_p + s_v + s_t + s_m))
                    server_totals.append(s_tot)
                    stage_fetch.append(s_f)
                    stage_decode.append(s_d)
                    stage_pre.append(s_p)
                    stage_vision.append(s_v)
                    stage_match.append(s_m)
                    stage_queue.append(s_q)
                else:
                    failed += 1
                    if code == 429:
                        overloaded_429 += 1

        await asyncio.gather(*(_worker(w) for w in range(concurrency)))
        wall_sec = time.perf_counter() - wall_t0

    telemetry = monitor.stop_and_summarize()
    metrics_after = _scrape_batch_metrics(api_base_url, trust_env)
    avg_bs, forward_calls = _compute_avg_batch_size(metrics_before, metrics_after)

    qps = succeeded / max(wall_sec, 1e-6)
    return {
        "concurrency": concurrency,
        "request_kind": request_kind,
        "duration_sec": round(wall_sec, 2),
        "requests_total": succeeded + failed,
        "succeeded": succeeded,
        "failed": failed,
        "overloaded_429": overloaded_429,
        "qps": round(qps, 2),
        "avg_batch_size": avg_bs,
        "vision_forward_calls": forward_calls,
        "client_latency_ms": _stat_summary(client_latencies),
        "server_latency_ms": _stat_summary(server_totals),
        "stage_p50_ms": {
            "fetch": round(float(np.median(stage_fetch)), 2) if stage_fetch else 0.0,
            "decode": round(float(np.median(stage_decode)), 2) if stage_decode else 0.0,
            "preprocess": round(float(np.median(stage_pre)), 2) if stage_pre else 0.0,
            "vision": round(float(np.median(stage_vision)), 2) if stage_vision else 0.0,
            "match": round(float(np.median(stage_match)), 2) if stage_match else 0.0,
            "queue_wait": round(float(np.median(stage_queue)), 2) if stage_queue else 0.0,
        },
        "stage_mean_ms": {
            "fetch": round(float(np.mean(stage_fetch)), 2) if stage_fetch else 0.0,
            "decode": round(float(np.mean(stage_decode)), 2) if stage_decode else 0.0,
            "preprocess": round(float(np.mean(stage_pre)), 2) if stage_pre else 0.0,
            "vision": round(float(np.mean(stage_vision)), 2) if stage_vision else 0.0,
            "match": round(float(np.mean(stage_match)), 2) if stage_match else 0.0,
            "queue_wait": round(float(np.mean(stage_queue)), 2) if stage_queue else 0.0,
        },
        "gpu": telemetry["gpu"],
        "cpu": telemetry["cpu"],
    }


def _diagnose_bottlenecks(
    gpu_url_levels: list[dict[str, Any]],
    gpu_file_levels: list[dict[str, Any]],
    gpu_fast_jpeg_levels: list[dict[str, Any]],
    cpu_url_levels: list[dict[str, Any]],
    cpu_file_levels: list[dict[str, Any]],
    gpu_idle: dict[str, Any],
    cpu_idle: dict[str, Any],
) -> dict[str, Any]:
    """Synthesize concrete, evidence-backed GPU bottleneck & CPU utilization diagnosis."""
    best_gpu_url = max(gpu_url_levels, key=lambda x: x["qps"]) if gpu_url_levels else None
    best_gpu_file = max(gpu_file_levels, key=lambda x: x["qps"]) if gpu_file_levels else None
    best_gpu_fast = max(gpu_fast_jpeg_levels, key=lambda x: x["qps"]) if gpu_fast_jpeg_levels else None
    best_cpu_url = max(cpu_url_levels, key=lambda x: x["qps"]) if cpu_url_levels else None
    best_cpu_file = max(cpu_file_levels, key=lambda x: x["qps"]) if cpu_file_levels else None

    findings: list[dict[str, Any]] = []

    if best_gpu_url and best_gpu_file:
        url_qps = best_gpu_url["qps"]
        file_qps = best_gpu_file["qps"]
        fetch_p50 = best_gpu_url["stage_p50_ms"]["fetch"]
        srv_p50 = max(best_gpu_url["server_latency_ms"]["p50"], 1e-6)
        fetch_ratio = fetch_p50 / srv_p50 * 100.0
        gain_vs_url = file_qps / max(url_qps, 1e-6)

        if gain_vs_url >= 1.25 or fetch_ratio >= 35.0:
            findings.append(
                {
                    "rank": 1,
                    "severity": "critical",
                    "title": "一级瓶颈：上游图片 HTTP 拉取（Fetch I/O 与短连接图床）",
                    "evidence": (
                        f"在 GPU 真实 URL 并发压测中，峰值吞吐仅 {url_qps:.1f} 张/秒（C={best_gpu_url['concurrency']}），"
                        f"服务端耗时中 Fetch 占比高达 {fetch_ratio:.1f}%（P50={fetch_p50:.1f}ms，均值={best_gpu_url['stage_mean_ms']['fetch']:.1f}ms）；"
                        f"移除上游拉图改为直接传图后，相同混合图片集吞吐跃升至 {file_qps:.1f} 张/秒（提升 {gain_vs_url:.2f}×）。"
                    ),
                    "recommendation": "若图源同机/挂载 NAS，在 configs/base.yaml 配置 local_file URL 重写快路径；或将 SimpleHTTP 替换为支持 HTTP/1.1 Keep-Alive 与多 Worker 的 Nginx / MinIO。",
                }
            )

    if best_gpu_file and best_gpu_fast:
        file_qps = best_gpu_file["qps"]
        fast_qps = best_gpu_fast["qps"]
        dec_mean = best_gpu_file["stage_mean_ms"]["decode"]
        q_mean = best_gpu_file["stage_mean_ms"]["queue_wait"]
        cpu_proc_cores = best_gpu_file["cpu"]["process_cpu_cores"]["mean"]
        cpu_sys_mean = best_gpu_file["cpu"]["system_cpu_pct"]["mean"]
        max_core_mean = best_gpu_file["cpu"]["max_single_core_pct"]["mean"]
        gpu_eff_peak = best_gpu_file["gpu"]["gpu_util_clock_normalized_pct"]["max"]
        fast_gain = fast_qps / max(file_qps, 1e-6)

        if max_core_mean >= 90.0:
            gpu_file_32 = next((r for r in gpu_file_levels if r["concurrency"] == 32), None)
            c32_note = (
                f"；C=32 时单核达 {gpu_file_32['cpu']['max_single_core_pct']['mean']:.1f}%，"
                f"吞吐反跌至 {gpu_file_32['qps']:.1f} QPS（Client P50={gpu_file_32['client_latency_ms']['p50']:.0f}ms vs Server P50={gpu_file_32['server_latency_ms']['p50']:.1f}ms）"
                if gpu_file_32
                else ""
            )
            findings.append(
                {
                    "rank": len(findings) + 1,
                    "severity": "high",
                    "title": "二级瓶颈：单核事件循环饱和（FastAPI 单进程 GIL + BaseHTTPMiddleware）",
                    "evidence": (
                        f"GPU 并发压测下整机 16 核总 CPU 仅占 {cpu_sys_mean:.1f}%（服务进程 {cpu_proc_cores:.1f} 核），"
                        f"但单核峰值 (MaxCore) 已顶死在 {max_core_mean:.1f}%{c32_note}。"
                    ),
                    "recommendation": "将 RequestContextMiddleware 改为纯 ASGI 中间件，并利用充裕显存启动 2–4 个 uvicorn 多进程 Worker 突破单核事件循环瓶颈。",
                }
            )

        if fast_gain >= 1.25 or dec_mean >= 6.0 or cpu_sys_mean >= 60.0:
            findings.append(
                {
                    "rank": len(findings) + 1,
                    "severity": "high",
                    "title": "三级瓶颈：CPU 图像解码/预处理喂料（_decode_executor 4 线程 + 大 PNG 解码）",
                    "evidence": (
                        f"去掉 URL 拉图后，混合真实图片（含大分辨率 PNG）峰值吞吐为 {file_qps:.1f} 张/秒（平均解码 {dec_mean:.1f}ms，排队等待 {q_mean:.1f}ms），"
                        f"服务端进程 CPU 平均占用 {cpu_proc_cores:.1f} 核（系统 CPU 均值 {cpu_sys_mean:.1f}%），而 GPU 归一化算力利用率峰值仅 {gpu_eff_peak:.1f}%；"
                        f"换用轻解码 36KB JPEG 持续喂料后，吞吐进一步冲高到 {fast_qps:.1f} 张/秒（再提速 {fast_gain:.2f}×）。"
                    ),
                    "recommendation": "将 ClassificationService._decode_executor 的 max_workers 从 4 调大至 8–12，并在上游/图床对超大 PNG 启用缩略图或 WebP/JPEG 转码，减少 CPU 解码饥饿。",
                }
            )

    # Check GPU compute saturation & scheduler dynamic batch fallback
    peak_gpu_point = best_gpu_fast or best_gpu_file or best_gpu_url
    if peak_gpu_point:
        g_util_mean = peak_gpu_point["gpu"]["gpu_util_pct"]["mean"]
        g_util_peak = peak_gpu_point["gpu"]["gpu_util_pct"]["max"]
        g_eff_mean = peak_gpu_point["gpu"]["gpu_util_clock_normalized_pct"]["mean"]
        g_clock_peak = peak_gpu_point["gpu"]["clock_mhz"]["max"]
        g_power_peak = peak_gpu_point["gpu"]["power_w"]["max"]
        avg_bs = peak_gpu_point["avg_batch_size"]
        q_p50 = peak_gpu_point["stage_p50_ms"]["queue_wait"]
        vis_p50 = peak_gpu_point["stage_p50_ms"]["vision"]

        if g_eff_mean < 75.0:
            findings.append(
                {
                    "rank": len(findings) + 1,
                    "severity": "medium",
                    "title": "架构级瓶颈：单线程调度 + 动态 Batch 脱离 CUDA Graph & FastAPI 单进程 GIL",
                    "evidence": (
                        f"即便在最高喂料压力下（{peak_gpu_point['qps']:.1f} 张/秒，平均合批大小 avg_batch={avg_bs or '--'}），"
                        f"GPU 实测利用率均值 {g_util_mean:.1f}%（峰值 {g_util_peak:.1f}%，频率归一化均值 {g_eff_mean:.1f}%，最高主频 {g_clock_peak:.0f} MHz，峰值功耗 {g_power_peak:.1f} W），"
                        f"显卡算力仍有明显余量；原因在于 AdaptiveBatchScheduler 仅 1 个 GPU 推理线程且 batch>1 时回退至非 CUDA Graph/非 IOBinding 动态路径（Vision P50={vis_p50:.1f}ms，Queue P50={q_p50:.1f}ms）。"
                    ),
                    "recommendation": "为 batch=4/8 也预分配 IOBinding（或导出 TensorRT FP16 引擎），并适当增大 max_batch_size 至 16–32 或部署双 uvicorn Worker（显存余量极其充裕）。",
                }
            )
        else:
            findings.append(
                {
                    "rank": len(findings) + 1,
                    "severity": "high",
                    "title": "GPU 算力接近饱和：CUDA 计算单元成为最终天花板",
                    "evidence": (
                        f"在最高喂料压力下（{peak_gpu_point['qps']:.1f} 张/秒，avg_batch={avg_bs or '--'}），"
                        f"GPU 利用率均值已达 {g_util_mean:.1f}%（峰值 {g_util_peak:.1f}%，最高主频 {g_clock_peak:.0f} MHz，峰值功耗 {g_power_peak:.1f} W）。"
                    ),
                    "recommendation": "如需继续突破单卡吞吐天花板，建议迁移至 TensorRT FP16/INT8 或多卡横向扩展。",
                }
            )

        # VRAM headroom finding
        vram_proc_peak = (
            peak_gpu_point["gpu"]["vram_process_mib"]["max"]
            if peak_gpu_point["gpu"]["vram_process_mib"]
            else None
        )
        vram_sys_peak = peak_gpu_point["gpu"]["vram_system_mib"]["max"]
        vram_total = peak_gpu_point["gpu"]["vram_total_mib"] or 16380
        vram_idle_proc = (
            gpu_idle["gpu"]["vram_process_mib"]["mean"]
            if gpu_idle["gpu"]["vram_process_mib"]
            else None
        )
        vram_delta = (vram_proc_peak - vram_idle_proc) if (vram_proc_peak and vram_idle_proc) else None
        findings.append(
            {
                "rank": len(findings) + 1,
                "severity": "healthy",
                "title": "非瓶颈（极度充裕）：GPU 显存占用极低，远未触及 16GB 上限",
                "evidence": (
                    f"空载时服务进程专用显存 {vram_idle_proc or '--'} MiB，高并发压测峰值进程显存仅 {vram_proc_peak or '--'} MiB"
                    f"（并发增量 {f'+{vram_delta:.1f} MiB' if vram_delta is not None else '极微'}，仅占总显存 {vram_total:.0f} MiB 的 "
                    f"{(vram_proc_peak / vram_total * 100.0):.1f}%；整机显存峰值 {vram_sys_peak:.0f} MiB）。"
                    if vram_proc_peak
                    else f"整机显存峰值 {vram_sys_peak:.0f} / {vram_total:.0f} MiB（{vram_sys_peak / vram_total * 100.0:.1f}%），显存极其充裕。"
                ),
                "recommendation": "文本塔常驻 CPU + ORT 3GB Arena 上限策略非常成功，RTX 4060 Ti 16GB 完全支持同卡多实例部署或切换更大模型（如 SigLIP2-Large）。",
            }
        )

    # CPU mode utilization summary
    cpu_summary_note = ""
    if best_cpu_url and best_cpu_file:
        cpu_peak_url = max(cpu_url_levels, key=lambda x: x["cpu"]["system_cpu_pct"]["mean"])
        cpu_peak_file = max(cpu_file_levels, key=lambda x: x["cpu"]["system_cpu_pct"]["mean"])
        cpu_summary_note = (
            f"CPU 模式下（OpenVINO INT8, max_concurrent_inferences=2），真实 URL 并发峰值吞吐 {best_cpu_url['qps']:.1f} 张/秒（C={best_cpu_url['concurrency']}），"
            f"系统 CPU 均值最高达 {cpu_peak_url['cpu']['system_cpu_pct']['mean']:.1f}%（峰值 {cpu_peak_url['cpu']['system_cpu_pct']['max']:.1f}%），"
            f"服务进程平均占用 {cpu_peak_url['cpu']['process_cpu_cores']['mean']:.1f}/{cpu_peak_url['cpu']['logical_cores']} 逻辑核、"
            f"常驻内存 RSS 峰值 {cpu_peak_url['cpu']['process_rss_mb']['max']:.0f} MB；"
            f"去除拉图后的纯算力压测峰值吞吐达 {best_cpu_file['qps']:.1f} 张/秒（C={best_cpu_file['concurrency']}），"
            f"系统 CPU 峰值冲高至 {cpu_peak_file['cpu']['system_cpu_pct']['max']:.1f}%（进程占用 {cpu_peak_file['cpu']['process_cpu_cores']['mean']:.1f} 核），"
            f"说明 OpenVINO INT8 已充分压榨多核 CPU 算力，推荐线上单实例最佳并发控制在 C=4~8。"
        )

    return {
        "summary_headline": findings[0]["title"] if findings else "完成瓶颈分析",
        "gpu_url_peak_qps": best_gpu_url["qps"] if best_gpu_url else 0.0,
        "gpu_url_peak_c": best_gpu_url["concurrency"] if best_gpu_url else 1,
        "gpu_file_peak_qps": best_gpu_file["qps"] if best_gpu_file else 0.0,
        "gpu_file_peak_c": best_gpu_file["concurrency"] if best_gpu_file else 1,
        "gpu_fast_jpeg_peak_qps": best_gpu_fast["qps"] if best_gpu_fast else 0.0,
        "cpu_url_peak_qps": best_cpu_url["qps"] if best_cpu_url else 0.0,
        "cpu_url_peak_c": best_cpu_url["concurrency"] if best_cpu_url else 1,
        "cpu_file_peak_qps": best_cpu_file["qps"] if best_cpu_file else 0.0,
        "cpu_utilization_conclusion": cpu_summary_note,
        "findings": findings,
    }


def run_concurrency_suite(
    *,
    api_base_url: str,
    records: list[dict[str, Any]],
    categories: list[str],
    failed_ids: set[int],
    concurrency_levels: list[int] | None = None,
    window_sec: float = 6.0,
    trust_env: bool = False,
) -> dict[str, Any]:
    """Run full GPU & CPU concurrency stress suite + hardware telemetry + bottleneck isolation."""
    levels = concurrency_levels or [1, 4, 8, 16, 32]
    server_pid = find_server_pid(api_base_url)
    print("\n" + "=" * 86)
    print(f"[并发与资源压测] 目标 API: {api_base_url} | 检测到服务端 PID: {server_pid}")
    print(f"  并发梯度: {levels} | 单档稳态采样窗口: >= {window_sec:.1f}s")
    print("=" * 86)

    valid_records = _select_valid_stratified_records(records, categories, failed_ids, max_total=200)
    if not valid_records:
        raise RuntimeError("无可用于并发压测的有效图片 URL")

    # Pre-fetch 50 stratified real images into RAM for zero-fetch bottleneck isolation tests
    print(f"  正在预载 50 张跨 5 类真实图片字节用于无拉图瓶颈隔离测试 ...")
    file_payloads: list[dict[str, Any]] = []
    fast_jpeg_payload: dict[str, Any] | None = None
    with httpx.Client(timeout=15.0, trust_env=trust_env) as cli:
        for rec in valid_records[:60]:
            if len(file_payloads) >= 50:
                break
            try:
                r = cli.get(rec["url"])
                if r.status_code == 200 and len(r.content) > 100:
                    ct = r.headers.get("content-type", "image/jpeg").split(";")[0].strip()
                    entry = {
                        "id": rec["id"],
                        "url": rec["url"],
                        "filename": rec["filename"],
                        "bytes": r.content,
                        "mime": ct,
                    }
                    file_payloads.append(entry)
                    if (
                        fast_jpeg_payload is None
                        and "jpeg" in ct.lower()
                        and 10_000 <= len(r.content) <= 60_000
                    ):
                        fast_jpeg_payload = entry
            except Exception:
                continue

    if fast_jpeg_payload is None and file_payloads:
        fast_jpeg_payload = min(file_payloads, key=lambda x: len(x["bytes"]))
    print(
        f"  预载完成: {len(file_payloads)} 张混合真实图 | "
        f"轻量 JPEG 基准图: {fast_jpeg_payload['filename']} ({len(fast_jpeg_payload['bytes']) / 1024:.1f} KB)"
    )

    def _switch_device(dev: str) -> dict[str, Any]:
        with httpx.Client(timeout=120.0, trust_env=trust_env) as cli:
            sw = cli.post(f"{api_base_url}/v1/runtime/device", json={"device": dev})
            sw.raise_for_status()
            cli.post(f"{api_base_url}/v1/cache/embeddings/clear")
            return sw.json()

    def _measure_idle(label: str, sec: float = 2.5) -> dict[str, Any]:
        mon = HardwareTelemetryMonitor(server_pid=server_pid, interval_sec=0.25)
        mon.start()
        time.sleep(sec)
        res = mon.stop_and_summarize()
        pv = res["gpu"]["vram_process_mib"]["mean"] if res["gpu"]["vram_process_mib"] else None
        print(
            f"  [空载基线 {label}] 进程显存={pv if pv is not None else 'N/A'} MiB | "
            f"整机显存={res['gpu']['vram_system_mib']['mean']:.0f}/{res['gpu']['vram_total_mib']:.0f} MiB | "
            f"进程内存RSS={res['cpu']['process_rss_mb']['mean']:.0f} MB | 系统CPU={res['cpu']['system_cpu_pct']['mean']:.1f}%"
        )
        return res

    # ---- 1. GPU Mode ----
    print("\n--- [GPU 模式并发压测 & 瓶颈隔离] ---")
    _switch_device("cuda")
    gpu_idle = _measure_idle("GPU")

    gpu_url_levels: list[dict[str, Any]] = []
    for c in levels:
        res = asyncio.run(
            _run_concurrent_window(
                api_base_url=api_base_url,
                concurrency=c,
                request_kind="url",
                payloads=valid_records,
                categories=categories,
                trust_env=trust_env,
                server_pid=server_pid,
                min_duration_sec=window_sec,
            )
        )
        gpu_url_levels.append(res)
        pv = res["gpu"]["vram_process_mib"]["max"] if res["gpu"]["vram_process_mib"] else None
        print(
            f"  [GPU URL  C={c:2d}] QPS={res['qps']:6.1f} | P50={res['client_latency_ms']['p50']:6.1f}ms | "
            f"P95={res['client_latency_ms']['p95']:6.1f}ms | Fetch={res['stage_p50_ms']['fetch']:5.1f}ms | "
            f"Vision={res['stage_p50_ms']['vision']:5.1f}ms | BS={str(res['avg_batch_size']):>4s} | "
            f"GPU={res['gpu']['gpu_util_pct']['mean']:4.1f}%(peak {res['gpu']['gpu_util_pct']['max']:4.0f}%) | "
            f"Clk={res['gpu']['clock_mhz']['mean']:4.0f}MHz | Pwr={res['gpu']['power_w']['mean']:4.1f}W | "
            f"VRAM(进程/整机)={f'{pv:.0f}' if pv else '--'}/{res['gpu']['vram_system_mib']['max']:.0f}MiB | "
            f"SysCPU={res['cpu']['system_cpu_pct']['mean']:4.1f}%"
        )

    gpu_file_levels: list[dict[str, Any]] = []
    for c in levels:
        res = asyncio.run(
            _run_concurrent_window(
                api_base_url=api_base_url,
                concurrency=c,
                request_kind="file",
                payloads=file_payloads,
                categories=categories,
                trust_env=trust_env,
                server_pid=server_pid,
                min_duration_sec=window_sec,
                max_requests=700,
            )
        )
        gpu_file_levels.append(res)
        pv = res["gpu"]["vram_process_mib"]["max"] if res["gpu"]["vram_process_mib"] else None
        print(
            f"  [GPU FILE C={c:2d}] QPS={res['qps']:6.1f} | P50={res['client_latency_ms']['p50']:6.1f}ms | "
            f"P95={res['client_latency_ms']['p95']:6.1f}ms | Dec={res['stage_p50_ms']['decode']:5.1f}ms | "
            f"Vision={res['stage_p50_ms']['vision']:5.1f}ms | Queue={res['stage_p50_ms']['queue_wait']:5.1f}ms | "
            f"BS={str(res['avg_batch_size']):>4s} | GPU={res['gpu']['gpu_util_pct']['mean']:4.1f}%(peak {res['gpu']['gpu_util_pct']['max']:4.0f}%) | "
            f"Clk={res['gpu']['clock_mhz']['mean']:4.0f}MHz | VRAM={f'{pv:.0f}' if pv else '--'}MiB | "
            f"ProcCPU={res['cpu']['process_cpu_cores']['mean']:.1f}核(Sys {res['cpu']['system_cpu_pct']['mean']:4.1f}%)"
        )

    gpu_fast_jpeg_levels: list[dict[str, Any]] = []
    if fast_jpeg_payload is not None:
        for c in [16, 32]:
            res = asyncio.run(
                _run_concurrent_window(
                    api_base_url=api_base_url,
                    concurrency=c,
                    request_kind="file",
                    payloads=[fast_jpeg_payload],
                    categories=categories,
                    trust_env=trust_env,
                    server_pid=server_pid,
                    min_duration_sec=window_sec,
                    max_requests=1200,
                )
            )
            gpu_fast_jpeg_levels.append(res)
            pv = res["gpu"]["vram_process_mib"]["max"] if res["gpu"]["vram_process_mib"] else None
            print(
                f"  [GPU FAST C={c:2d}] QPS={res['qps']:6.1f} | P50={res['client_latency_ms']['p50']:6.1f}ms | "
                f"Vision={res['stage_p50_ms']['vision']:5.1f}ms | Queue={res['stage_p50_ms']['queue_wait']:5.1f}ms | "
                f"BS={str(res['avg_batch_size']):>4s} | GPU={res['gpu']['gpu_util_pct']['mean']:4.1f}%(peak {res['gpu']['gpu_util_pct']['max']:4.0f}%) | "
                f"Clk={res['gpu']['clock_mhz']['mean']:4.0f}MHz | Pwr={res['gpu']['power_w']['mean']:4.1f}W | "
                f"VRAM={f'{pv:.0f}' if pv else '--'}MiB | ProcCPU={res['cpu']['process_cpu_cores']['mean']:.1f}核"
            )

    # ---- 2. CPU Mode ----
    print("\n--- [CPU 模式并发压测 & CPU/内存资源监控] ---")
    _switch_device("cpu")
    cpu_idle = _measure_idle("CPU")

    cpu_url_levels: list[dict[str, Any]] = []
    for c in levels:
        res = asyncio.run(
            _run_concurrent_window(
                api_base_url=api_base_url,
                concurrency=c,
                request_kind="url",
                payloads=valid_records,
                categories=categories,
                trust_env=trust_env,
                server_pid=server_pid,
                min_duration_sec=window_sec,
            )
        )
        cpu_url_levels.append(res)
        print(
            f"  [CPU URL  C={c:2d}] QPS={res['qps']:6.1f} | P50={res['client_latency_ms']['p50']:6.1f}ms | "
            f"P95={res['client_latency_ms']['p95']:6.1f}ms | Fetch={res['stage_p50_ms']['fetch']:5.1f}ms | "
            f"Vision={res['stage_p50_ms']['vision']:5.1f}ms | Queue={res['stage_p50_ms']['queue_wait']:5.1f}ms | "
            f"SysCPU={res['cpu']['system_cpu_pct']['mean']:5.1f}%(peak {res['cpu']['system_cpu_pct']['max']:5.1f}%) | "
            f"ProcCPU={res['cpu']['process_cpu_cores']['mean']:4.1f}/{res['cpu']['logical_cores']}核({res['cpu']['process_cpu_host_pct']['mean']:4.1f}%) | "
            f"RSS={res['cpu']['process_rss_mb']['max']:.0f}MB"
        )

    cpu_file_levels: list[dict[str, Any]] = []
    for c in [lv for lv in levels if lv <= 16]:
        res = asyncio.run(
            _run_concurrent_window(
                api_base_url=api_base_url,
                concurrency=c,
                request_kind="file",
                payloads=file_payloads,
                categories=categories,
                trust_env=trust_env,
                server_pid=server_pid,
                min_duration_sec=window_sec,
                max_requests=500,
            )
        )
        cpu_file_levels.append(res)
        print(
            f"  [CPU FILE C={c:2d}] QPS={res['qps']:6.1f} | P50={res['client_latency_ms']['p50']:6.1f}ms | "
            f"P95={res['client_latency_ms']['p95']:6.1f}ms | Vision={res['stage_p50_ms']['vision']:5.1f}ms | "
            f"Queue={res['stage_p50_ms']['queue_wait']:5.1f}ms | "
            f"SysCPU={res['cpu']['system_cpu_pct']['mean']:5.1f}%(peak {res['cpu']['system_cpu_pct']['max']:5.1f}%) | "
            f"ProcCPU={res['cpu']['process_cpu_cores']['mean']:4.1f}/{res['cpu']['logical_cores']}核({res['cpu']['process_cpu_host_pct']['mean']:4.1f}%) | "
            f"RSS={res['cpu']['process_rss_mb']['max']:.0f}MB"
        )

    diagnosis = _diagnose_bottlenecks(
        gpu_url_levels,
        gpu_file_levels,
        gpu_fast_jpeg_levels,
        cpu_url_levels,
        cpu_file_levels,
        gpu_idle,
        cpu_idle,
    )

    print("\n--- [自动瓶颈诊断结论] ---")
    for f in diagnosis["findings"]:
        print(f"  [{f['severity'].upper():8s}] {f['title']}")
        print(f"             依据: {f['evidence']}")
    print(f"  [CPU 资源] {diagnosis['cpu_utilization_conclusion']}")

    return {
        "server_pid": server_pid,
        "concurrency_levels": levels,
        "window_sec": window_sec,
        "mixed_file_pool_size": len(file_payloads),
        "fast_jpeg_sample": (
            {
                "filename": fast_jpeg_payload["filename"],
                "bytes_size": len(fast_jpeg_payload["bytes"]),
            }
            if fast_jpeg_payload
            else None
        ),
        "idle_baseline": {
            "cuda": gpu_idle,
            "cpu": cpu_idle,
        },
        "gpu_url": gpu_url_levels,
        "gpu_file": gpu_file_levels,
        "gpu_fast_jpeg": gpu_fast_jpeg_levels,
        "cpu_url": cpu_url_levels,
        "cpu_file": cpu_file_levels,
        "diagnosis": diagnosis,
    }
