/**
 * NKC-Web v1 — Benchmark Harness
 * FPS counter + GPU timestamp query + memory monitor
 * RC://nkc.web.v1.0.0-rc
 */

// ─────────────────────────────────────────────
// FPS COUNTER
// ─────────────────────────────────────────────

let _fpsFrameCount = 0;
let _fpsLastTime = performance.now();
let _fpsHistory = [];
const FPS_WINDOW = 60; // keep last 60 samples

export function benchFrameTick() {
  _fpsFrameCount++;
}

export function startFPSCounter(onSample) {
  setInterval(() => {
    const now = performance.now();
    const elapsed = now - _fpsLastTime;
    const fps = _fpsFrameCount / (elapsed / 1000);

    _fpsHistory.push(fps);
    if (_fpsHistory.length > FPS_WINDOW) _fpsHistory.shift();

    const avg = _fpsHistory.reduce((a, b) => a + b, 0) / _fpsHistory.length;
    const min = Math.min(..._fpsHistory);

    _fpsFrameCount = 0;
    _fpsLastTime = now;

    if (onSample) onSample({ fps: Math.round(fps), avg: Math.round(avg), min: Math.round(min) });
  }, 1000);
}

export function getFPSSummary() {
  if (_fpsHistory.length === 0) return null;
  const avg = _fpsHistory.reduce((a, b) => a + b, 0) / _fpsHistory.length;
  const min = Math.min(..._fpsHistory);
  const max = Math.max(..._fpsHistory);
  return {
    samples: _fpsHistory.length,
    avg: Math.round(avg),
    min: Math.round(min),
    max: Math.round(max),
  };
}

// ─────────────────────────────────────────────
// GPU TIMESTAMP QUERY (WebGPU)
// ─────────────────────────────────────────────

let _gpuTimingHistory = [];
const GPU_WINDOW = 60;

/**
 * Wrap a GPU encoder pass with timestamp queries.
 * Returns gpu frame time in ms after resolve.
 *
 * Usage:
 *   const { encoder, resolveGpuTime } = createTimedEncoder(device);
 *   // ... encoder.beginComputePass() etc ...
 *   device.queue.submit([encoder.finish()]);
 *   const ms = await resolveGpuTime();
 */
export function createTimedEncoder(device) {
  const features = device.features;
  const supportsTimestamp = features.has("timestamp-query");

  let querySet = null;
  let resolveBuffer = null;
  let readBuffer = null;

  const encoder = device.createCommandEncoder();

  if (supportsTimestamp) {
    querySet = device.createQuerySet({ type: "timestamp", count: 2 });
    resolveBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    readBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    encoder.writeTimestamp(querySet, 0); // START
  }

  async function resolveGpuTime() {
    if (!supportsTimestamp) return null;

    encoder.writeTimestamp(querySet, 1); // END
    encoder.resolveQuerySet(querySet, 0, 2, resolveBuffer, 0);
    encoder.copyBufferToBuffer(resolveBuffer, 0, readBuffer, 0, 16);

    // caller must submit encoder BEFORE calling resolveGpuTime
    await readBuffer.mapAsync(GPUMapMode.READ);
    const data = new BigUint64Array(readBuffer.getMappedRange());
    const ns = Number(data[1] - data[0]);
    readBuffer.unmap();

    const ms = ns / 1_000_000;
    _gpuTimingHistory.push(ms);
    if (_gpuTimingHistory.length > GPU_WINDOW) _gpuTimingHistory.shift();

    // cleanup
    querySet.destroy();
    resolveBuffer.destroy();
    readBuffer.destroy();

    return ms;
  }

  return { encoder, resolveGpuTime };
}

export function getGPUTimingSummary() {
  if (_gpuTimingHistory.length === 0) return null;
  const avg = _gpuTimingHistory.reduce((a, b) => a + b, 0) / _gpuTimingHistory.length;
  const max = Math.max(..._gpuTimingHistory);
  const min = Math.min(..._gpuTimingHistory);
  return {
    samples: _gpuTimingHistory.length,
    avg_ms: avg.toFixed(2),
    max_ms: max.toFixed(2),
    min_ms: min.toFixed(2),
    over_40ms: _gpuTimingHistory.filter((v) => v > 40).length,
  };
}

// ─────────────────────────────────────────────
// MEMORY MONITOR (JS heap + Wasm)
// ─────────────────────────────────────────────

let _memHistory = [];
const MEM_WINDOW = 30;

export function sampleMemory(wasmMemory) {
  const entry = {};

  // JS heap (Chrome only)
  if (performance.memory) {
    entry.jsHeapMB = (performance.memory.usedJSHeapSize / 1024 / 1024).toFixed(1);
    entry.jsHeapLimitMB = (performance.memory.jsHeapSizeLimit / 1024 / 1024).toFixed(1);
  }

  // Wasm linear memory
  if (wasmMemory) {
    entry.wasmMB = (wasmMemory.buffer.byteLength / 1024 / 1024).toFixed(1);
  }

  entry.ts = Date.now();
  _memHistory.push(entry);
  if (_memHistory.length > MEM_WINDOW) _memHistory.shift();
  return entry;
}

export function getMemSummary() {
  return _memHistory.length > 0 ? _memHistory[_memHistory.length - 1] : null;
}

// ─────────────────────────────────────────────
// HUD OVERLAY (DOM)
// ─────────────────────────────────────────────

let _hudEl = null;

export function mountBenchHUD(nodeCount) {
  _hudEl = document.createElement("div");
  _hudEl.id = "bench-hud";
  Object.assign(_hudEl.style, {
    position: "fixed",
    top: "8px",
    right: "8px",
    background: "rgba(0,0,0,0.72)",
    color: "#00ff88",
    fontFamily: "monospace",
    fontSize: "12px",
    padding: "8px 12px",
    borderRadius: "6px",
    zIndex: "9999",
    lineHeight: "1.7",
    minWidth: "200px",
    pointerEvents: "none",
  });
  document.body.appendChild(_hudEl);

  // start FPS sampling -> update HUD
  startFPSCounter(({ fps, avg, min }) => {
    const gpu = getGPUTimingSummary();
    const mem = getMemSummary();

    const target = nodeCount >= 1_000_000 ? 25 : nodeCount >= 300_000 ? 40 : 60;
    const fpsColor = fps >= target ? "#00ff88" : fps >= target * 0.8 ? "#ffcc00" : "#ff4444";

    _hudEl.innerHTML = [
      `<span style="color:#aaa">NKC-Web v1 RC</span>`,
      `nodes: <b>${nodeCount.toLocaleString()}</b>`,
      `fps: <b style="color:${fpsColor}">${fps}</b>  avg:${avg}  min:${min}`,
      gpu
        ? `gpu: avg <b>${gpu.avg_ms}ms</b>  max:${gpu.max_ms}ms  >40ms:${gpu.over_40ms}`
        : `gpu: <span style="color:#888">no timestamp-query</span>`,
      mem
        ? `mem: js ${mem.jsHeapMB ?? "?"}MB  wasm ${mem.wasmMB ?? "?"}MB`
        : `mem: n/a`,
      `<span style="color:#555">target ≥${target} FPS</span>`,
    ].join("<br>");
  });

  // memory sample every 5s
  setInterval(() => sampleMemory(window._WASM_MEMORY), 5000);
}

// ─────────────────────────────────────────────
// SESSION REPORT (for canon checklist)
// ─────────────────────────────────────────────

/**
 * Call after 30+ min session to generate canon checklist data.
 * Returns structured report object.
 */
export function generateSessionReport(nodeCount) {
  const fps = getFPSSummary();
  const gpu = getGPUTimingSummary();
  const mem = getMemSummary();

  const targetFps = nodeCount >= 1_000_000 ? 25 : nodeCount >= 300_000 ? 40 : 60;
  const fpsPass = fps && fps.min >= targetFps;
  const gpuPass = gpu ? parseFloat(gpu.max_ms) < 40 : null;

  const report = {
    id: `bench.${nodeCount}.${Date.now()}`,
    version: "nkc-web-v1-rc",
    nodeCount,
    targetFps,
    fps,
    gpu,
    mem,
    verdict: {
      fps_pass: fpsPass,
      gpu_pass: gpuPass,
      canon_ready: fpsPass && (gpuPass !== false),
    },
    ts: new Date().toISOString(),
  };

  console.table({
    "Node Count": nodeCount,
    "FPS avg": fps?.avg,
    "FPS min": fps?.min,
    "GPU avg ms": gpu?.avg_ms,
    "GPU max ms": gpu?.max_ms,
    "FPS Pass": fpsPass ? "✅" : "❌",
    "GPU Pass": gpuPass === null ? "N/A" : gpuPass ? "✅" : "❌",
    "Canon Ready": report.verdict.canon_ready ? "✅ YES" : "❌ NO",
  });

  return report;
}
