import { startRenderer } from "./renderer.js";
import { loadProfile } from "./profile_loader.js";
import { mountBenchHUD, benchFrameTick, generateSessionReport } from "./benchmark.js";

const statusEl = document.getElementById("status");
const canvas = document.getElementById("gfx");

function setStatus(msg) {
  if (statusEl) statusEl.textContent = msg;
  console.log(msg);
}

async function start() {
  if (!crossOriginIsolated || typeof SharedArrayBuffer === "undefined") {
    setStatus("COOP/COEP required for SharedArrayBuffer");
    return;
  }

  if (!navigator.gpu) {
    setStatus("WebGPU not available");
    return;
  }

  const params = new URLSearchParams(window.location.search);
  const profileName = params.get("profile");
  let profile = null;
  if (profileName) {
    try {
      profile = await loadProfile(profileName);
      window.AVS_PROFILE = profile;
    } catch (err) {
      console.warn(err);
    }
  }

  const profileLabel = profile
    ? `profile=${profile.name} endpoint=${profile.delta_endpoint || "n/a"}`
    : "profile=none";

  setStatus(`starting worker... (${profileLabel})`);

  const worker = new Worker("./hacetime_worker.js", { type: "module" });
  const renderer = await startRenderer(canvas);

  worker.onmessage = (e) => {
    if (e.data.type === "RMB_READY") {
      const { memory, ptr, len, nodeCount } = e.data;
      window._WASM_MEMORY = memory;
      const rmbView = new Uint8Array(memory.buffer, ptr, len);
      renderer.bindRmb(rmbView, nodeCount, ptr);
      renderer.start();
      mountBenchHUD(nodeCount);
      window._nkcBenchTick = benchFrameTick;
      setStatus("RMB ready, rendering...");

      // expose session report for canon checklist
      window.nkcBenchReport = () => generateSessionReport(nodeCount);
    }
  };

  const nodeCount = Number(params.get("nodes") || "10000");
  const sizeMb = Number(params.get("mb") || "32");
  worker.postMessage({
    type: "INIT",
    nodeCount,
    sizeBytes: sizeMb * 1024 * 1024,
  });
}

start();
