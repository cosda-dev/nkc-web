import init, * as hacetime from "./pkg/hacetime.js";

let memory;

self.onmessage = async (e) => {
  if (e.data.type === "INIT") {
    await init();

    const nodeCount = e.data.nodeCount || 10000;
    const sizeBytes = e.data.sizeBytes || 32 * 1024 * 1024;

    hacetime.init_shared_rmb(sizeBytes, nodeCount, 0);
    hacetime.shared_rmb_sync_header();

    memory = hacetime.memory();

    const ptr = hacetime.shared_rmb_ptr();
    const len = hacetime.shared_rmb_len();

    self.postMessage({
      type: "RMB_READY",
      memory,
      ptr,
      len,
      nodeCount,
    });

    runLoop(nodeCount, ptr, len);
  }
};

function runLoop(nodeCount, ptr, len) {
  const headerBytes = 32;
  const dataOffset = ptr + headerBytes;
  const floatLen = (len - headerBytes) / 4;
  const view = new Float32Array(memory.buffer, dataOffset, floatLen);
  const stride = 8; // pos(4) + vel(4)

  for (let i = 0; i < nodeCount; i++) {
    const base = i * stride;
    view[base + 0] = Math.cos(i * 0.01) * 0.5;
    view[base + 1] = Math.sin(i * 0.01) * 0.5;
    view[base + 2] = 0.0;
    view[base + 3] = 1.0;
    view[base + 4] = 0.0;
    view[base + 5] = 0.0;
    view[base + 6] = 0.0;
    view[base + 7] = 0.0;
  }

  function tick() {
    hacetime.shared_rmb_begin_write();

    for (let i = 0; i < nodeCount; i++) {
      const base = i * stride;
      const dx = (Math.random() - 0.5) * 0.01;
      const dy = (Math.random() - 0.5) * 0.01;
      view[base + 0] += dx;
      view[base + 1] += dy;
      view[base + 4] = dx;
      view[base + 5] = dy;
    }

    hacetime.shared_rmb_end_write();

    setTimeout(tick, 16);
  }

  tick();
}
