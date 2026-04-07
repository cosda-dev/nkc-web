const computeWGSL = `
struct Node { pos: vec4<f32>; vel: vec4<f32>; };
struct Cell { mass: f32; com: vec3<f32>; };
struct Params { dt: f32; theta: f32; gridSize: u32; nodeCount: u32; };

@group(0) @binding(0) var<storage, read> nodesIn: array<Node>;
@group(0) @binding(1) var<storage, read_write> nodesOut: array<Node>;
@group(0) @binding(2) var<storage, read_write> grid: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(4) var<uniform> params: Params;

fn hash(p: vec3<f32>) -> u32 {
  let px = clamp(p.x, -0.999, 0.999);
  let py = clamp(p.y, -0.999, 0.999);
  let gx = u32(clamp((px + 1.0) * 0.5 * f32(params.gridSize), 0.0, f32(params.gridSize - 1u)));
  let gy = u32(clamp((py + 1.0) * 0.5 * f32(params.gridSize), 0.0, f32(params.gridSize - 1u)));
  return gy * params.gridSize + gx;
}

@compute @workgroup_size(128)
fn clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let cellCount = params.gridSize * params.gridSize;
  if (i >= cellCount) { return; }
  atomicStore(&grid[i], 0u);
  cells[i].mass = 0.0;
  cells[i].com = vec3<f32>(0.0);
}

@compute @workgroup_size(128)
fn build_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.nodeCount) { return; }
  let p = nodesIn[i].pos.xyz;
  let h = hash(p);
  atomicAdd(&grid[h], 1u);
}

@compute @workgroup_size(128)
fn reduce_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cid = gid.x;
  let cellCount = params.gridSize * params.gridSize;
  if (cid >= cellCount) { return; }
  var mass = f32(atomicLoad(&grid[cid]));
  var com = vec3<f32>(0.0);
  if (mass > 0.0) {
    for (var i: u32 = 0u; i < params.nodeCount; i = i + 1u) {
      let p = nodesIn[i].pos.xyz;
      if (hash(p) == cid) {
        com += p;
      }
    }
    com = com / mass;
  }
  cells[cid].mass = mass;
  cells[cid].com = com;
}

fn compute_force(p: vec3<f32>, cell: Cell) -> vec3<f32> {
  let d = cell.com - p;
  let dist = max(length(d), 0.01);
  if (1.0 / dist < params.theta) {
    return normalize(d) * (cell.mass / (dist * dist));
  }
  return vec3<f32>(0.0);
}

@compute @workgroup_size(128)
fn force_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.nodeCount) { return; }
  var p = nodesIn[i].pos.xyz;
  var v = nodesIn[i].vel.xyz;
  var f = vec3<f32>(0.0);
  let cellCount = params.gridSize * params.gridSize;
  for (var c: u32 = 0u; c < cellCount; c = c + 1u) {
    f += compute_force(p, cells[c]);
  }
  v = (v + f * params.dt);
  v = clamp(v, vec3<f32>(-1.0), vec3<f32>(1.0));
  p = p + v * params.dt;
  p = clamp(p, vec3<f32>(-1.0), vec3<f32>(1.0));
  nodesOut[i].pos = vec4<f32>(p, 1.0);
  nodesOut[i].vel = vec4<f32>(v, 0.0);
}
`;

const mortonWGSL = `
struct Node { pos: vec4<f32>; vel: vec4<f32>; };
struct MortonParams { nodeCount: u32; passShift: u32; gridScale: f32; _pad: f32; };

@group(0) @binding(0) var<storage, read> nodesIn: array<Node>;
@group(0) @binding(1) var<storage, read_write> nodesOut: array<Node>;
@group(0) @binding(2) var<storage, read_write> mortonKeys: array<u32>;
@group(0) @binding(3) var<storage, read_write> indicesIn: array<u32>;
@group(0) @binding(4) var<storage, read_write> indicesOut: array<u32>;
@group(0) @binding(5) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> offsets: array<u32>;
@group(0) @binding(7) var<storage, read_write> cursor: array<atomic<u32>>;
@group(0) @binding(8) var<uniform> params: MortonParams;

fn expand_bits(v: u32) -> u32 {
  var x = v & 0x000003ffu;
  x = (x | (x << 16u)) & 0x030000FFu;
  x = (x | (x << 8u)) & 0x0300F00Fu;
  x = (x | (x << 4u)) & 0x030C30C3u;
  x = (x | (x << 2u)) & 0x09249249u;
  return x;
}

fn morton3D(p: vec3<f32>) -> u32 {
  let q = clamp(p * params.gridScale + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(0.999));
  let xi = u32(q.x * 1024.0);
  let yi = u32(q.y * 1024.0);
  let zi = u32(q.z * 1024.0);
  return (expand_bits(xi) << 2u) | (expand_bits(yi) << 1u) | expand_bits(zi);
}

@compute @workgroup_size(128)
fn encode(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.nodeCount) { return; }
  let p = nodesIn[i].pos.xyz;
  mortonKeys[i] = morton3D(p);
  indicesIn[i] = i;
}

@compute @workgroup_size(128)
fn clear_bins(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < 16u) {
    atomicStore(&hist[i], 0u);
    offsets[i] = 0u;
    atomicStore(&cursor[i], 0u);
  }
}

@compute @workgroup_size(128)
fn histogram(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.nodeCount) { return; }
  let idx = indicesIn[i];
  let key = mortonKeys[idx];
  let bin = (key >> params.passShift) & 0xFu;
  atomicAdd(&hist[bin], 1u);
}

var<workgroup> scanTemp: array<u32, 16>;

@compute @workgroup_size(16)
fn scan_bins(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  scanTemp[i] = atomicLoad(&hist[i]);
  workgroupBarrier();

  var offset = 1u;
  for (var d = 8u; d > 0u; d >>= 1u) {
    if (i < d) {
      let ai = offset * (2u * i + 1u) - 1u;
      let bi = offset * (2u * i + 2u) - 1u;
      scanTemp[bi] += scanTemp[ai];
    }
    offset <<= 1u;
    workgroupBarrier();
  }

  if (i == 0u) { scanTemp[15u] = 0u; }
  workgroupBarrier();

  offset = 8u;
  for (var d = 1u; d < 16u; d <<= 1u) {
    offset >>= 1u;
    if (i < d) {
      let ai = offset * (2u * i + 1u) - 1u;
      let bi = offset * (2u * i + 2u) - 1u;
      let t = scanTemp[ai];
      scanTemp[ai] = scanTemp[bi];
      scanTemp[bi] += t;
    }
    workgroupBarrier();
  }

  offsets[i] = scanTemp[i];
}

@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.nodeCount) { return; }
  let idx = indicesIn[i];
  let key = mortonKeys[idx];
  let bin = (key >> params.passShift) & 0xFu;
  let base = offsets[bin];
  let slot = atomicAdd(&cursor[bin], 1u);
  indicesOut[base + slot] = idx;
}

@compute @workgroup_size(128)
fn reorder(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.nodeCount) { return; }
  let src = indicesIn[i];
  nodesOut[i] = nodesIn[src];
}
`;

const lbvhWGSL = `
struct Node { pos: vec4<f32>; vel: vec4<f32>; };

struct BVHNode {
  aabbMin: vec4<f32>;
  aabbMax: vec4<f32>;
  com: vec4<f32>;     // xyz center, w = mass
  info0: vec4<u32>;   // left, right, rope, start
  info1: vec4<u32>;   // count, level, _, _
};

struct BVHParams {
  nodeCount: u32;
  leafCount: u32;
  totalNodes: u32;
  levelStart: u32;
  levelCount: u32;
  steps: u32;
  theta: f32;
  dt: f32;
};

const INVALID: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read> nodesSorted: array<Node>;
@group(0) @binding(1) var<storage, read_write> nodesOut: array<Node>;
@group(0) @binding(2) var<storage, read_write> bvh: array<BVHNode>;
@group(0) @binding(3) var<uniform> params: BVHParams;

@compute @workgroup_size(128)
fn build_leaves(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.leafCount) { return; }
  let leafBase = params.leafCount - 1u;
  let nodeIdx = leafBase + i;

  var out = BVHNode(
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<u32>(INVALID, INVALID, INVALID, 0u),
    vec4<u32>(0u, 0u, 0u, 0u)
  );

  if (i < params.nodeCount) {
    let p = nodesSorted[i].pos.xyz;
    out.aabbMin = vec4<f32>(p, 0.0);
    out.aabbMax = vec4<f32>(p, 0.0);
    out.com = vec4<f32>(p, 1.0);
    out.info0 = vec4<u32>(INVALID, INVALID, INVALID, i);
    out.info1 = vec4<u32>(1u, 0u, 0u, 0u);
  }

  bvh[nodeIdx] = out;
}

@compute @workgroup_size(128)
fn build_level(@builtin(global_invocation_id) gid: vec3<u32>) {
  let local = gid.x;
  if (local >= params.levelCount) { return; }
  let i = params.levelStart + local;

  let left = 2u * i + 1u;
  let right = 2u * i + 2u;

  var out = BVHNode(
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<u32>(left, right, INVALID, 0u),
    vec4<u32>(0u, 0u, 0u, 0u)
  );

  var mass = 0.0;
  var com = vec3<f32>(0.0);
  var minv = vec3<f32>(1e9);
  var maxv = vec3<f32>(-1e9);

  if (left < params.totalNodes) {
    let ln = bvh[left];
    let lm = ln.com.w;
    if (lm > 0.0) {
      mass += lm;
      com += ln.com.xyz * lm;
      minv = min(minv, ln.aabbMin.xyz);
      maxv = max(maxv, ln.aabbMax.xyz);
    }
  }
  if (right < params.totalNodes) {
    let rn = bvh[right];
    let rm = rn.com.w;
    if (rm > 0.0) {
      mass += rm;
      com += rn.com.xyz * rm;
      minv = min(minv, rn.aabbMin.xyz);
      maxv = max(maxv, rn.aabbMax.xyz);
    }
  }

  if (mass > 0.0) {
    com = com / mass;
    out.aabbMin = vec4<f32>(minv, 0.0);
    out.aabbMax = vec4<f32>(maxv, 0.0);
    out.com = vec4<f32>(com, mass);
  }

  out.info1 = vec4<u32>(0u, 0u, 0u, 0u);
  bvh[i] = out;
}

@compute @workgroup_size(128)
fn build_rope(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.totalNodes) { return; }

  var rope = INVALID;
  var cur = i;

  loop {
    if (cur == 0u) { break; }
    let parent = (cur - 1u) / 2u;
    let isLeft = cur == (2u * parent + 1u);
    if (isLeft) {
      let rs = 2u * parent + 2u;
      if (rs < params.totalNodes) {
        rope = rs;
        break;
      }
    }
    cur = parent;
  }

  var node = bvh[i];
  node.info0.z = rope;
  bvh[i] = node;
}

fn aabb_distance(p: vec3<f32>, minv: vec3<f32>, maxv: vec3<f32>) -> f32 {
  let c = clamp(p, minv, maxv);
  return length(p - c);
}

fn accept(node: BVHNode, p: vec3<f32>) -> bool {
  let size = length(node.aabbMax.xyz - node.aabbMin.xyz);
  let dist = aabb_distance(p, node.aabbMin.xyz, node.aabbMax.xyz) + 0.001;
  return (size / dist) < params.theta;
}

fn pair_force(p: vec3<f32>, q: vec3<f32>) -> vec3<f32> {
  let d = q - p;
  let dist = max(length(d), 0.01);
  return normalize(d) * (1.0 / (dist * dist));
}

fn cell_force(p: vec3<f32>, node: BVHNode) -> vec3<f32> {
  let d = node.com.xyz - p;
  let dist = max(length(d), 0.01);
  return normalize(d) * (node.com.w / (dist * dist));
}

fn compute_force_stackless(i: u32) -> vec3<f32> {
  var f = vec3<f32>(0.0);
  var nodeIdx = 0u;
  let p = nodesSorted[i].pos.xyz;

  loop {
    if (nodeIdx == INVALID) { break; }
    let n = bvh[nodeIdx];
    if (n.info1.x > 0u) {
      let start = n.info0.w;
      if (start < params.nodeCount && start != i) {
        let q = nodesSorted[start].pos.xyz;
        f += pair_force(p, q);
      }
      nodeIdx = n.info0.z;
      continue;
    }

    if (n.com.w == 0.0) {
      nodeIdx = n.info0.z;
      continue;
    }

    if (accept(n, p)) {
      f += cell_force(p, n);
      nodeIdx = n.info0.z;
    } else {
      nodeIdx = n.info0.x;
    }
  }

  return f;
}

@compute @workgroup_size(128)
fn force_lbvh(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.nodeCount) { return; }

  var p = nodesSorted[i].pos.xyz;
  var v = nodesSorted[i].vel.xyz;
  let f = compute_force_stackless(i);

  for (var s: u32 = 0u; s < params.steps; s = s + 1u) {
    v = (v + f * params.dt) * 0.999;
    p = p + v * params.dt;
  }

  v = clamp(v, vec3<f32>(-2.0), vec3<f32>(2.0));
  p = clamp(p, vec3<f32>(-1.0), vec3<f32>(1.0));

  nodesOut[i].pos = vec4<f32>(p, 1.0);
  nodesOut[i].vel = vec4<f32>(v, 0.0);
}
`;

const renderWGSL = `
struct Node { pos: vec4<f32>; vel: vec4<f32>; };
@group(0) @binding(0) var<storage, read> nodes: array<Node>;

struct VSOut { @builtin(position) pos: vec4<f32>; };

@vertex
fn vs_main(@builtin(instance_index) iid: u32, @builtin(vertex_index) vid: u32) -> VSOut {
  var out: VSOut;
  let p = nodes[iid].pos.xy;
  // draw 2-point primitive as tiny point quad
  let offsets = array<vec2<f32>, 6>(
    vec2<f32>(-0.002, -0.002),
    vec2<f32>( 0.002, -0.002),
    vec2<f32>( 0.002,  0.002),
    vec2<f32>(-0.002, -0.002),
    vec2<f32>( 0.002,  0.002),
    vec2<f32>(-0.002,  0.002),
  );
  let o = offsets[vid];
  out.pos = vec4<f32>(p + o, 0.0, 1.0);
  return out;
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
  return vec4<f32>(0.0, 0.8, 1.0, 1.0);
}
`;

export async function startRenderer(canvas) {
  const params = new URLSearchParams(window.location.search);
  const mode = params.get("mode") || "grid";
  const rebuildEvery = Number(params.get("rebuild") || "1");
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const context = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  const statusEl = document.getElementById("status");

  function resizeCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      context.configure({ device, format, alphaMode: "opaque" });
    }
  }

  resizeCanvas();
  context.configure({ device, format, alphaMode: "opaque" });

  const computeModule = device.createShaderModule({ code: computeWGSL });
  const clearPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: computeModule, entryPoint: "clear_grid" },
  });
  const gridPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: computeModule, entryPoint: "build_grid" },
  });
  const reducePipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: computeModule, entryPoint: "reduce_cells" },
  });
  const forcePipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: computeModule, entryPoint: "force_pass" },
  });

  const mortonModule = device.createShaderModule({ code: mortonWGSL });
  const encodePipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: mortonModule, entryPoint: "encode" },
  });
  const clearBinsPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: mortonModule, entryPoint: "clear_bins" },
  });
  const histogramPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: mortonModule, entryPoint: "histogram" },
  });
  const scanPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: mortonModule, entryPoint: "scan_bins" },
  });
  const scatterPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: mortonModule, entryPoint: "scatter" },
  });
  const reorderPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: mortonModule, entryPoint: "reorder" },
  });

  const lbvhModule = device.createShaderModule({ code: lbvhWGSL });
  const leafPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: lbvhModule, entryPoint: "build_leaves" },
  });
  const levelPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: lbvhModule, entryPoint: "build_level" },
  });
  const ropePipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: lbvhModule, entryPoint: "build_rope" },
  });
  const lbvhForcePipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: lbvhModule, entryPoint: "force_lbvh" },
  });

  const renderPipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: {
      module: device.createShaderModule({ code: renderWGSL }),
      entryPoint: "vs_main",
    },
    fragment: {
      module: device.createShaderModule({ code: renderWGSL }),
      entryPoint: "fs_main",
      targets: [{ format }],
    },
    primitive: { topology: "triangle-list" },
  });

  let rmbView = null;
  let nodeCount = 0;
  let nodesA = null;
  let nodesB = null;
  let gridBuffer = null;
  let cellBuffer = null;
  let paramsBuffer = null;
  let mortonParamsBuffer = null;
  const mortonParamsBytes = new ArrayBuffer(16);
  const mortonParamsView = new DataView(mortonParamsBytes);
  let mortonKeys = null;
  let indicesA = null;
  let indicesB = null;
  let histBuffer = null;
  let offsetsBuffer = null;
  let cursorBuffer = null;
  let mortonBindGroupA = null;
  let mortonBindGroupB = null;
  let mortonBindGroupEncode = null;
  let mortonBindGroupReorderA = null;
  let mortonBindGroupReorderB = null;
  let bvhBuffer = null;
  let bvhParamsBuffer = null;
  const bvhParamsBytes = new ArrayBuffer(32);
  const bvhParamsView = new DataView(bvhParamsBytes);
  let leafCount = 0;
  let totalNodes = 0;
  let depth = 0;
  let lbvhBindGroup = null;
  let computeBindGroupA = null;
  let computeBindGroupB = null;
  let renderBindGroupA = null;
  let renderBindGroupB = null;
  let lastEpoch = 0n;
  let gridSize = 128;
  let cellCount = gridSize * gridSize;
  const paramsBytes = new ArrayBuffer(16);
  const paramsView = new DataView(paramsBytes);
  let fpsFrames = 0;
  let fpsLast = performance.now();
  let useA = true;

  function bindRmb(view, count) {
    rmbView = view;
    nodeCount = count;
    const nodeStride = 32;
    const byteSize = nodeCount * nodeStride;

    nodesA = device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    nodesB = device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE,
    });

    gridBuffer = device.createBuffer({
      size: cellCount * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    cellBuffer = device.createBuffer({
      size: cellCount * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    paramsBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    computeBindGroupA = device.createBindGroup({
      layout: clearPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: nodesA } },
        { binding: 1, resource: { buffer: nodesB } },
        { binding: 2, resource: { buffer: gridBuffer } },
        { binding: 3, resource: { buffer: cellBuffer } },
        { binding: 4, resource: { buffer: paramsBuffer } },
      ],
    });
    computeBindGroupB = device.createBindGroup({
      layout: clearPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: nodesB } },
        { binding: 1, resource: { buffer: nodesA } },
        { binding: 2, resource: { buffer: gridBuffer } },
        { binding: 3, resource: { buffer: cellBuffer } },
        { binding: 4, resource: { buffer: paramsBuffer } },
      ],
    });

    renderBindGroupA = device.createBindGroup({
      layout: renderPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: nodesB } }],
    });
    renderBindGroupB = device.createBindGroup({
      layout: renderPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: nodesA } }],
    });

    if (mode === "morton") {
      leafCount = nextPow2(nodeCount);
      totalNodes = leafCount * 2 - 1;
      depth = Math.log2(leafCount) | 0;

      mortonParamsBuffer = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      mortonKeys = device.createBuffer({
        size: nodeCount * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      indicesA = device.createBuffer({
        size: nodeCount * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      indicesB = device.createBuffer({
        size: nodeCount * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      histBuffer = device.createBuffer({
        size: 16 * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      offsetsBuffer = device.createBuffer({
        size: 16 * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      cursorBuffer = device.createBuffer({
        size: 16 * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });

      const bvhNodeStride = 80;
      bvhBuffer = device.createBuffer({
        size: totalNodes * bvhNodeStride,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      bvhParamsBuffer = device.createBuffer({
        size: 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      mortonBindGroupEncode = device.createBindGroup({
        layout: encodePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: nodesA } },
          { binding: 1, resource: { buffer: nodesB } },
          { binding: 2, resource: { buffer: mortonKeys } },
          { binding: 3, resource: { buffer: indicesA } },
          { binding: 4, resource: { buffer: indicesB } },
          { binding: 5, resource: { buffer: histBuffer } },
          { binding: 6, resource: { buffer: offsetsBuffer } },
          { binding: 7, resource: { buffer: cursorBuffer } },
          { binding: 8, resource: { buffer: mortonParamsBuffer } },
        ],
      });

      mortonBindGroupA = device.createBindGroup({
        layout: histogramPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: nodesA } },
          { binding: 1, resource: { buffer: nodesB } },
          { binding: 2, resource: { buffer: mortonKeys } },
          { binding: 3, resource: { buffer: indicesA } },
          { binding: 4, resource: { buffer: indicesB } },
          { binding: 5, resource: { buffer: histBuffer } },
          { binding: 6, resource: { buffer: offsetsBuffer } },
          { binding: 7, resource: { buffer: cursorBuffer } },
          { binding: 8, resource: { buffer: mortonParamsBuffer } },
        ],
      });

      mortonBindGroupB = device.createBindGroup({
        layout: histogramPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: nodesA } },
          { binding: 1, resource: { buffer: nodesB } },
          { binding: 2, resource: { buffer: mortonKeys } },
          { binding: 3, resource: { buffer: indicesB } },
          { binding: 4, resource: { buffer: indicesA } },
          { binding: 5, resource: { buffer: histBuffer } },
          { binding: 6, resource: { buffer: offsetsBuffer } },
          { binding: 7, resource: { buffer: cursorBuffer } },
          { binding: 8, resource: { buffer: mortonParamsBuffer } },
        ],
      });

      mortonBindGroupReorderA = device.createBindGroup({
        layout: reorderPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: nodesA } },
          { binding: 1, resource: { buffer: nodesB } },
          { binding: 2, resource: { buffer: mortonKeys } },
          { binding: 3, resource: { buffer: indicesA } },
          { binding: 4, resource: { buffer: indicesB } },
          { binding: 5, resource: { buffer: histBuffer } },
          { binding: 6, resource: { buffer: offsetsBuffer } },
          { binding: 7, resource: { buffer: cursorBuffer } },
          { binding: 8, resource: { buffer: mortonParamsBuffer } },
        ],
      });

      mortonBindGroupReorderB = device.createBindGroup({
        layout: reorderPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: nodesA } },
          { binding: 1, resource: { buffer: nodesB } },
          { binding: 2, resource: { buffer: mortonKeys } },
          { binding: 3, resource: { buffer: indicesB } },
          { binding: 4, resource: { buffer: indicesA } },
          { binding: 5, resource: { buffer: histBuffer } },
          { binding: 6, resource: { buffer: offsetsBuffer } },
          { binding: 7, resource: { buffer: cursorBuffer } },
          { binding: 8, resource: { buffer: mortonParamsBuffer } },
        ],
      });

      lbvhBindGroup = device.createBindGroup({
        layout: leafPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: nodesB } },
          { binding: 1, resource: { buffer: nodesA } },
          { binding: 2, resource: { buffer: bvhBuffer } },
          { binding: 3, resource: { buffer: bvhParamsBuffer } },
        ],
      });
    }
  }

  function readEpoch(view) {
    const dv = new DataView(view.buffer, view.byteOffset, view.byteLength);
    return dv.getBigUint64(8, true);
  }

  function nextPow2(n) {
    let p = 1;
    while (p < n) p <<= 1;
    return p;
  }

  function start() {
    function frame() {
      resizeCanvas();
      if (!rmbView) {
        requestAnimationFrame(frame);
        return;
      }

      const epoch = readEpoch(rmbView);
      if (epoch !== lastEpoch) {
        const nodeStride = 32;
        device.queue.writeBuffer(nodesA, 0, rmbView, 32, nodeCount * nodeStride);
        device.queue.writeBuffer(nodesB, 0, rmbView, 32, nodeCount * nodeStride);
        lastEpoch = epoch;
      }

      paramsView.setFloat32(0, 0.016, true);
      paramsView.setFloat32(4, 0.7, true);
      paramsView.setUint32(8, gridSize, true);
      paramsView.setUint32(12, nodeCount, true);
      device.queue.writeBuffer(paramsBuffer, 0, paramsBytes);

      const encoder = device.createCommandEncoder();
      let renderBindGroup = renderBindGroupA;

      if (mode === "morton") {
        const frameId = Math.floor(performance.now() / 16);
        const rebuild = rebuildEvery <= 1 || (frameId % rebuildEvery === 0);

        if (rebuild) {
          const encodePass = encoder.beginComputePass();
          encodePass.setPipeline(encodePipeline);
          encodePass.setBindGroup(0, mortonBindGroupEncode);
          encodePass.dispatchWorkgroups(Math.ceil(nodeCount / 128));
          encodePass.end();

          let indicesFlip = false;
          const passes = 8;
          for (let p = 0; p < passes; p++) {
            mortonParamsView.setUint32(0, nodeCount, true);
            mortonParamsView.setUint32(4, p * 4, true);
            mortonParamsView.setFloat32(8, 0.5, true);
            mortonParamsView.setFloat32(12, 0.0, true);
            device.queue.writeBuffer(mortonParamsBuffer, 0, mortonParamsBytes);

            const bindGroup = indicesFlip ? mortonBindGroupB : mortonBindGroupA;

            const clearBins = encoder.beginComputePass();
            clearBins.setPipeline(clearBinsPipeline);
            clearBins.setBindGroup(0, bindGroup);
            clearBins.dispatchWorkgroups(1);
            clearBins.end();

            const histPass = encoder.beginComputePass();
            histPass.setPipeline(histogramPipeline);
            histPass.setBindGroup(0, bindGroup);
            histPass.dispatchWorkgroups(Math.ceil(nodeCount / 128));
            histPass.end();

            const scanPass = encoder.beginComputePass();
            scanPass.setPipeline(scanPipeline);
            scanPass.setBindGroup(0, bindGroup);
            scanPass.dispatchWorkgroups(1);
            scanPass.end();

            const scatterPass = encoder.beginComputePass();
            scatterPass.setPipeline(scatterPipeline);
            scatterPass.setBindGroup(0, bindGroup);
            scatterPass.dispatchWorkgroups(Math.ceil(nodeCount / 128));
            scatterPass.end();

            indicesFlip = !indicesFlip;
          }

          const reorderBindGroup = indicesFlip ? mortonBindGroupReorderB : mortonBindGroupReorderA;
          const reorderPass = encoder.beginComputePass();
          reorderPass.setPipeline(reorderPipeline);
          reorderPass.setBindGroup(0, reorderBindGroup);
          reorderPass.dispatchWorkgroups(Math.ceil(nodeCount / 128));
          reorderPass.end();

          // Build leaves
          bvhParamsView.setUint32(0, nodeCount, true);
          bvhParamsView.setUint32(4, leafCount, true);
          bvhParamsView.setUint32(8, totalNodes, true);
          bvhParamsView.setUint32(12, 0, true);
          bvhParamsView.setUint32(16, leafCount, true);
          bvhParamsView.setUint32(20, 1, true);
          bvhParamsView.setFloat32(24, 0.7, true);
          bvhParamsView.setFloat32(28, 0.016, true);
          device.queue.writeBuffer(bvhParamsBuffer, 0, bvhParamsBytes);

          const leafPass = encoder.beginComputePass();
          leafPass.setPipeline(leafPipeline);
          leafPass.setBindGroup(0, lbvhBindGroup);
          leafPass.dispatchWorkgroups(Math.ceil(leafCount / 128));
          leafPass.end();

          // Build internal levels (bottom-up)
          for (let l = depth - 1; l >= 0; l--) {
            const levelStart = (1 << l) - 1;
            const levelCount = 1 << l;
            bvhParamsView.setUint32(12, levelStart, true);
            bvhParamsView.setUint32(16, levelCount, true);
            device.queue.writeBuffer(bvhParamsBuffer, 0, bvhParamsBytes);

            const levelPass = encoder.beginComputePass();
            levelPass.setPipeline(levelPipeline);
            levelPass.setBindGroup(0, lbvhBindGroup);
            levelPass.dispatchWorkgroups(Math.ceil(levelCount / 128));
            levelPass.end();
          }

          // Build rope
          const ropePass = encoder.beginComputePass();
          ropePass.setPipeline(ropePipeline);
          ropePass.setBindGroup(0, lbvhBindGroup);
          ropePass.dispatchWorkgroups(Math.ceil(totalNodes / 128));
          ropePass.end();
        }

        // Force integration using LBVH
        bvhParamsView.setUint32(0, nodeCount, true);
        bvhParamsView.setUint32(4, leafCount, true);
        bvhParamsView.setUint32(8, totalNodes, true);
        bvhParamsView.setUint32(12, 0, true);
        bvhParamsView.setUint32(16, 0, true);
        bvhParamsView.setUint32(20, 2, true);
        bvhParamsView.setFloat32(24, 0.7, true);
        bvhParamsView.setFloat32(28, 0.016, true);
        device.queue.writeBuffer(bvhParamsBuffer, 0, bvhParamsBytes);

        const lbvhForcePass = encoder.beginComputePass();
        lbvhForcePass.setPipeline(lbvhForcePipeline);
        lbvhForcePass.setBindGroup(0, lbvhBindGroup);
        lbvhForcePass.dispatchWorkgroups(Math.ceil(nodeCount / 128));
        lbvhForcePass.end();

        renderBindGroup = renderBindGroupB;
      } else {
        const computeBindGroup = useA ? computeBindGroupA : computeBindGroupB;
        renderBindGroup = useA ? renderBindGroupB : renderBindGroupA;

        const clearPass = encoder.beginComputePass();
        clearPass.setPipeline(clearPipeline);
        clearPass.setBindGroup(0, computeBindGroup);
        clearPass.dispatchWorkgroups(Math.ceil(cellCount / 128));
        clearPass.end();

        const gridPass = encoder.beginComputePass();
        gridPass.setPipeline(gridPipeline);
        gridPass.setBindGroup(0, computeBindGroup);
        gridPass.dispatchWorkgroups(Math.ceil(nodeCount / 128));
        gridPass.end();

        const reducePass = encoder.beginComputePass();
        reducePass.setPipeline(reducePipeline);
        reducePass.setBindGroup(0, computeBindGroup);
        reducePass.dispatchWorkgroups(Math.ceil(cellCount / 128));
        reducePass.end();

        const forcePass = encoder.beginComputePass();
        forcePass.setPipeline(forcePipeline);
        forcePass.setBindGroup(0, computeBindGroup);
        forcePass.dispatchWorkgroups(Math.ceil(nodeCount / 128));
        forcePass.end();
      }

      const rpass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: context.getCurrentTexture().createView(),
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      rpass.setPipeline(renderPipeline);
      rpass.setBindGroup(0, renderBindGroup);
      rpass.draw(6, nodeCount);
      rpass.end();

      device.queue.submit([encoder.finish()]);
      if (mode !== "morton") {
        useA = !useA;
      }

      // benchmark harness tick (if loaded)
      if (typeof window !== "undefined" && window._nkcBenchTick) window._nkcBenchTick();

      fpsFrames += 1;
      const now = performance.now();
      if (now - fpsLast >= 1000) {
        const fps = Math.round((fpsFrames * 1000) / (now - fpsLast));
        fpsFrames = 0;
        fpsLast = now;
        if (statusEl) {
          const modeLabel = mode === "morton" ? "morton" : "grid";
          statusEl.textContent = `running | mode=${modeLabel} | nodes=${nodeCount} | grid=${gridSize} | fps=${fps}`;
        }
      }

      requestAnimationFrame(frame);
    }

    requestAnimationFrame(frame);
  }

  return { bindRmb, start };
}
