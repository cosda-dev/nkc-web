# RC://nkc.web.v1.0.0-rc

## Release Summary
NKC-Web v1 RC establishes a Sovereign GPU Compute Surface (Browser Tier) using WebGPU + Wasm + SAB.

## Core Systems
- Continuous GPU runtime (multi-step compute + overlap)
- Morton encoding and radix sort (LSD, 4-bit pass)
- LBVH build with rope-based stackless traversal
- LOD-aware traversal and stability clamps

## Memory Model
- SharedArrayBuffer RMB bridge
- Zero-copy GPU buffers
- GPU-owned hot state

## Web Integration
- wasm-bindgen bridge
- Worker orchestration
- Cross-Origin Isolation (COOP/COEP)

## Benchmark Harness (2026-04-07)
- www/benchmark.js: FPS counter + GPU timestamp query + memory monitor
- HUD overlay (realtime FPS/GPU/mem display)
- Session report: window.nkcBenchReport()
- Canon checklist verdict output

## ARE Target Specs (2026-04-07)
- target-specs/wasm32-are-web.json
- target-specs/wasm32-are-hace.json

## CI/CD (2026-04-07)
- .github/workflows/build.yml
- Job 1: Build hacetime.wasm (wasm32-are-web)
- Job 2: Build nkc-web crate + clippy
- Job 3: Deploy to GitHub Pages
- Job 4: GitHub Release on version tag

## Manifest (2026-04-07)
- manifest.ail: full CEP/CAP artifact list (13 artifacts)

## Performance Targets
- 100k nodes: 60 FPS (hours)
- 300k nodes: 40-60 FPS (hours)
- 1M nodes: 25-45 FPS (hours, rebuild + LOD)

## Stability Guarantees
- No per-frame buffer reallocation
- No CPU bottleneck in compute loop
- Deterministic frame execution
- Numerical stability (clamp + epsilon)

## Compatibility
- Chrome / Edge: full support
- Firefox: flags required (dom.webgpu.enabled)
- Safari: experimental

## Canon Conditions (pending wasm build + benchmark run)
- [ ] GitHub Actions CI passing
- [ ] www/pkg/ populated (wasm build verified)
- [ ] benchmark 100k >= 60 FPS stable
- [ ] benchmark 300k >= 40 FPS stable
- [ ] no memory leak 30min session
- [ ] GPU frame time < 40ms

## Canon Seal (target)
RC://nkc.web.v1.0.0.canon
