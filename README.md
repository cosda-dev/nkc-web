# NKC-Web v1 RC

Minimal web runtime shell for the NKC-Web v1 RC demo.

## Purpose
- Run the browser-facing demo
- Validate runtime stability and performance targets
- Provide a clean surface for profile-driven wiring

## Requirements
- COOP/COEP headers (SharedArrayBuffer)
- Modern browser with WebGPU enabled

## Quick Start
1) Build wasm:
```
./www/build_hacetime_wasm.sh
```

2) Serve with COOP/COEP:
```
node ./www/dev_server.js ./www 5173
```

3) Open in browser:
```
http://127.0.0.1:5173/?nodes=100000&mb=128&mode=morton
```

## Notes
This README intentionally omits internal implementation details.
