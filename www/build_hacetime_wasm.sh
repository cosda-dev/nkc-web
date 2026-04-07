#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/t/hace"
HACETIME_CRATE="$ROOT/engine/rr/infra/core/hacetime"
OUT_DIR="$ROOT/engine/hace/kernel/nkc-web/www/pkg"
TARGET_DIR="/tmp/hacetime-wasm"

export PATH="$HOME/.cargo/bin:$PATH"

mkdir -p "$OUT_DIR"

echo "==> Building hacetime (wasm32-unknown-unknown)..."
RUSTFLAGS="-C target-feature=+atomics,+bulk-memory,+mutable-globals" \
CARGO_TARGET_DIR="$TARGET_DIR" \
cargo build \
  --manifest-path "$HACETIME_CRATE/Cargo.toml" \
  --target wasm32-unknown-unknown \
  --features web

WASM_PATH="$TARGET_DIR/wasm32-unknown-unknown/debug/hacetime.wasm"
if [[ ! -f "$WASM_PATH" ]]; then
  echo "ERROR: wasm not found at $WASM_PATH"
  echo "Check that hacetime crate-type includes cdylib."
  exit 1
fi

echo "==> Running wasm-bindgen..."
wasm-bindgen \
  --target web \
  --out-dir "$OUT_DIR" \
  "$WASM_PATH"

echo "✅ Done. Output in: $OUT_DIR"
