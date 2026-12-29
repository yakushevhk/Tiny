#!/usr/bin/env bash
# Apply diagnostic examples/patches to a clean tinyasr source checkout.
# usage: apply_rust_patches.sh /path/to/tinyasr [--eou-fix]
set -euo pipefail
repo="$1"
mode="${2:-}"
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
git apply "$root/reference/tinyasr-debug-api.patch"
mkdir -p examples
cp "$root"/rust-examples/*.rs examples/
if [ "$mode" = "--eou-fix" ]; then
  git apply "$root/reference/file-eou-pause-start.patch"
fi
echo "applied; build with: cargo build --release --examples"
