#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEPS_DIR="${BOXON_DEPS_DIR:-$HOME/.cache/boxon-vulkan/deps/dxil-spirv}"
BIN_DIR="${BOXON_BIN_DIR:-$HOME/.cache/boxon-vulkan/bin}"
# shellcheck source=tools/lib/gpu-lock.sh
. "$SCRIPT_DIR/lib/gpu-lock.sh"
DXIL_SPIRV_COMMIT="b540c8a2484eecc7c2155994c806bbd8a8706f41"

mkdir -p "$(dirname "$DEPS_DIR")" "$BIN_DIR"

if [ ! -d "$DEPS_DIR/.git" ]; then
    git clone https://github.com/HansKristian-Work/dxil-spirv.git "$DEPS_DIR"
fi

git -C "$DEPS_DIR" fetch --depth 1 origin "$DXIL_SPIRV_COMMIT" || true
git -C "$DEPS_DIR" checkout "$DXIL_SPIRV_COMMIT"
git -C "$DEPS_DIR" submodule update --init --recursive

cmake -S "$DEPS_DIR" -B "$DEPS_DIR/build" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$DEPS_DIR/build" --parallel

g++ -O2 -std=c++17 \
    "$REPO_ROOT/greenfield/vkback/tools/probe.cpp" \
    -I"$DEPS_DIR" \
    -L"$DEPS_DIR/build" \
    -ldxil-spirv-c-shared \
    -Wl,-rpath,"$DEPS_DIR/build" \
    -o "$DEPS_DIR/build/dxil-probe.new"

# Installed under the GPU run lock (#306), by rename, so a running title keeps the binary it started.
boxon_gpu_lock build-dxil-probe || exit 1
cp "$DEPS_DIR/build/dxil-probe.new" "$BIN_DIR/dxil-probe.tmp"
mv -f "$BIN_DIR/dxil-probe.tmp" "$BIN_DIR/dxil-probe"
boxon_gpu_unlock

echo "Built $BIN_DIR/dxil-probe"
