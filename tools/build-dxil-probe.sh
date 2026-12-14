#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEPS_DIR="${BOXON_DEPS_DIR:-$HOME/.cache/boxon-vulkan/deps/dxil-spirv}"
BIN_DIR="${BOXON_BIN_DIR:-$HOME/.cache/boxon-vulkan/bin}"
TARGET_OS="linux"
if [ "${1:-}" = "--windows" ]; then
    TARGET_OS="windows"
    shift
fi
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

if [ "$TARGET_OS" = "windows" ]; then
    # Cross-compile dxil-spirv-c-shared.dll + dxil-probe.exe for x86_64-pc-windows-msvc using
    # clang-cl + lld-link and the cargo-xwin SDK cache (#370).
    XWIN_DIR="${XWIN_CACHE_DIR:-$HOME/.cache/cargo-xwin}"
    TOOLCHAIN_FILE="$XWIN_DIR/cmake/clang-cl/x86_64-pc-windows-msvc-toolchain.cmake"
    if [ ! -f "$TOOLCHAIN_FILE" ]; then
        echo "missing cargo-xwin clang-cl toolchain at $TOOLCHAIN_FILE (run a cargo xwin build first)" >&2
        exit 1
    fi
    WIN_BUILD="$DEPS_DIR/build-windows"
    cmake -S "$DEPS_DIR" -B "$WIN_BUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN_FILE" \
        -DCMAKE_POLICY_DEFAULT_CMP0091=NEW \
        -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded \
        -DCMAKE_CXX_FLAGS="/DNOMINMAX -w" \
        -DDXIL_SPIRV_CLI=OFF \
        -DDXIL_SPIRV_MISC_CLI=OFF
    cmake --build "$WIN_BUILD" --target dxil-spirv-c-shared --parallel "${CARGO_BUILD_JOBS:-4}"

    if [ ! -f "$WIN_BUILD/dxil-spirv-c-shared.dll" ] || [ ! -f "$WIN_BUILD/dxil-spirv-c-shared.lib" ]; then
        echo "missing Windows dxil-spirv-c-shared.{dll,lib} in $WIN_BUILD" >&2
        exit 1
    fi

    clang-cl --target=x86_64-pc-windows-msvc -fuse-ld=lld-link \
        /O2 /MT /EHsc /std:c++17 /DNOMINMAX \
        /imsvc "$XWIN_DIR/xwin/crt/include" \
        /imsvc "$XWIN_DIR/xwin/sdk/include/ucrt" \
        /imsvc "$XWIN_DIR/xwin/sdk/include/um" \
        /imsvc "$XWIN_DIR/xwin/sdk/include/shared" \
        -I"$DEPS_DIR" \
        "$REPO_ROOT/greenfield/vkback/tools/probe.cpp" \
        "$WIN_BUILD/dxil-spirv-c-shared.lib" \
        /Fe:"$WIN_BUILD/dxil-probe.exe" \
        /link /manifest:no \
        /libpath:"$XWIN_DIR/xwin/crt/lib/x86_64" \
        /libpath:"$XWIN_DIR/xwin/sdk/lib/um/x86_64" \
        /libpath:"$XWIN_DIR/xwin/sdk/lib/ucrt/x86_64"

    install -m755 "$WIN_BUILD/dxil-spirv-c-shared.dll" "$BIN_DIR/dxil-spirv-c-shared.dll"
    install -m755 "$WIN_BUILD/dxil-probe.exe" "$BIN_DIR/dxil-probe.exe"
    echo "Built $BIN_DIR/dxil-probe.exe (+ dxil-spirv-c-shared.dll)"
    exit 0
fi

cmake -S "$DEPS_DIR" -B "$DEPS_DIR/build" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$DEPS_DIR/build" --parallel

# dxil-probe is relocatable: it finds libdxil-spirv-c-shared.so.2 next to itself ($ORIGIN), never
# through a build-host path, so the copy staged into the packages (/usr/lib/boxon) and the one in
# ~/.cache/boxon-vulkan/bin both run anywhere. The shared library is installed beside it (SONAME
# name, the real file) and packaging/stage-release.sh ships both.
DXIL_LIB="$(readlink -f "$DEPS_DIR/build/libdxil-spirv-c-shared.so.2")"
if [ ! -f "$DXIL_LIB" ]; then
    echo "missing $DEPS_DIR/build/libdxil-spirv-c-shared.so.2 after the dxil-spirv build" >&2
    exit 1
fi
g++ -O2 -std=c++17 \
    "$REPO_ROOT/greenfield/vkback/tools/probe.cpp" \
    -I"$DEPS_DIR" \
    -L"$DEPS_DIR/build" \
    -l:libdxil-spirv-c-shared.so.2 \
    -Wl,-rpath,'$ORIGIN' \
    -o "$DEPS_DIR/build/dxil-probe.new"

# Installed under the GPU run lock (#306), by rename, so a running title keeps the binary it started.
boxon_gpu_lock build-dxil-probe || exit 1
install -m755 "$DXIL_LIB" "$BIN_DIR/libdxil-spirv-c-shared.so.2.tmp"
mv -f "$BIN_DIR/libdxil-spirv-c-shared.so.2.tmp" "$BIN_DIR/libdxil-spirv-c-shared.so.2"
install -m755 "$DEPS_DIR/build/dxil-probe.new" "$BIN_DIR/dxil-probe.tmp"
mv -f "$BIN_DIR/dxil-probe.tmp" "$BIN_DIR/dxil-probe"
boxon_gpu_unlock

# A hardcoded build-host RUNPATH would make the packaged binary depend on this machine.
if readelf -d "$BIN_DIR/dxil-probe" | grep -E 'R(UN)?PATH' | grep -q '/home/\|/tmp/\|/root/'; then
    echo "dxil-probe carries a build-host RUNPATH:" >&2
    readelf -d "$BIN_DIR/dxil-probe" | grep -E 'R(UN)?PATH' >&2
    exit 1
fi

echo "Built $BIN_DIR/dxil-probe (+ libdxil-spirv-c-shared.so.2, RUNPATH \$ORIGIN)"
