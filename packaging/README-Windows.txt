Boxon for Windows (x86_64)
==========================

Quick Start
-----------
1. Extract this entire folder somewhere writable (for example `C:\Boxon\`).
   Keep all executables and `dxil-spirv-c-shared.dll` together in the same
   folder so `boxon-gui.exe` finds `boxon.exe` and the shader tools
   automatically.
2. Double-click `boxon-gui.exe` to open the launcher, add your title folder,
   and press Play.

Prerequisites
-------------
- 64-bit Windows 10 or Windows 11.
- A GPU driver with Vulkan 1.3 support:
  - AMD Radeon (Adrenalin)
  - NVIDIA GeForce (Game Ready / Studio)
  - Intel Arc / Xe Graphics
  (The MSVC C runtime is statically linked; no separate Visual C++ Redistributable install is required.)

Included Files
--------------
- `boxon-gui.exe`            Graphical launcher and settings manager
- `boxon.exe`                Core runtime executable
- `vk-store.exe`             Shader & pipeline store manager
- `translate-dir.exe`        Offline shader translator
- `rect-gs.exe`              Geometry-shader helper
- `dxil-probe.exe`           DXIL-to-SPIR-V translation helper
- `dxil-spirv-c-shared.dll`  Shared library used by `dxil-probe.exe`
- `LICENSE`                  GPL-3.0-or-later license
- `boxon-gui-font-licenses.txt` OFL 1.1 licenses for bundled UI fonts
