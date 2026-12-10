/* Minimal Wine builtin PE stub for universal `MemoryWineLoadUnixLib` (class 1000) fallback.
 *
 * Paired with `x86_64-unix/boxon_vkback.so` (symlink to `libvkback_unix.so`) on `WINEDLLPATH`,
 * this allows `boxon-release.exe` to load `libvkback_unix.so` on Wine 8/9/10, Ubuntu 24.04 wine,
 * Steam Proton 9/10, and UMU-Proton builds that do not implement `MemoryWineLoadUnixLibByName`
 * (class 1002).
 */
int __stdcall DllMain(void *inst, unsigned int reason, void *reserved) {
    (void)inst;
    (void)reason;
    (void)reserved;
    return 1;
}
