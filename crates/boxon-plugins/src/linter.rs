//! PE64 and ELF64 native entrypoint binary linter (`object` crate).
//!
//! # Ownership & Threading
//! All linter functions operate synchronously on borrowed `&[u8]` image slices and borrowed
//! archive file sets (`&BTreeSet<String>`), returning owned [`LintReport`] structs with zero
//! shared mutable state (`Send + Sync`).
//!
//! # Dataflow
//! During `.xmp` installation (`crate::store::PluginStore::install_xmp`) or package verification,
//! each native [`crate::manifest::Entrypoint`] is parsed via [`lint_entrypoint_binary`]:
//! 1. Verifies 64-bit container format (`PE64` or `ELF64`) and plane/target consistency.
//! 2. Verifies ABI-mandated symbol exports (`xmp_plugin_init` for `xmp-c11-v1`,
//!    `vise_plugin_init` for `vise-v1.1`; `raw-pe-dll` requires PE64 without mandatory export).
//! 3. Scans PE64 normal and delay-load import descriptors, rejecting non-redistributable debug CRTs
//!    (`vcruntime140d.dll`, `msvcp140d.dll`, `ucrtbased.dll`, etc.) and unbundled non-system or
//!    MinGW toolchain DLLs (`libstdc++-6.dll`, `libgcc_s_seh-1.dll`, `libwinpthread-1.dll`, etc.).

use std::collections::BTreeSet;

use object::read::elf::ElfFile64;
use object::read::pe::{ExportTarget, PeFile64};
use object::{Architecture, Endianness, FileKind, LittleEndian as LE, Object, ObjectSymbol};
use serde::{Deserialize, Serialize};

use crate::manifest::{Entrypoint, EntrypointKind, EntrypointPlane, PluginAbi};

/// Detected binary container format of an entrypoint artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryFormat {
    /// 64-bit Windows Portable Executable (`PE32+`).
    Pe64,
    /// 64-bit Executable and Linkable Format (`ELF64`).
    Elf64,
}

/// Severity level of a binary lint finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LintSeverity {
    /// Advisory notice; package remains installable.
    Warning,
    /// Blocking contract violation; package installation is rejected.
    Error,
}

/// Machine-readable classification code for a [`LintFinding`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LintCode {
    /// Image could not be parsed as a valid 64-bit PE64 or ELF64 binary.
    InvalidBinaryFormat,
    /// Binary format disagrees with the entrypoint's declared plane, ABI, or target list.
    TargetFormatMismatch,
    /// Required ABI initialization export (`xmp_plugin_init` or `vise_plugin_init`) is absent.
    MissingRequiredExport,
    /// Binary imports a non-redistributable debug CRT DLL.
    DebugCrtImport,
    /// Binary imports a non-system or toolchain runtime DLL not bundled in the `.xmp` archive.
    UnbundledDllImport,
    /// Bundled MinGW runtime DLL detected (installable, static linking recommended).
    BundledToolchainRuntime,
}

/// Single diagnostic produced by [`lint_entrypoint_binary`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LintFinding {
    /// Severity (`Warning` or `Error`).
    pub severity: LintSeverity,
    /// Structured lint code.
    pub code: LintCode,
    /// Archive-relative entrypoint path that triggered the finding.
    pub entrypoint_path: String,
    /// Human-readable explanation.
    pub message: String,
}

/// Complete inspection report for one native binary entrypoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LintReport {
    /// Detected container format, if parsing succeeded.
    pub format: Option<BinaryFormat>,
    /// Named symbols exported by the binary.
    pub exports: Vec<String>,
    /// Imported shared library / DLL names discovered in the binary.
    pub imports: Vec<String>,
    /// All warnings and errors emitted during inspection.
    pub findings: Vec<LintFinding>,
}

impl LintReport {
    /// Returns `true` if any finding has [`LintSeverity::Error`].
    pub fn has_errors(&self) -> bool {
        self.findings
            .iter()
            .any(|f| f.severity == LintSeverity::Error)
    }

    /// Iterates over all blocking [`LintSeverity::Error`] findings.
    pub fn errors(&self) -> impl Iterator<Item = &LintFinding> {
        self.findings
            .iter()
            .filter(|f| f.severity == LintSeverity::Error)
    }
}

/// Lints a native entrypoint binary slice against its declared [`Entrypoint`] contract and the set
/// of sibling files bundled inside the `.xmp` archive (`archive_files`).
///
/// Non-native entrypoints (`patch`, `vfs_*` with [`PluginAbi::None`]) return an empty passing report.
pub fn lint_entrypoint_binary(
    entrypoint: &Entrypoint,
    bytes: &[u8],
    archive_files: &BTreeSet<String>,
) -> LintReport {
    if entrypoint.kind != EntrypointKind::Native && entrypoint.abi == PluginAbi::None {
        return LintReport {
            format: None,
            exports: Vec::new(),
            imports: Vec::new(),
            findings: Vec::new(),
        };
    }

    let mut report = LintReport {
        format: None,
        exports: Vec::new(),
        imports: Vec::new(),
        findings: Vec::new(),
    };

    let kind = match FileKind::parse(bytes) {
        Ok(k) => k,
        Err(err) => {
            push_err(
                &mut report,
                LintCode::InvalidBinaryFormat,
                &entrypoint.path,
                format!("unrecognized binary container: {err}"),
            );
            return report;
        }
    };

    match kind {
        FileKind::Pe64 => inspect_pe64(entrypoint, bytes, archive_files, &mut report),
        FileKind::Elf64 => inspect_elf64(entrypoint, bytes, &mut report),
        FileKind::Pe32 | FileKind::Elf32 => {
            push_err(
                &mut report,
                LintCode::InvalidBinaryFormat,
                &entrypoint.path,
                "32-bit binaries are not supported; compile a 64-bit PE64 or ELF64 image",
            );
            return report;
        }
        other => {
            push_err(
                &mut report,
                LintCode::InvalidBinaryFormat,
                &entrypoint.path,
                format!("unsupported object file kind {other:?}; expected PE64 or ELF64"),
            );
            return report;
        }
    }

    if report.has_errors() && report.format.is_none() {
        return report;
    }

    verify_target_and_abi(entrypoint, &mut report);
    report
}

fn inspect_pe64(
    entrypoint: &Entrypoint,
    bytes: &[u8],
    archive_files: &BTreeSet<String>,
    report: &mut LintReport,
) {
    let pe = match PeFile64::parse(bytes) {
        Ok(f) => f,
        Err(err) => {
            push_err(
                report,
                LintCode::InvalidBinaryFormat,
                &entrypoint.path,
                format!("invalid PE64 image: {err}"),
            );
            return;
        }
    };

    if pe.architecture() != Architecture::X86_64 {
        push_err(
            report,
            LintCode::TargetFormatMismatch,
            &entrypoint.path,
            format!(
                "unsupported PE64 architecture {:?} (expected X86_64)",
                pe.architecture()
            ),
        );
    }

    report.format = Some(BinaryFormat::Pe64);

    match pe.export_table() {
        Ok(Some(table)) => match table.exports() {
            Ok(list) => {
                for exp in list {
                    if matches!(exp.target, ExportTarget::Address(0)) {
                        continue;
                    }
                    if let Some(name_bytes) = exp.name {
                        report
                            .exports
                            .push(String::from_utf8_lossy(name_bytes).into_owned());
                    }
                }
            }
            Err(err) => push_err(
                report,
                LintCode::InvalidBinaryFormat,
                &entrypoint.path,
                format!("corrupt PE64 export directory: {err}"),
            ),
        },
        Ok(None) => {}
        Err(err) => push_err(
            report,
            LintCode::InvalidBinaryFormat,
            &entrypoint.path,
            format!("failed reading PE64 export directory: {err}"),
        ),
    }

    let mut imported_dlls = Vec::new();
    match pe.import_table() {
        Ok(Some(table)) => match table.descriptors() {
            Ok(mut descs) => loop {
                match descs.next() {
                    Ok(Some(desc)) => match table.name(desc.name.get(LE)) {
                        Ok(name) => imported_dlls.push(String::from_utf8_lossy(name).into_owned()),
                        Err(err) => {
                            push_err(
                                report,
                                LintCode::InvalidBinaryFormat,
                                &entrypoint.path,
                                format!("corrupt PE64 import DLL name: {err}"),
                            );
                            break;
                        }
                    },
                    Ok(None) => break,
                    Err(err) => {
                        push_err(
                            report,
                            LintCode::InvalidBinaryFormat,
                            &entrypoint.path,
                            format!("corrupt PE64 import descriptor table: {err}"),
                        );
                        break;
                    }
                }
            },
            Err(err) => push_err(
                report,
                LintCode::InvalidBinaryFormat,
                &entrypoint.path,
                format!("corrupt PE64 import descriptors: {err}"),
            ),
        },
        Ok(None) => {}
        Err(err) => push_err(
            report,
            LintCode::InvalidBinaryFormat,
            &entrypoint.path,
            format!("failed reading PE64 import directory: {err}"),
        ),
    }

    if let Ok(Some(delay_table)) = pe.delay_load_import_table()
        && let Ok(mut descs) = delay_table.descriptors()
    {
        while let Ok(Some(desc)) = descs.next() {
            if let Ok(name) = delay_table.name(desc.dll_name_rva.get(LE)) {
                imported_dlls.push(String::from_utf8_lossy(name).into_owned());
            }
        }
    }

    let parent_dir = entrypoint
        .path
        .rsplit_once('/')
        .map(|(dir, _)| dir)
        .unwrap_or("");

    for dll in imported_dlls {
        if !report
            .imports
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(&dll))
        {
            report.imports.push(dll.clone());
        }
        let lower = dll.to_ascii_lowercase();
        if is_debug_crt_dll(&lower) {
            push_err(
                report,
                LintCode::DebugCrtImport,
                &entrypoint.path,
                format!(
                    "imports non-redistributable debug CRT '{dll}'; build the plugin in Release mode"
                ),
            );
            continue;
        }
        if is_allowed_system_dll(&lower) {
            continue;
        }
        let bundled = is_dll_bundled_in_archive(&lower, parent_dir, archive_files);
        if !bundled {
            let hint = if is_mingw_runtime_dll(&lower) {
                " (link statically with -static-libgcc -static-libstdc++ -Wl,-Bstatic -lpthread or bundle it in the .xmp)"
            } else {
                " (bundle this DLL alongside the entrypoint inside the .xmp archive)"
            };
            push_err(
                report,
                LintCode::UnbundledDllImport,
                &entrypoint.path,
                format!("imports unbundled non-system DLL '{dll}'{hint}"),
            );
        } else if is_mingw_runtime_dll(&lower) {
            report.findings.push(LintFinding {
                severity: LintSeverity::Warning,
                code: LintCode::BundledToolchainRuntime,
                entrypoint_path: entrypoint.path.clone(),
                message: format!(
                    "bundles toolchain runtime '{dll}'; static linking is recommended to avoid symbol collisions"
                ),
            });
        }
    }
}

fn inspect_elf64(entrypoint: &Entrypoint, bytes: &[u8], report: &mut LintReport) {
    let elf = match ElfFile64::<Endianness>::parse(bytes) {
        Ok(f) => f,
        Err(err) => {
            push_err(
                report,
                LintCode::InvalidBinaryFormat,
                &entrypoint.path,
                format!("invalid ELF64 image: {err}"),
            );
            return;
        }
    };
    report.format = Some(BinaryFormat::Elf64);

    let mut seen = BTreeSet::new();
    for sym in elf.dynamic_symbols().chain(elf.symbols()) {
        if sym.is_definition()
            && sym.is_global()
            && let Ok(name) = sym.name()
            && !name.is_empty()
            && seen.insert(name.to_string())
        {
            report.exports.push(name.to_string());
        }
    }
}

fn verify_target_and_abi(entrypoint: &Entrypoint, report: &mut LintReport) {
    let Some(format) = report.format else {
        return;
    };

    if entrypoint.plane == EntrypointPlane::Guest && format != BinaryFormat::Pe64 {
        push_err(
            report,
            LintCode::TargetFormatMismatch,
            &entrypoint.path,
            "guest-plane native entrypoint must be a 64-bit PE64 DLL",
        );
    }
    if entrypoint
        .targets
        .iter()
        .any(|t| t.eq_ignore_ascii_case("pe-x86_64"))
        && !entrypoint
            .targets
            .iter()
            .any(|t| t.eq_ignore_ascii_case("elf-x86_64"))
        && format != BinaryFormat::Pe64
    {
        push_err(
            report,
            LintCode::TargetFormatMismatch,
            &entrypoint.path,
            "entrypoint declares target 'pe-x86_64' but binary is ELF64",
        );
    }
    if entrypoint
        .targets
        .iter()
        .any(|t| t.eq_ignore_ascii_case("elf-x86_64"))
        && !entrypoint
            .targets
            .iter()
            .any(|t| t.eq_ignore_ascii_case("pe-x86_64"))
        && format != BinaryFormat::Elf64
    {
        push_err(
            report,
            LintCode::TargetFormatMismatch,
            &entrypoint.path,
            "entrypoint declares target 'elf-x86_64' but binary is PE64",
        );
    }

    match &entrypoint.abi {
        PluginAbi::XmpC11V1 => {
            if !report.exports.iter().any(|s| s == "xmp_plugin_init") {
                push_err(
                    report,
                    LintCode::MissingRequiredExport,
                    &entrypoint.path,
                    "ABI 'xmp-c11-v1' requires exported symbol 'xmp_plugin_init'",
                );
            }
        }
        PluginAbi::ViseV1_1 => {
            if !report.exports.iter().any(|s| s == "vise_plugin_init") {
                push_err(
                    report,
                    LintCode::MissingRequiredExport,
                    &entrypoint.path,
                    "ABI 'vise-v1.1' requires exported symbol 'vise_plugin_init'",
                );
            }
        }
        PluginAbi::RawPeDll => {
            if format != BinaryFormat::Pe64 {
                push_err(
                    report,
                    LintCode::TargetFormatMismatch,
                    &entrypoint.path,
                    "ABI 'raw-pe-dll' is only valid for PE64 DLL binaries",
                );
            }
        }
        PluginAbi::None | PluginAbi::Custom(_) => {}
    }
}

fn is_dll_bundled_in_archive(
    dll_lower: &str,
    parent_dir: &str,
    archive_files: &BTreeSet<String>,
) -> bool {
    let expected_sibling = if parent_dir.is_empty() {
        dll_lower.to_string()
    } else {
        format!("{parent_dir}/{dll_lower}")
    };
    archive_files
        .iter()
        .any(|p| p.eq_ignore_ascii_case(&expected_sibling))
}

/// Returns `true` if `dll_lower` (lowercase) is a known MinGW / GCC toolchain runtime DLL.
pub fn is_mingw_runtime_dll(dll_lower: &str) -> bool {
    matches!(
        dll_lower,
        "libstdc++-6.dll"
            | "libgcc_s_seh-1.dll"
            | "libgcc_s_dw2-1.dll"
            | "libwinpthread-1.dll"
            | "libssp-0.dll"
            | "libgomp-1.dll"
            | "libatomic-1.dll"
            | "libquadmath-0.dll"
    )
}

/// Returns `true` if `dll_lower` (lowercase) is a debug C/C++ runtime DLL.
pub fn is_debug_crt_dll(dll_lower: &str) -> bool {
    matches!(
        dll_lower,
        "ucrtbased.dll"
            | "vcruntime140d.dll"
            | "vcruntime140_1d.dll"
            | "msvcp140d.dll"
            | "msvcp140_1d.dll"
            | "msvcp140_2d.dll"
            | "concrt140d.dll"
            | "vccorlib140d.dll"
            | "msvcr120d.dll"
            | "msvcp120d.dll"
            | "msvcr110d.dll"
            | "msvcp110d.dll"
            | "msvcr100d.dll"
            | "msvcp100d.dll"
            | "msvcr90d.dll"
            | "msvcp90d.dll"
            | "msvcrtd.dll"
            | "msvcirtd.dll"
    )
}

/// Returns `true` if `dll_lower` (lowercase) is a standard Win32, Wine, UCRT, or release VC++ system DLL.
pub fn is_allowed_system_dll(dll_lower: &str) -> bool {
    if dll_lower.starts_with("api-ms-win-") || dll_lower.starts_with("ext-ms-win-") {
        return true;
    }
    matches!(
        dll_lower,
        "kernel32.dll"
            | "kernelbase.dll"
            | "ntdll.dll"
            | "user32.dll"
            | "gdi32.dll"
            | "advapi32.dll"
            | "shell32.dll"
            | "ole32.dll"
            | "oleaut32.dll"
            | "shlwapi.dll"
            | "comctl32.dll"
            | "comdlg32.dll"
            | "imm32.dll"
            | "winmm.dll"
            | "ws2_32.dll"
            | "iphlpapi.dll"
            | "winhttp.dll"
            | "wininet.dll"
            | "crypt32.dll"
            | "bcrypt.dll"
            | "bcryptprimitives.dll"
            | "ncrypt.dll"
            | "secur32.dll"
            | "rpcrt4.dll"
            | "version.dll"
            | "dbghelp.dll"
            | "psapi.dll"
            | "setupapi.dll"
            | "cfgmgr32.dll"
            | "powrprof.dll"
            | "dwmapi.dll"
            | "uxtheme.dll"
            | "hid.dll"
            | "xinput1_4.dll"
            | "xinput1_3.dll"
            | "xinput9_1_0.dll"
            | "dinput8.dll"
            | "msvcrt.dll"
            | "ucrtbase.dll"
            | "vcruntime140.dll"
            | "vcruntime140_1.dll"
            | "msvcp140.dll"
            | "msvcp140_1.dll"
            | "msvcp140_2.dll"
            | "concrt140.dll"
            | "vulkan-1.dll"
            | "dxgi.dll"
            | "d3d12.dll"
            | "d3d11.dll"
            | "d3dcompiler_47.dll"
            | "opengl32.dll"
            | "xaudio2_9.dll"
            | "mmdevapi.dll"
            | "avrt.dll"
    )
}

fn push_err(report: &mut LintReport, code: LintCode, path: &str, msg: impl Into<String>) {
    report.findings.push(LintFinding {
        severity: LintSeverity::Error,
        code,
        entrypoint_path: path.to_string(),
        message: msg.into(),
    });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Synthesizes a minimal valid PE32+ (x86_64) DLL in memory with the requested exported symbol
    /// names and imported DLL names (each importing a single dummy ordinal thunk) for unit tests.
    pub(crate) fn build_synthetic_pe64_dll(exports: &[&str], imported_dlls: &[&str]) -> Vec<u8> {
        let mut buf = vec![0u8; 0x1000];
        // DOS header
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());

        // NT headers at 0x80: Signature "PE\0\0"
        buf[0x80..0x84].copy_from_slice(b"PE\0\0");
        // IMAGE_FILE_HEADER (20 bytes at 0x84)
        buf[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes()); // Machine = AMD64
        buf[0x86..0x88].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections = 1
        buf[0x94..0x96].copy_from_slice(&0x00f0u16.to_le_bytes()); // SizeOfOptionalHeader = 240
        buf[0x96..0x98].copy_from_slice(&0x2022u16.to_le_bytes()); // Characteristics = EXECUTABLE | LARGE_ADDRESS | DLL

        // IMAGE_OPTIONAL_HEADER64 (240 bytes at 0x98)
        let opt = 0x98usize;
        buf[opt..opt + 2].copy_from_slice(&0x020bu16.to_le_bytes()); // PE32+
        buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
        buf[opt + 24..opt + 32].copy_from_slice(&0x0001_8000_0000u64.to_le_bytes()); // ImageBase
        buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
        buf[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
        buf[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes()); // SizeOfImage
        buf[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
        buf[opt + 68..opt + 70].copy_from_slice(&2u16.to_le_bytes()); // Subsystem = WINDOWS_GUI
        buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes = 16

        // Single section `.rdata` mapped at RVA 0x1000, raw offset 0x200, size 0xE00
        let sec = opt + 240; // 0x188
        buf[sec..sec + 6].copy_from_slice(b".rdata");
        buf[sec + 8..sec + 12].copy_from_slice(&0x0e00u32.to_le_bytes()); // VirtualSize
        buf[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualAddress
        buf[sec + 16..sec + 20].copy_from_slice(&0x0e00u32.to_le_bytes()); // SizeOfRawData
        buf[sec + 20..sec + 24].copy_from_slice(&0x0200u32.to_le_bytes()); // PointerToRawData
        buf[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CODE | EXEC | READ

        // Helper mapping RVA 0x1000..0x1E00 -> file offset 0x200..0x1000
        let mut cursor_rva = 0x1010u32; // 0x1000 holds dummy ret instruction (0xC3)
        buf[0x200] = 0xc3;

        let write_at = |buf: &mut [u8], rva: u32, data: &[u8]| {
            let off = (rva - 0x1000 + 0x200) as usize;
            buf[off..off + data.len()].copy_from_slice(data);
        };

        // Export directory (DataDirectory[0] at opt + 112)
        if !exports.is_empty() {
            let exp_dir_rva = cursor_rva;
            cursor_rva += 40;
            let count = exports.len() as u32;
            let funcs_rva = cursor_rva;
            cursor_rva += count * 4;
            let names_rva = cursor_rva;
            cursor_rva += count * 4;
            let ords_rva = cursor_rva;
            cursor_rva += count * 2;
            if !cursor_rva.is_multiple_of(4) {
                cursor_rva += 2;
            }
            let dll_name_rva = cursor_rva;
            write_at(&mut buf, dll_name_rva, b"plugin.dll\0");
            cursor_rva += 12;

            for (i, &sym) in exports.iter().enumerate() {
                let sym_rva = cursor_rva;
                write_at(&mut buf, sym_rva, sym.as_bytes());
                write_at(&mut buf, sym_rva + sym.len() as u32, &[0]);
                cursor_rva += (sym.len() as u32 + 4) & !3;

                write_at(
                    &mut buf,
                    funcs_rva + (i as u32) * 4,
                    &0x1000u32.to_le_bytes(),
                );
                write_at(&mut buf, names_rva + (i as u32) * 4, &sym_rva.to_le_bytes());
                write_at(
                    &mut buf,
                    ords_rva + (i as u32) * 2,
                    &(i as u16).to_le_bytes(),
                );
            }

            let mut dir_bytes = [0u8; 40];
            dir_bytes[12..16].copy_from_slice(&dll_name_rva.to_le_bytes());
            dir_bytes[16..20].copy_from_slice(&1u32.to_le_bytes()); // Base ordinal = 1
            dir_bytes[20..24].copy_from_slice(&count.to_le_bytes()); // NumberOfFunctions
            dir_bytes[24..28].copy_from_slice(&count.to_le_bytes()); // NumberOfNames
            dir_bytes[28..32].copy_from_slice(&funcs_rva.to_le_bytes());
            dir_bytes[32..36].copy_from_slice(&names_rva.to_le_bytes());
            dir_bytes[36..40].copy_from_slice(&ords_rva.to_le_bytes());
            write_at(&mut buf, exp_dir_rva, &dir_bytes);

            let exp_size = cursor_rva - exp_dir_rva;
            buf[opt + 112..opt + 116].copy_from_slice(&exp_dir_rva.to_le_bytes());
            buf[opt + 116..opt + 120].copy_from_slice(&exp_size.to_le_bytes());
        }

        // Import directory (DataDirectory[1] at opt + 120)
        if !imported_dlls.is_empty() {
            cursor_rva = (cursor_rva + 7) & !7;
            let imp_dir_rva = cursor_rva;
            cursor_rva += ((imported_dlls.len() + 1) * 20) as u32;
            cursor_rva = (cursor_rva + 7) & !7;

            for (i, &dll) in imported_dlls.iter().enumerate() {
                let thunk_rva = cursor_rva;
                // Ordinal import #1 (`1 << 63 | 1`) + 8-byte zero terminator
                let ord_thunk = (1u64 << 63) | 1u64;
                write_at(&mut buf, thunk_rva, &ord_thunk.to_le_bytes());
                cursor_rva += 16;

                let name_rva = cursor_rva;
                write_at(&mut buf, name_rva, dll.as_bytes());
                write_at(&mut buf, name_rva + dll.len() as u32, &[0]);
                cursor_rva = (cursor_rva + dll.len() as u32 + 8) & !7;

                let mut desc = [0u8; 20];
                desc[0..4].copy_from_slice(&thunk_rva.to_le_bytes()); // OriginalFirstThunk
                desc[12..16].copy_from_slice(&name_rva.to_le_bytes()); // Name
                desc[16..20].copy_from_slice(&thunk_rva.to_le_bytes()); // FirstThunk
                write_at(&mut buf, imp_dir_rva + (i as u32) * 20, &desc);
            }

            let imp_size = cursor_rva - imp_dir_rva;
            buf[opt + 120..opt + 124].copy_from_slice(&imp_dir_rva.to_le_bytes());
            buf[opt + 124..opt + 128].copy_from_slice(&imp_size.to_le_bytes());
        }

        buf
    }

    /// Synthesizes a minimal valid 64-bit little-endian ELF shared object (`.so`) exporting `sym`.
    fn build_synthetic_elf64_so(sym: Option<&str>) -> Vec<u8> {
        let mut dynstr = vec![0u8]; // index 0 = ""
        let sym_name_off = if let Some(s) = sym {
            let off = dynstr.len() as u32;
            dynstr.extend_from_slice(s.as_bytes());
            dynstr.push(0);
            off
        } else {
            0
        };
        let mut shstrtab = Vec::new();
        shstrtab.push(0);
        let sh_text_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".text\0");
        let sh_dynsym_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".dynsym\0");
        let sh_dynstr_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".dynstr\0");
        let sh_shstr_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".shstrtab\0");

        let mut dynsym = vec![0u8; 24]; // null symbol
        if sym.is_some() {
            let mut entry = [0u8; 24];
            entry[0..4].copy_from_slice(&sym_name_off.to_le_bytes());
            entry[4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
            entry[6..8].copy_from_slice(&1u16.to_le_bytes()); // st_shndx = 1 (.text)
            entry[8..16].copy_from_slice(&0x100u64.to_le_bytes()); // st_value
            entry[16..24].copy_from_slice(&1u64.to_le_bytes()); // st_size
            dynsym.extend_from_slice(&entry);
        }

        let mut buf = vec![0u8; 64]; // ELF64 header
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        buf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        buf[60..62].copy_from_slice(&5u16.to_le_bytes()); // e_shnum = 5
        buf[62..64].copy_from_slice(&4u16.to_le_bytes()); // e_shstrndx = 4

        let push_aligned = |b: &mut Vec<u8>, data: &[u8]| -> (u64, u64) {
            while !b.len().is_multiple_of(8) {
                b.push(0);
            }
            let off = b.len() as u64;
            b.extend_from_slice(data);
            (off, data.len() as u64)
        };

        let (text_off, text_sz) = push_aligned(&mut buf, &[0xc3]);
        let (dynsym_off, dynsym_sz) = push_aligned(&mut buf, &dynsym);
        let (dynstr_off, dynstr_sz) = push_aligned(&mut buf, &dynstr);
        let (shstr_off, shstr_sz) = push_aligned(&mut buf, &shstrtab);

        while !buf.len().is_multiple_of(8) {
            buf.push(0);
        }
        let shoff = buf.len() as u64;
        buf[40..48].copy_from_slice(&shoff.to_le_bytes());

        let write_shdr = |b: &mut Vec<u8>,
                          name: u32,
                          sh_type: u32,
                          flags: u64,
                          addr: u64,
                          off: u64,
                          size: u64,
                          link: u32,
                          info: u32,
                          entsize: u64| {
            let mut sh = [0u8; 64];
            sh[0..4].copy_from_slice(&name.to_le_bytes());
            sh[4..8].copy_from_slice(&sh_type.to_le_bytes());
            sh[8..16].copy_from_slice(&flags.to_le_bytes());
            sh[16..24].copy_from_slice(&addr.to_le_bytes());
            sh[24..32].copy_from_slice(&off.to_le_bytes());
            sh[32..40].copy_from_slice(&size.to_le_bytes());
            sh[40..44].copy_from_slice(&link.to_le_bytes());
            sh[44..48].copy_from_slice(&info.to_le_bytes());
            sh[48..56].copy_from_slice(&8u64.to_le_bytes());
            sh[56..64].copy_from_slice(&entsize.to_le_bytes());
            b.extend_from_slice(&sh);
        };

        write_shdr(&mut buf, 0, 0, 0, 0, 0, 0, 0, 0, 0); // [0] NULL
        write_shdr(
            &mut buf,
            sh_text_name,
            1,
            6,
            0x100,
            text_off,
            text_sz,
            0,
            0,
            0,
        ); // [1] .text (SHT_PROGBITS)
        write_shdr(
            &mut buf,
            sh_dynsym_name,
            11,
            2,
            0,
            dynsym_off,
            dynsym_sz,
            3,
            1,
            24,
        ); // [2] .dynsym (SHT_DYNSYM, link=3)
        write_shdr(
            &mut buf,
            sh_dynstr_name,
            3,
            2,
            0,
            dynstr_off,
            dynstr_sz,
            0,
            0,
            0,
        ); // [3] .dynstr (SHT_STRTAB)
        write_shdr(
            &mut buf,
            sh_shstr_name,
            3,
            0,
            0,
            shstr_off,
            shstr_sz,
            0,
            0,
            0,
        ); // [4] .shstrtab
        buf
    }

    fn make_ep(abi: PluginAbi, plane: EntrypointPlane, target: &str, path: &str) -> Entrypoint {
        Entrypoint {
            slot: "main".to_string(),
            kind: EntrypointKind::Native,
            abi,
            plane,
            targets: vec![target.to_string()],
            platforms: Vec::new(),
            runners: Vec::new(),
            priority: 0,
            path: path.to_string(),
            sha256: "0".repeat(64),
        }
    }

    #[test]
    fn verifies_abi_exports_across_xmp_vise_and_raw_pe_dll() {
        let files = BTreeSet::from(["bin/mod.dll".to_string()]);

        let xmp_pe = build_synthetic_pe64_dll(&["xmp_plugin_init"], &["KERNEL32.dll"]);
        let ep_xmp = make_ep(
            PluginAbi::XmpC11V1,
            EntrypointPlane::Guest,
            "pe-x86_64",
            "bin/mod.dll",
        );
        assert!(!lint_entrypoint_binary(&ep_xmp, &xmp_pe, &files).has_errors());

        // Missing vise_plugin_init on vise-v1.1 fails
        let ep_vise = make_ep(
            PluginAbi::ViseV1_1,
            EntrypointPlane::Guest,
            "pe-x86_64",
            "bin/mod.dll",
        );
        let bad_vise = lint_entrypoint_binary(&ep_vise, &xmp_pe, &files);
        assert!(bad_vise.has_errors());
        assert!(
            bad_vise
                .findings
                .iter()
                .any(|f| f.code == LintCode::MissingRequiredExport)
        );

        // vise_plugin_init passes vise-v1.1
        let vise_pe = build_synthetic_pe64_dll(&["vise_plugin_init"], &["kernel32.dll"]);
        assert!(!lint_entrypoint_binary(&ep_vise, &vise_pe, &files).has_errors());

        // raw-pe-dll passes with zero custom exports
        let raw_pe = build_synthetic_pe64_dll(&[], &["kernel32.dll", "ucrtbase.dll"]);
        let ep_raw = make_ep(
            PluginAbi::RawPeDll,
            EntrypointPlane::Guest,
            "pe-x86_64",
            "bin/mod.dll",
        );
        assert!(!lint_entrypoint_binary(&ep_raw, &raw_pe, &files).has_errors());
        assert!(lint_entrypoint_binary(&ep_xmp, &raw_pe, &files).has_errors());
    }

    #[test]
    fn flags_unbundled_mingw_and_debug_crt_imports() {
        let bad_pe = build_synthetic_pe64_dll(
            &["xmp_plugin_init"],
            &[
                "kernel32.dll",
                "libstdc++-6.dll",
                "libgcc_s_seh-1.dll",
                "libwinpthread-1.dll",
                "vcruntime140d.dll",
            ],
        );
        let ep = make_ep(
            PluginAbi::XmpC11V1,
            EntrypointPlane::Guest,
            "pe-x86_64",
            "bin/mod.dll",
        );
        let unbundled_files = BTreeSet::from(["bin/mod.dll".to_string()]);
        let report = lint_entrypoint_binary(&ep, &bad_pe, &unbundled_files);
        assert!(report.has_errors());
        let unbundled_count = report
            .findings
            .iter()
            .filter(|f| f.code == LintCode::UnbundledDllImport)
            .count();
        assert_eq!(unbundled_count, 3);
        assert!(
            report
                .findings
                .iter()
                .any(|f| f.code == LintCode::DebugCrtImport)
        );

        // If MinGW runtimes are bundled next to mod.dll (and no debug CRT is imported), passes with warnings
        let mingw_only = build_synthetic_pe64_dll(
            &["xmp_plugin_init"],
            &["kernel32.dll", "libwinpthread-1.dll"],
        );
        let bundled_files = BTreeSet::from([
            "bin/mod.dll".to_string(),
            "bin/libwinpthread-1.dll".to_string(),
        ]);
        let bundled_report = lint_entrypoint_binary(&ep, &mingw_only, &bundled_files);
        assert!(!bundled_report.has_errors());
        assert!(
            bundled_report
                .findings
                .iter()
                .any(|f| f.code == LintCode::BundledToolchainRuntime)
        );
    }

    #[test]
    fn inspects_elf64_host_entrypoints() {
        let elf_ok = build_synthetic_elf64_so(Some("xmp_plugin_init"));
        let elf_empty = build_synthetic_elf64_so(None);
        let ep = make_ep(
            PluginAbi::XmpC11V1,
            EntrypointPlane::Host,
            "elf-x86_64",
            "bin/host_mod.so",
        );
        let files = BTreeSet::from(["bin/host_mod.so".to_string()]);
        assert!(!lint_entrypoint_binary(&ep, &elf_ok, &files).has_errors());
        assert!(lint_entrypoint_binary(&ep, &elf_empty, &files).has_errors());
    }
}
