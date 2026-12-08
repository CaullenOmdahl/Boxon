//! COFF import libraries (`.lib`).
//!
//! An umbrella import library tells us which DLL provides each API that
//! custom software binaries may link against. That is the map the runtime needs to
//! decide which of our implementations answers which import.

use std::collections::BTreeMap;

use object::read::archive::ArchiveFile;
use object::read::coff::{CoffFile, ImportFile, ImportName, ImportType};
use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget};

use crate::{ImportSymbol, PeError};

/// One `dll!export` pair described by an import library.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LibImport {
    pub dll: String,
    pub export: ImportSymbol,
    pub kind: LibImportKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LibImportKind {
    Code,
    Data,
    Const,
}

/// Result of reading an import library.
#[derive(Debug, Default)]
pub struct ImportLibrary {
    pub imports: Vec<LibImport>,
    /// Members that are not import descriptors (regular objects, head/tail
    /// archive helpers). Reported so nothing is silently lost.
    pub other_members: usize,
}

impl ImportLibrary {
    pub fn parse(data: &[u8]) -> Result<Self, PeError> {
        let archive = ArchiveFile::parse(data)?;
        let mut lib = ImportLibrary::default();
        let mut iname_dlls: BTreeMap<String, String> = BTreeMap::new();
        let mut head_to_iname: BTreeMap<String, String> = BTreeMap::new();
        let mut fallback_dlls: BTreeMap<String, String> = BTreeMap::new();
        let mut coff_stubs: Vec<(Option<String>, ImportSymbol, LibImportKind)> = Vec::new();

        for member in archive.members() {
            let member = member?;
            let Ok(bytes) = member.data(data) else {
                lib.other_members += 1;
                continue;
            };
            if let Ok(import) = ImportFile::parse(bytes) {
                lib.imports.push(LibImport {
                    dll: String::from_utf8_lossy(import.dll()).into_owned(),
                    export: match import.import() {
                        ImportName::Name(name) => ImportSymbol::Name {
                            hint: 0,
                            name: String::from_utf8_lossy(name).into_owned(),
                        },
                        ImportName::Ordinal(o) => ImportSymbol::Ordinal(o),
                    },
                    kind: match import.import_type() {
                        ImportType::Code => LibImportKind::Code,
                        ImportType::Data => LibImportKind::Data,
                        ImportType::Const => LibImportKind::Const,
                    },
                });
                continue;
            }

            if let Ok(coff) = CoffFile::<&[u8]>::parse(bytes) {
                if let Some((iname_sym, dll)) = parse_gnu_tail(&coff) {
                    iname_dlls.insert(iname_sym, dll);
                    lib.other_members += 1;
                    continue;
                }
                if let Some((head_sym, iname_or_dll)) = parse_gnu_head(&coff) {
                    match iname_or_dll {
                        HeadLink::Iname(iname_sym) => {
                            head_to_iname.insert(head_sym, iname_sym);
                        }
                        HeadLink::Dll(dll) => {
                            fallback_dlls.insert(head_sym, dll);
                        }
                    }
                    lib.other_members += 1;
                    continue;
                }
                if let Some(stub) = parse_gnu_stub(&coff) {
                    coff_stubs.push(stub);
                    continue;
                }
            }

            lib.other_members += 1;
        }

        let mut head_dlls = fallback_dlls;
        for (head_sym, iname_sym) in head_to_iname {
            if let Some(dll) = iname_dlls.get(&iname_sym) {
                head_dlls.insert(head_sym, dll.clone());
            }
        }
        let default_dll = if head_dlls.len() == 1 {
            head_dlls.values().next().cloned()
        } else if iname_dlls.len() == 1 {
            iname_dlls.values().next().cloned()
        } else {
            None
        };
        for (head_ref, export, kind) in coff_stubs {
            let dll = head_ref
                .as_deref()
                .and_then(|sym| head_dlls.get(sym).cloned())
                .or_else(|| default_dll.clone());
            if let Some(dll) = dll {
                lib.imports.push(LibImport { dll, export, kind });
            } else {
                lib.other_members += 1;
            }
        }

        lib.imports.sort();
        lib.imports.dedup();
        Ok(lib)
    }
}

enum HeadLink {
    Iname(String),
    Dll(String),
}

fn read_idata7_dll(coff: &CoffFile<'_>) -> Option<String> {
    let idata7 = coff.section_by_name(".idata$7")?;
    let raw = idata7.data().ok()?;
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let dll = std::str::from_utf8(&raw[..end]).ok()?.trim();
    (!dll.is_empty()).then(|| dll.to_owned())
}

fn parse_gnu_tail(coff: &CoffFile<'_>) -> Option<(String, String)> {
    let iname_sym = coff
        .symbols()
        .filter(|s| s.is_definition())
        .filter_map(|s| s.name().ok())
        .find(|name| name.ends_with("_iname"))?
        .to_owned();
    let dll = read_idata7_dll(coff)?;
    Some((iname_sym, dll))
}

fn parse_gnu_head(coff: &CoffFile<'_>) -> Option<(String, HeadLink)> {
    let head_sym = coff
        .symbols()
        .filter(|s| s.is_definition())
        .filter_map(|s| s.name().ok())
        .find(|name| name.starts_with("_head_"))?
        .to_owned();
    if let Some(iname_sym) = coff
        .symbols()
        .filter(|s| !s.is_definition())
        .filter_map(|s| s.name().ok())
        .find(|name| name.ends_with("_iname"))
    {
        return Some((head_sym, HeadLink::Iname(iname_sym.to_owned())));
    }
    let dll = read_idata7_dll(coff)?;
    Some((head_sym, HeadLink::Dll(dll)))
}

fn parse_gnu_stub(
    coff: &CoffFile<'_>,
) -> Option<(Option<String>, ImportSymbol, LibImportKind)> {
    let idata6 = coff.section_by_name(".idata$6")?;
    let raw6 = idata6.data().ok()?;
    if raw6.len() < 3 {
        return None;
    }
    let hint = u16::from_le_bytes([raw6[0], raw6[1]]);
    let name_bytes = &raw6[2..];
    let nul = name_bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(name_bytes.len());
    let name = std::str::from_utf8(&name_bytes[..nul]).ok()?;
    if name.is_empty() {
        return None;
    }

    let head_ref = coff.section_by_name(".idata$7").and_then(|sec| {
        sec.relocations().find_map(|(_, rel)| {
            if let RelocationTarget::Symbol(idx) = rel.target() {
                let sym = coff.symbol_by_index(idx).ok()?;
                let sname = sym.name().ok()?;
                if sname.starts_with("_head_") {
                    return Some(sname.to_owned());
                }
            }
            None
        })
    });

    let has_code = coff
        .section_by_name(".text")
        .and_then(|s| s.data().ok())
        .is_some_and(|d| !d.is_empty());
    let kind = if has_code {
        LibImportKind::Code
    } else {
        LibImportKind::Data
    };

    Some((
        head_ref,
        ImportSymbol::Name {
            hint,
            name: name.to_owned(),
        },
        kind,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_empty_archive_without_imports() {
        let parsed = ImportLibrary::parse(b"!<arch>\n").unwrap();
        assert!(parsed.imports.is_empty());
        assert_eq!(parsed.other_members, 0);
    }

    #[test]
    fn parses_gnu_dlltool_import_objects_when_available() {
        // Minimal synthetic COFF head + stub pair wrapped in an ar archive.
        fn make_coff_head(head_sym: &str, dll: &str) -> Vec<u8> {
            // 1 section (.idata$7), 1 symbol (head_sym)
            let mut out = Vec::new();
            let mut dll_bytes = dll.as_bytes().to_vec();
            dll_bytes.push(0);
            while !dll_bytes.len().is_multiple_of(2) {
                dll_bytes.push(0);
            }
            let sym_off = 20 + 40 + dll_bytes.len();
            // COFF header (20 bytes)
            out.extend_from_slice(&0x8664u16.to_le_bytes()); // Machine: AMD64
            out.extend_from_slice(&1u16.to_le_bytes()); // NumberOfSections
            out.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
            out.extend_from_slice(&(sym_off as u32).to_le_bytes()); // PointerToSymbolTable
            out.extend_from_slice(&1u32.to_le_bytes()); // NumberOfSymbols
            out.extend_from_slice(&0u16.to_le_bytes()); // SizeOfOptionalHeader
            out.extend_from_slice(&0u16.to_le_bytes()); // Characteristics
            // Section header .idata$7 (40 bytes)
            out.extend_from_slice(b".idata$7");
            out.extend_from_slice(&0u32.to_le_bytes()); // VirtualSize
            out.extend_from_slice(&0u32.to_le_bytes()); // VirtualAddress
            out.extend_from_slice(&(dll_bytes.len() as u32).to_le_bytes()); // SizeOfRawData
            out.extend_from_slice(&(60u32).to_le_bytes()); // PointerToRawData
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0xC0000040u32.to_le_bytes());
            out.extend_from_slice(&dll_bytes);
            // Symbol table (18 bytes) + string table
            let mut strtab = Vec::new();
            strtab.extend_from_slice(&0u32.to_le_bytes()); // patched below
            let name_off = strtab.len() as u32;
            strtab.extend_from_slice(head_sym.as_bytes());
            strtab.push(0);
            let total_str = strtab.len() as u32;
            strtab[..4].copy_from_slice(&total_str.to_le_bytes());

            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&name_off.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&1i16.to_le_bytes()); // Section 1
            out.extend_from_slice(&0u16.to_le_bytes());
            out.push(2); // IMAGE_SYM_CLASS_EXTERNAL
            out.push(0);
            out.extend_from_slice(&strtab);
            out
        }

        fn make_coff_stub(export: &str, head_sym: &str) -> Vec<u8> {
            // 3 sections: .text (2 bytes), .idata$6 (hint+name), .idata$7 (4 bytes + 1 reloc)
            let mut idata6 = vec![0u8, 0u8];
            idata6.extend_from_slice(export.as_bytes());
            idata6.push(0);
            while !idata6.len().is_multiple_of(2) {
                idata6.push(0);
            }
            let text = [0xFFu8, 0x25u8];
            let idata7 = [0u8; 4];

            let sec_hdrs_size = 3 * 40;
            let text_off = 20 + sec_hdrs_size;
            let idata6_off = text_off + text.len();
            let idata7_off = idata6_off + idata6.len();
            let reloc_off = idata7_off + idata7.len();
            let sym_off = reloc_off + 10;

            let mut out = Vec::new();
            out.extend_from_slice(&0x8664u16.to_le_bytes());
            out.extend_from_slice(&3u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(sym_off as u32).to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());

            // .text
            out.extend_from_slice(b".text\0\0\0");
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(text.len() as u32).to_le_bytes());
            out.extend_from_slice(&(text_off as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0x60000020u32.to_le_bytes());

            // .idata$6
            out.extend_from_slice(b".idata$6");
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(idata6.len() as u32).to_le_bytes());
            out.extend_from_slice(&(idata6_off as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0xC0000040u32.to_le_bytes());

            // .idata$7
            out.extend_from_slice(b".idata$7");
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(idata7.len() as u32).to_le_bytes());
            out.extend_from_slice(&(idata7_off as u32).to_le_bytes());
            out.extend_from_slice(&(reloc_off as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0xC0000040u32.to_le_bytes());

            out.extend_from_slice(&text);
            out.extend_from_slice(&idata6);
            out.extend_from_slice(&idata7);
            // Relocation (10 bytes): VirtualAddress=0, SymbolTableIndex=0, Type=4 (ADDR32NB)
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&4u16.to_le_bytes());

            let mut strtab = vec![0u8; 4];
            let name_off = strtab.len() as u32;
            strtab.extend_from_slice(head_sym.as_bytes());
            strtab.push(0);
            let total_str = strtab.len() as u32;
            strtab[..4].copy_from_slice(&total_str.to_le_bytes());

            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&name_off.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0i16.to_le_bytes()); // IMAGE_SYM_UNDEFINED
            out.extend_from_slice(&0u16.to_le_bytes());
            out.push(2);
            out.push(0);
            out.extend_from_slice(&strtab);
            out
        }

        fn push_ar_member(ar: &mut Vec<u8>, name: &str, body: &[u8]) {
            let hdr = format!("{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n", name, 0, 0, 0, "100644", body.len());
            ar.extend_from_slice(hdr.as_bytes());
            ar.extend_from_slice(body);
            if !body.len().is_multiple_of(2) {
                ar.push(b'\n');
            }
        }

        let mut ar = b"!<arch>\n".to_vec();
        push_ar_member(&mut ar, "s00000.o/", &make_coff_stub("DemoExport", "_head_demo"));
        push_ar_member(&mut ar, "h.o/", &make_coff_head("_head_demo", "demo_xs.dll"));

        let parsed = ImportLibrary::parse(&ar).unwrap();
        assert_eq!(parsed.imports.len(), 1);
        assert_eq!(parsed.imports[0].dll, "demo_xs.dll");
        assert_eq!(
            parsed.imports[0].export,
            ImportSymbol::Name {
                hint: 0,
                name: "DemoExport".to_owned()
            }
        );
        assert_eq!(parsed.imports[0].kind, LibImportKind::Code);
    }

    #[test]
    fn oversized_archive_member_is_counted_as_other_without_aborting_siblings() {
        // Build a valid short COFF import member + a trailing member whose header declares
        // a size larger than the remaining archive bytes.
        let mut import_body = Vec::new();
        import_body.extend_from_slice(&0u16.to_le_bytes()); // Sig1 = 0
        import_body.extend_from_slice(&0xffffu16.to_le_bytes()); // Sig2 = 0xFFFF
        import_body.extend_from_slice(&0u16.to_le_bytes()); // Version = 0
        import_body.extend_from_slice(&0x8664u16.to_le_bytes()); // Machine = AMD64
        import_body.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
        let sym = b"ValidExport\0";
        let dll = b"valid.dll\0";
        import_body.extend_from_slice(&((sym.len() + dll.len()) as u32).to_le_bytes());
        import_body.extend_from_slice(&0u16.to_le_bytes()); // Ordinal/Hint
        import_body.extend_from_slice(&(0u16 | (1u16 << 2)).to_le_bytes()); // Code + Name
        import_body.extend_from_slice(sym);
        import_body.extend_from_slice(dll);

        let mut ar = b"!<arch>\n".to_vec();
        let hdr1 = format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "valid.dll/",
            0,
            0,
            0,
            "100644",
            import_body.len()
        );
        ar.extend_from_slice(hdr1.as_bytes());
        ar.extend_from_slice(&import_body);
        if !import_body.len().is_multiple_of(2) {
            ar.push(b'\n');
        }
        // Oversized member: declares 99999 bytes when only 4 bytes follow.
        let hdr2 = format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "oversized.o/", 0, 0, 0, "100644", 99999
        );
        ar.extend_from_slice(hdr2.as_bytes());
        ar.extend_from_slice(&[0u8; 4]);

        let parsed = ImportLibrary::parse(&ar).unwrap();
        assert_eq!(parsed.imports.len(), 1);
        assert_eq!(parsed.imports[0].dll, "valid.dll");
        assert_eq!(parsed.other_members, 1);
    }
}
