//! Profile-driven AOB debugging aids applied before target execution starts:
//!
//! - `BOXON_UPSCALER=<kind>`: forces the target's upscaler picker to return `kind`.
//! - `BOXON_FFX_SCALE=<scale>`: overrides the FidelityFX path's render scale
//!   using `load_offsets` and `slot_offset` from the loaded `TitleProfile`.
//!
//! Zero target binary patterns, offsets, or byte slices live here; everything
//! is supplied dynamically by an external [`boxon_game::TitleProfile`] and
//! matched via [`boxon_loader::pattern`]. When no profile or AOB section is
//! loaded, this pass is a clean no-op.

use anyhow::{Result, bail};
use boxon_loader::pattern::find_once;
use boxon_loader::{CodeWrite, LoadedImage};

/// Applies any AOB-based upscaler patches requested by environment variables
/// when the active `TitleProfile` provides matching `title_patches` patterns.
pub(crate) fn apply(
    image: &LoadedImage,
    profile: Option<&boxon_game::TitleProfile>,
) -> Result<()> {
    let valid_kinds = profile
        .and_then(|p| p.resolution.as_ref())
        .map(|r| r.valid_upscaler_kinds.as_slice())
        .filter(|k| !k.is_empty());
    let has_rva_picker = profile
        .and_then(|p| p.resolution.as_ref())
        .is_some_and(|r| r.picker_site.is_some());
    let has_rva_ffx = profile
        .and_then(|p| p.resolution.as_ref())
        .is_some_and(|r| r.ffx_scale_site.is_some());

    let kind = if has_rva_picker && boxon_loader::resolution::asked_upscaler(valid_kinds).is_some()
    {
        None
    } else {
        requested("BOXON_UPSCALER", "<kind>", |s| s.parse::<u32>().ok())
    };
    let scale = if has_rva_ffx && boxon_loader::resolution::asked_ffx_scale().is_some() {
        None
    } else {
        requested("BOXON_FFX_SCALE", "<scale in (0, 1]>", |s| {
            s.parse::<f32>().ok().filter(|s| *s > 0.0 && *s <= 1.0)
        })
    };

    if kind.is_none() && scale.is_none() {
        return Ok(());
    }

    let Some(tp) = profile.and_then(|p| p.title_patches.as_ref()) else {
        eprintln!("Boxon: no AOB title patch patterns in profile; skipping");
        return Ok(());
    };

    // Everything requested is located before anything is written.
    let picker = kind.map(|k| {
        k.and_then(|kind| {
            tp.upscaler_picker
                .as_ref()
                .and_then(|spec| picker_patch(image, spec, kind))
        })
    });
    let scale = scale.map(|s| {
        s.and_then(|scale| {
            tp.ffx_scale
                .as_ref()
                .and_then(|spec| scale_patch(image, spec, scale))
        })
    });

    match (scale, picker) {
        (None, None) => {}
        (Some(scale), None) => {
            if let Some(scale) = scale {
                scale.write(image)?;
            }
        }
        (None, Some(picker)) => {
            if let Some(picker) = picker
                && picker.write(image)?
            {
                eprintln!(
                    "Boxon: BOXON_UPSCALER applied without BOXON_FFX_SCALE; target keeps its default FidelityFX scale"
                );
            }
        }
        (Some(Some(scale)), Some(Some(picker))) => {
            if !scale.write(image)? {
                eprintln!("Boxon: upscaler picker left alone without its render scale");
            } else if !picker.write(image)? {
                bail!("only the FidelityFX render scale was patched, not the upscaler picker");
            }
        }
        (Some(_), Some(_)) => {
            eprintln!(
                "Boxon: neither FidelityFX patch applied: BOXON_UPSCALER and BOXON_FFX_SCALE go together"
            );
        }
    }
    Ok(())
}

/// Switch `name`: `None` if unset, `Some(None)` (logged) if malformed.
fn requested<T>(name: &str, form: &str, parse: impl Fn(&str) -> Option<T>) -> Option<Option<T>> {
    let spec = boxon_core::env::var_result(name).ok()?;
    let value = parse(spec.trim());
    if value.is_none() {
        eprintln!("Boxon: {name}={spec}: expected {form}");
    }
    Some(value)
}

/// Code to write at `target + rva`, found and checked.
struct Patch {
    what: String,
    rva: usize,
    bytes: Vec<u8>,
}

impl Patch {
    /// Writes it. Returns `false` (logged) if nothing was changed.
    fn write(&self, image: &LoadedImage) -> Result<bool> {
        let at = format!("{} at target+{:#x}", self.what, self.rva);
        // SAFETY: `apply` runs before target code and before any diagnostics thread.
        match unsafe { image.write_code(self.rva, &self.bytes) } {
            Ok(CodeWrite::Done) => {
                eprintln!("Boxon: patched {at}");
                Ok(true)
            }
            Ok(CodeWrite::Refused(why)) => {
                eprintln!("Boxon: {at} not patched: {why}");
                Ok(false)
            }
            Err(e) => bail!("{at}: {e}"),
        }
    }
}

fn picker_patch(
    image: &LoadedImage,
    spec: &boxon_game::PickerAobSpec,
    kind: u32,
) -> Option<Patch> {
    let rva = find_once(image, &spec.what, &spec.pattern)?;
    Some(Patch {
        what: format!("{} (returns {kind})", spec.what),
        rva,
        bytes: picker_stub(kind).to_vec(),
    })
}

fn scale_patch(
    image: &LoadedImage,
    spec: &boxon_game::FfxScaleAobSpec,
    scale: f32,
) -> Option<Patch> {
    let rva = find_once(image, &spec.what, &spec.pattern)?;
    if rva
        .checked_add(spec.span)
        .is_none_or(|end| end > image.info().size_of_image as usize)
    {
        eprintln!(
            "Boxon: {} at target+{rva:#x} not patched: span exceeds image bounds",
            spec.what
        );
        return None;
    }
    // SAFETY: `rva + spec.span` is within the mapped image before any target code runs.
    let mut bytes =
        unsafe { std::slice::from_raw_parts((image.base() + rva) as *const u8, spec.span) }
            .to_vec();
    if !patch_scale(&mut bytes, scale, spec.span, spec.load_offsets, spec.slot_offset) {
        eprintln!(
            "Boxon: {} at target+{rva:#x} not patched: unexpected code",
            spec.what
        );
        return None;
    }
    Some(Patch {
        what: format!("{} ({scale})", spec.what),
        rva,
        bytes,
    })
}

/// `mov eax, kind; ret`.
fn picker_stub(kind: u32) -> [u8; 6] {
    let mut stub = [0xB8, 0, 0, 0, 0, 0xC3];
    stub[1..5].copy_from_slice(&kind.to_le_bytes());
    stub
}

/// Points both `vmovss xmm0, [rip+disp32]` scale loads at `scale` written into
/// `int3` padding at `slot_offset`. Returns `false` without mutating `code` if
/// the expected instructions or padding are absent.
fn patch_scale(
    code: &mut [u8],
    scale: f32,
    span: usize,
    load_offsets: [usize; 2],
    slot_offset: usize,
) -> bool {
    const VMOVSS_RIP: [u8; 4] = [0xC5, 0xFA, 0x10, 0x05];
    if code.len() < span
        || slot_offset.checked_add(4).is_none_or(|end| end > code.len())
        || load_offsets.iter().any(|&l| {
            l.checked_add(8).is_none_or(|end| end > code.len()) || code[l..l + 4] != VMOVSS_RIP
        })
        || code[slot_offset..slot_offset + 4] != [0xCC; 4]
    {
        return false;
    }
    code[slot_offset..slot_offset + 4].copy_from_slice(&scale.to_le_bytes());
    for l in load_offsets {
        let disp = (slot_offset as isize - (l as isize + 8)) as i32;
        code[l + 4..l + 8].copy_from_slice(&disp.to_le_bytes());
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_scale_loads_point_at_patched_constant() {
        let span = 0x40;
        let load_offsets = [0x10, 0x20];
        let slot_offset = 0x38;
        let mut code = vec![0x90u8; span];
        for at in load_offsets {
            code[at..at + 8].copy_from_slice(&[0xC5, 0xFA, 0x10, 0x05, 1, 2, 3, 4]);
        }
        code[0x34..].fill(0xCC);
        assert!(patch_scale(&mut code, 0.5, span, load_offsets, slot_offset));
        assert_eq!(code[slot_offset..slot_offset + 4], 0.5f32.to_le_bytes());
        for at in load_offsets {
            let disp = i32::from_le_bytes(code[at + 4..at + 8].try_into().unwrap());
            assert_eq!(at as i32 + 8 + disp, slot_offset as i32);
        }
        // Padding consumed: a second pass refuses without touching anything.
        let before = code.clone();
        assert!(!patch_scale(&mut code, 0.25, span, load_offsets, slot_offset));
        assert_eq!(code, before);
    }

    #[test]
    fn non_matching_scale_code_is_left_alone() {
        let mut code = vec![0xCCu8; 0x40];
        assert!(!patch_scale(&mut code, 0.5, 0x40, [0x10, 0x20], 0x38));
        assert!(code.iter().all(|&b| b == 0xCC));
    }

    #[test]
    fn picker_stub_returns_kind() {
        assert_eq!(picker_stub(7), [0xB8, 7, 0, 0, 0, 0xC3]);
    }
}
