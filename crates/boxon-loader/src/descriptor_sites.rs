//! Renderer port 2 (`BOXON_PORT_DESCRIPTORS=1`, read in `boxon-gpu-vk`'s
//! `port_descriptors`): instruments caller-supplied descriptor-copy stores so
//! the Vulkan frontend knows which shader-visible descriptor heap slots were
//! written.
//!
//! Each instrumented store becomes a jump to a generated stub that executes
//! the store, checks whether the destination lies in the heap described by
//! [`Marks`], marks the corresponding slot(s) and 4 KiB chunk(s), and jumps
//! back. Every general-purpose register is preserved; flags may be clobbered
//! (callers supply windows whose trailing instructions reset flags before use).
//!
//! Zero target binary RVAs or `.text` byte slices live here; site descriptors
//! are supplied by the caller (for example from an external `TitleProfile`).

/// The cells the stubs read, `#[repr(C)]` in `boxon-gpu-vk`: the heap's first
/// byte, its length in bytes (0: none, nothing is marked), the map of slots
/// (a byte each), the map of chunks (a byte for 128 slots).
pub const MARKS_LEN: usize = 32;

/// Descriptor store instruction shape handled by the stub emitter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreKind {
    /// Single `vmovups [base+index], ymm0` store decoded via [`lea_of`].
    SingleSib,
    /// Four consecutive unrolled 32-byte `vmovups [base_reg+0x60..0], ymm*` stores.
    FourUnrolled { base_reg: u8 },
}

/// A store site to hook: window RVA in the image, store offset inside the
/// window, store byte length, instruction shape, and expected window bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Site {
    pub window: usize,
    pub store: usize,
    pub len: usize,
    pub kind: StoreKind,
    pub bytes: Vec<u8>,
}

/// `lea rax, [base+index]` for a `vmovups [base+index], ymm0` (VEX, ModRM
/// 04h with a SIB byte, no displacement, the stack pointer not its base):
/// `None` for another form.
pub fn lea_of(store: &[u8]) -> Option<[u8; 4]> {
    let (x, b, op_at) = match *store.first()? {
        0xc5 => (false, false, 2),
        0xc4 => {
            let p = *store.get(1)?;
            if p & 0x1f != 1 {
                return None;
            }
            (p & 0x40 == 0, p & 0x20 == 0, 3)
        }
        _ => return None,
    };
    let (op, modrm, sib) = (
        *store.get(op_at)?,
        *store.get(op_at + 1)?,
        *store.get(op_at + 2)?,
    );
    if op != 0x11 || modrm != 0x04 || store.len() != op_at + 3 {
        return None;
    }
    // No base (mode 0, base 101), or the stack pointer as base, or rsp as index (none).
    if sib & 7 == 5 || (sib & 7 == 4 && !b) || (sib >> 3 & 7 == 4 && !x) {
        return None;
    }
    Some([0x48 | u8::from(x) << 1 | u8::from(b), 0x8d, 0x04, sib])
}

/// Generates the stub at `to` for `store` at `at`, marking slots in `marks`
/// and jumping back to `at + store.len()`.
fn stub(store: &[u8], kind: StoreKind, at: usize, to: usize, marks: usize) -> Option<Vec<u8>> {
    match kind {
        StoreKind::FourUnrolled { base_reg } => {
            if base_reg >= 16 || base_reg == 4 || store.len() < 5 {
                return None;
            }
            let mut out = store.to_vec();
            out.extend([0x50, 0x52, 0x51]); // push rax ; push rdx ; push rcx
            // mov rax, base_reg
            out.extend([
                0x48 | ((base_reg >> 3) << 2),
                0x89,
                0xc0 | ((base_reg & 7) << 3),
            ]);
            out.extend([0x48, 0xba]); // mov rdx, marks
            out.extend((marks as u64).to_le_bytes());
            out.extend([0x48, 0x2b, 0x02]); // sub rax, [rdx]
            out.extend([0x48, 0x8b, 0x4a, 0x08]); // mov rcx, [rdx+8]
            out.extend([0x48, 0x81, 0xe9, 0x80, 0x00, 0x00, 0x00]); // sub rcx, 0x80
            out.extend([0x72, 44]); // jb skip (+44)
            out.extend([0x48, 0x39, 0xc8]); // cmp rax, rcx
            out.extend([0x77, 39]); // ja skip (+39)
            out.extend([0x48, 0xc1, 0xe8, 0x05]); // shr rax, 5
            out.extend([0x48, 0x8b, 0x4a, 0x10]); // mov rcx, [rdx+16]
            out.extend([0xc7, 0x04, 0x01, 0x01, 0x01, 0x01, 0x01]); // mov dword [rcx+rax], 0x01010101
            out.extend([0x48, 0x8b, 0x4a, 0x18]); // mov rcx, [rdx+24]
            out.extend([0x48, 0x8d, 0x50, 0x03]); // lea rdx, [rax+3]
            out.extend([0x48, 0xc1, 0xe8, 0x07]); // shr rax, 7
            out.extend([0x48, 0xc1, 0xea, 0x07]); // shr rdx, 7
            out.extend([0xc6, 0x04, 0x01, 0x01]); // mov byte [rcx+rax], 1
            out.extend([0xc6, 0x04, 0x11, 0x01]); // mov byte [rcx+rdx], 1
            out.extend([0x59, 0x5a, 0x58]); // pop rcx ; pop rdx ; pop rax
            let back = crate::console_insn::jump(to + out.len(), at + store.len())?;
            out.extend(back);
            Some(out)
        }
        StoreKind::SingleSib => {
            if store.len() < 5 {
                return None;
            }
            let lea = lea_of(store)?;
            let mut out = store.to_vec();
            out.push(0x50); // push rax
            out.extend(lea); // lea rax, [base+index]
            out.extend([0x52, 0x51]); // push rdx ; push rcx
            out.extend([0x48, 0xba]); // mov rdx, marks
            out.extend((marks as u64).to_le_bytes());
            out.extend([0x48, 0x2b, 0x02]); // sub rax, [rdx]
            out.extend([0x48, 0x3b, 0x42, 0x08]); // cmp rax, [rdx+8]
            out.extend([0x73, 0x18]); // jae past the marks
            out.extend([0x48, 0xc1, 0xe8, 0x05]); // shr rax, 5: the slot
            out.extend([0x48, 0x8b, 0x4a, 0x10]); // mov rcx, [rdx+16]
            out.extend([0xc6, 0x04, 0x01, 0x01]); // mov byte [rcx+rax], 1
            out.extend([0x48, 0xc1, 0xe8, 0x07]); // shr rax, 7: the chunk
            out.extend([0x48, 0x8b, 0x4a, 0x18]); // mov rcx, [rdx+24]
            out.extend([0xc6, 0x04, 0x01, 0x01]); // mov byte [rcx+rax], 1
            out.extend([0x59, 0x5a, 0x58]); // pop rcx ; pop rdx ; pop rax
            let back = crate::console_insn::jump(to + out.len(), at + store.len())?;
            out.extend(back);
            Some(out)
        }
    }
}

/// What became of a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hooked {
    Done,
    /// Its bytes are not the ones expected: left alone.
    Differs,
    /// Outside the image, no room for code near it, or Windows refused.
    Failed(&'static str),
}

static LAST_STUB: [std::sync::atomic::AtomicUsize; 2] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 2];

/// Address and byte length of the stub allocation from the most recent [`apply`]
/// call that patched at least one site.
pub fn last_stub_range() -> Option<(usize, usize)> {
    let len = LAST_STUB[1].load(std::sync::atomic::Ordering::Relaxed);
    (len != 0).then(|| (LAST_STUB[0].load(std::sync::atomic::Ordering::Relaxed), len))
}

/// Hooks `sites` in the image of `size` bytes at `base`; the stubs read the
/// cells at `marks` ([`MARKS_LEN`] bytes).
///
/// # Safety
/// The image stays mapped and no thread runs its code yet; `marks` stays
/// valid for as long as the image runs.
pub unsafe fn apply(base: usize, size: usize, marks: usize, sites: &[Site]) -> Vec<Hooked> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    LAST_STUB[0].store(0, std::sync::atomic::Ordering::Relaxed);
    LAST_STUB[1].store(0, std::sync::atomic::Ordering::Relaxed);
    let mut room: Option<(usize, usize)> = None;
    let mut out = Vec::new();
    for site in sites {
        let done = (|| {
            if site.len < 5
                || site
                    .window
                    .checked_add(site.bytes.len())
                    .is_none_or(|end| end > size)
                || site
                    .store
                    .checked_add(site.len)
                    .is_none_or(|end| end > site.bytes.len())
            {
                return Hooked::Failed("outside the image");
            }
            let window = base + site.window;
            // SAFETY: inside the mapped image (checked above).
            let there =
                unsafe { std::slice::from_raw_parts(window as *const u8, site.bytes.len()) };
            if there != site.bytes {
                return Hooked::Differs;
            }
            let at = window + site.store;
            if room.is_none() {
                room = crate::console_insn::near(at).map(|place| (place, 0));
            }
            let Some((place, used)) = room.as_mut() else {
                return Hooked::Failed("no room for code near target binary");
            };
            let to = *place + *used;
            let store = &site.bytes[site.store..site.store + site.len];
            let (Some(body), Some(jump)) = (
                stub(store, site.kind, at, to, marks),
                crate::console_insn::jump(at, to),
            ) else {
                return Hooked::Failed("not a store of the expected form, or out of reach");
            };
            if *used + body.len() > crate::console_insn::STUBS_LEN {
                return Hooked::Failed("no room for code near target binary");
            }
            let mut old = 0;
            // SAFETY: our own code memory, which nothing runs yet; then the
            // store, whose page is made writable for it and put back, and
            // which nothing runs either.
            unsafe {
                std::ptr::copy_nonoverlapping(body.as_ptr(), to as *mut u8, body.len());
                if VirtualProtect(at as *const _, site.len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                    return Hooked::Failed("Windows would not make it writable");
                }
                std::ptr::write_bytes(at as *mut u8, 0x90, site.len);
                std::ptr::copy_nonoverlapping(jump.as_ptr(), at as *mut u8, jump.len());
                VirtualProtect(at as *const _, site.len, old, &mut old);
                FlushInstructionCache(GetCurrentProcess(), at as *const _, site.len);
            }
            *used += body.len().next_multiple_of(16);
            Hooked::Done
        })();
        let offset = format_args!("{:#x}", site.window + site.store);
        match done {
            Hooked::Done => tracing::info!(
                site = %offset,
                "renderer port 2: descriptor record store patched to mark heap slot (BOXON_PORT_DESCRIPTORS)"
            ),
            Hooked::Differs => tracing::warn!(
                site = %offset,
                "renderer port 2: not patched, bytes at site do not match expected profile"
            ),
            Hooked::Failed(why) => tracing::warn!(site = %offset, why, "renderer port 2: not patched"),
        }
        out.push(done);
    }
    if let Some((place, used)) = room
        && used > 0
    {
        LAST_STUB[0].store(place, std::sync::atomic::Ordering::Relaxed);
        LAST_STUB[1].store(
            crate::console_insn::STUBS_LEN,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Synthetic `Marks` matching `boxon-gpu-vk`'s `#[repr(C)]` layout.
    #[repr(C)]
    struct Marks {
        start: u64,
        len: u64,
        slots: *mut u8,
        chunks: *mut u8,
    }

    fn synthetic_single_sib_site() -> Site {
        // Synthetic window:
        //   and ecx, 7FE0h            (6 bytes)
        //   vmovups ymm0, [rsi]       (4 bytes)
        //   vmovups [rcx+rsi], ymm0   (5 bytes, store at offset 10)
        //   cmp eax, eax              (2 bytes)
        Site {
            window: 0,
            store: 10,
            len: 5,
            kind: StoreKind::SingleSib,
            bytes: vec![
                0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, // and ecx, 7FE0h
                0xc5, 0xfc, 0x10, 0x06, // vmovups ymm0, [rsi]
                0xc5, 0xfc, 0x11, 0x04, 0x31, // vmovups [rcx+rsi], ymm0
                0x39, 0xc0, // cmp eax, eax
            ],
        }
    }

    fn synthetic_four_unrolled_site() -> Site {
        // Synthetic 4-record unrolled store into [rbx+0x60..0]:
        //   vmovups ymm3, [r12+0x60]  (7 bytes)
        //   vmovups [rbx+0x60], ymm3  (5 bytes)
        //   vmovups [rbx+0x40], ymm2  (5 bytes)
        //   vmovups [rbx+0x20], ymm1  (5 bytes)
        //   vmovups [rbx], ymm0       (4 bytes)
        //   xor eax, eax              (2 bytes)
        Site {
            window: 0,
            store: 7,
            len: 19,
            kind: StoreKind::FourUnrolled { base_reg: 3 },
            bytes: vec![
                0xc4, 0xc1, 0x7c, 0x10, 0x5c, 0x24, 0x60, // vmovups ymm3, [r12+0x60]
                0xc5, 0xfc, 0x11, 0x5b, 0x60, // vmovups [rbx+0x60], ymm3
                0xc5, 0xfc, 0x11, 0x53, 0x40, // vmovups [rbx+0x40], ymm2
                0xc5, 0xfc, 0x11, 0x4b, 0x20, // vmovups [rbx+0x20], ymm1
                0xc5, 0xfc, 0x11, 0x03, // vmovups [rbx], ymm0
                0x31, 0xc0, // xor eax, eax
            ],
        }
    }

    #[test]
    fn lea_of_decodes_sib_stores_and_rejects_invalid_forms() {
        assert_eq!(
            lea_of(&[0xc5, 0xfc, 0x11, 0x04, 0x31]).unwrap(),
            [0x48, 0x8d, 0x04, 0x31] // lea rax, [rcx+rsi]
        );
        assert_eq!(
            lea_of(&[0xc4, 0x81, 0x7c, 0x11, 0x04, 0x01]).unwrap(),
            [0x4b, 0x8d, 0x04, 0x01] // lea rax, [r9+r8]
        );
        assert_eq!(
            lea_of(&[0xc4, 0xa1, 0x7c, 0x11, 0x04, 0x07]).unwrap(),
            [0x4a, 0x8d, 0x04, 0x07] // lea rax, [rdi+r8]
        );

        let four = synthetic_four_unrolled_site();
        assert!(
            stub(
                &four.bytes[four.store..four.store + four.len],
                four.kind,
                0x1000,
                0x2000,
                0x3000
            )
            .is_some()
        );

        // Displacement, stack pointer base, or load opcode must be rejected.
        assert!(lea_of(&[0xc5, 0xfc, 0x11, 0x44, 0x31, 0x08]).is_none());
        assert!(lea_of(&[0xc5, 0xfc, 0x11, 0x04, 0x24]).is_none());
        assert!(lea_of(&[0xc5, 0xfc, 0x10, 0x04, 0x31]).is_none());
    }

    #[test]
    fn a_hooked_site_stores_and_marks_its_slot() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        let mut code: Vec<u8> = Vec::new();
        let site = Site {
            window: 0,
            store: 11,
            len: 6,
            kind: StoreKind::SingleSib,
            bytes: vec![
                0x41, 0x81, 0xe0, 0xe0, 0x7f, 0x00, 0x00, // and r8d, 7FE0h
                0xc5, 0xfc, 0x10, 0x06, // vmovups ymm0, [rsi]
                0xc4, 0x81, 0x7c, 0x11, 0x04, 0x01, // vmovups [r9+r8], ymm0
                0x39, 0xc0, // cmp eax, eax
            ],
        };
        code.push(0x56); // push rsi
        code.extend([0x4c, 0x89, 0xc6]); // mov rsi, r8 (record)
        code.extend([0x49, 0x89, 0xc8]); // mov r8, rcx (offset)
        code.extend([0x49, 0x89, 0xd1]); // mov r9, rdx (table)
        let at = code.len();
        code.extend(&site.bytes);
        code.extend([0x4b, 0x8d, 0x04, 0x01]); // lea rax, [r9+r8]
        code.push(0x5e); // pop rsi
        code.extend([0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper ; ret

        type F = unsafe extern "system" fn(u64, *mut u8, *const u8) -> u64;
        // SAFETY: allocates private RWX memory for synthetic code and heap, frees nothing on leak test.
        unsafe {
            let place = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            assert_ne!(place, 0);
            let (plain, hooked) = (place + 0x100 - at, place + 0x1100 - at);
            std::ptr::copy_nonoverlapping(code.as_ptr(), plain as *mut u8, code.len());
            std::ptr::copy_nonoverlapping(code.as_ptr(), hooked as *mut u8, code.len());

            let heap = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            let (mut slots, mut chunks) = (vec![0u8; 0x8000 / 32], vec![0u8; 0x8000 / 32 / 128]);
            let marks = Box::new(Marks {
                start: heap as u64 + 0x2000,
                len: 0x8000,
                slots: slots.as_mut_ptr(),
                chunks: chunks.as_mut_ptr(),
            });
            let mine = [Site {
                window: 0x1100,
                ..site.clone()
            }];
            assert_eq!(
                apply(place, 0x10000, &raw const *marks as usize, &mine),
                [Hooked::Done]
            );
            let stub_range = last_stub_range().expect("apply patched a site");
            assert_ne!(stub_range.0, 0);
            assert_eq!(stub_range.1, crate::console_insn::STUBS_LEN);
            assert_eq!(*((place + 0x1100 + site.store) as *const u8), 0xe9);

            let (plain_fn, hooked_fn): (F, F) = (
                std::mem::transmute::<usize, F>(plain),
                std::mem::transmute::<usize, F>(hooked),
            );
            let record: [u8; 32] = std::array::from_fn(|k| k as u8 ^ 0x5a);
            let table = heap.add(0x2000 + 0x40 * 32);
            let first = plain_fn(0x60 | 0x8000_0000, table.add(0x4000), record.as_ptr());
            let second = hooked_fn(0x60 | 0x8000_0000, table, record.as_ptr());
            assert_eq!(first.wrapping_sub(0x4000), second);
            assert_eq!(std::slice::from_raw_parts(table.add(0x60), 32), &record);
            assert_eq!(std::slice::from_raw_parts(table.add(0x4060), 32), &record);
            let slot = 0x40 + 3;
            assert_eq!(slots[slot], 1);
            assert_eq!(slots.iter().filter(|&&b| b != 0).count(), 1);
            assert_eq!(chunks[slot / 128], 1);

            slots.fill(0);
            chunks.fill(0);
            let below = heap.add(0x1000);
            hooked_fn(0x20, below, record.as_ptr());
            assert_eq!(std::slice::from_raw_parts(below.add(0x20), 32), &record);
            assert!(slots.iter().chain(&chunks).all(|&b| b == 0));
            drop(marks);
        }
    }

    #[test]
    fn other_bytes_are_left_alone() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        let site = synthetic_single_sib_site();
        // SAFETY: allocates private RWX memory for synthetic test.
        unsafe {
            let place = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            let mut bytes = site.bytes.clone();
            bytes[3] = 0x7e;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), place.add(0x100), bytes.len());
            let mine = [Site {
                window: 0x100,
                ..site.clone()
            }];
            assert_eq!(apply(place as usize, 0x10000, 0, &mine), [Hooked::Differs]);
            assert!(last_stub_range().is_none());
            assert_eq!(
                std::slice::from_raw_parts(place.add(0x100), bytes.len()),
                &bytes[..]
            );
            let outside = [Site {
                window: 0xfff8,
                ..site
            }];
            assert!(matches!(
                apply(place as usize, 0x10000, 0, &outside)[..],
                [Hooked::Failed(_)]
            ));
        }
    }

    #[test]
    fn four_record_site_stores_and_marks_four_slots() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        let site = synthetic_four_unrolled_site();
        // fn(table: rcx, src128: rdx)
        let mut code: Vec<u8> = vec![0x53, 0x41, 0x54]; // push rbx ; push r12
        code.extend([0x48, 0x89, 0xcb]); // mov rbx, rcx
        code.extend([0x49, 0x89, 0xd4]); // mov r12, rdx
        code.extend([0xc4, 0xc1, 0x7c, 0x10, 0x04, 0x24]); // vmovups ymm0, [r12]
        code.extend([0xc4, 0xc1, 0x7c, 0x10, 0x4c, 0x24, 0x20]); // vmovups ymm1, [r12+0x20]
        code.extend([0xc4, 0xc1, 0x7c, 0x10, 0x54, 0x24, 0x40]); // vmovups ymm2, [r12+0x40]
        let at = code.len();
        code.extend(&site.bytes);
        code.extend([0x41, 0x5c, 0x5b]); // pop r12 ; pop rbx
        code.extend([0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper ; ret
        type F = unsafe extern "system" fn(*mut u8, *const u8);
        // SAFETY: allocates private RWX memory for synthetic test.
        unsafe {
            let place = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            assert_ne!(place, 0);
            let hooked = place + 0x1100 - at;
            std::ptr::copy_nonoverlapping(code.as_ptr(), hooked as *mut u8, code.len());
            let heap = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            let n_slots = 512usize;
            let (mut slots, mut chunks) = (vec![0u8; n_slots], vec![0u8; n_slots / 128]);
            let marks = Box::new(Marks {
                start: heap as u64 + 0x1000,
                len: (n_slots * 32) as u64,
                slots: slots.as_mut_ptr(),
                chunks: chunks.as_mut_ptr(),
            });
            let mine = [Site {
                window: 0x1100,
                ..site
            }];
            assert_eq!(
                apply(place, 0x10000, &raw const *marks as usize, &mine),
                [Hooked::Done]
            );
            let hooked_fn: F = std::mem::transmute(hooked);
            let src: [u8; 128] = std::array::from_fn(|k| (k as u8).wrapping_mul(3).wrapping_add(1));
            let table = heap.add(0x1000 + 126 * 32);
            hooked_fn(table, src.as_ptr());
            assert_eq!(std::slice::from_raw_parts(table, 128), &src);
            assert_eq!(&slots[126..130], &[1, 1, 1, 1]);
            assert_eq!(slots.iter().filter(|&&b| b != 0).count(), 4);
            assert_eq!(&chunks[0..2], &[1, 1]);

            slots.fill(0);
            chunks.fill(0);
            hooked_fn(heap.add(0x800), src.as_ptr());
            assert_eq!(std::slice::from_raw_parts(heap.add(0x800), 128), &src);
            assert!(slots.iter().chain(&chunks).all(|&b| b == 0));
            drop(marks);
        }
    }
}
