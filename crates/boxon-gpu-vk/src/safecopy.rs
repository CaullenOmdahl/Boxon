//! Copies between our memory and the title's that fail instead of faulting.
//!
//! Title memory may be unmapped, remapped or made read-only by the title's
//! other threads while we copy it, so copies went through the kernel
//! (`ReadProcessMemory`, `NtWriteVirtualMemory`), which reports a missing
//! page instead of faulting: some 35,000 calls a frame, each of which locks
//! the pages it copies, 39 ms of kernel time on the submitting thread alone.
//!
//! [`copy`] is one `rep movsb`. A fault in it is taken by the handler of
//! [`crate::watch`] (`on_write`, the first in the process), which opens a
//! block we guard ourselves and lets the copy go on, and otherwise sends it
//! to its failing exit. `BOXON_SAFE_COPY=0`: through the kernel, as before.

use std::sync::OnceLock;

const _: () = assert!(crate::descriptor::VIEW_TAG == 0x45495676);

std::arch::global_asm!(
    ".globl boxon_vk_safe_copy",
    ".globl boxon_vk_safe_copy_at",
    ".globl boxon_vk_safe_copy_after",
    ".globl boxon_vk_safe_copy_failed",
    // rcx destination, rdx source, r8 bytes; eax: whether all were copied.
    // A leaf that leaves the stack alone (the two registers it must give
    // back are kept in volatile ones), so a stack walk through it works.
    "boxon_vk_safe_copy:",
    "mov r10, rsi",
    "mov r11, rdi",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "boxon_vk_safe_copy_at:",
    "rep movsb",
    "boxon_vk_safe_copy_after:",
    "mov eax, 1",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    "boxon_vk_safe_copy_failed:",
    "xor eax, eax",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    ".globl boxon_vk_safe_put",
    ".globl boxon_vk_safe_put_at",
    ".globl boxon_vk_safe_put_after",
    ".globl boxon_vk_safe_put_failed",
    // rcx destination, rdx what was there, r8 what is to be there, r9 blocks
    // of eight dwords: stores the dwords in which the two differ, and no
    // other byte. eax: whether all could be stored.
    "boxon_vk_safe_put:",
    "test r9, r9",
    "jz 4f",
    "vpcmpeqd ymm3, ymm3, ymm3",
    "2:",
    "vmovdqu ymm1, ymmword ptr [r8]",
    "vpcmpeqd ymm2, ymm1, ymmword ptr [rdx]",
    "vmovmskps eax, ymm2",
    "cmp eax, 255",
    "je 3f",
    "vpxor ymm2, ymm2, ymm3",
    "boxon_vk_safe_put_at:",
    "vpmaskmovd ymmword ptr [rcx], ymm2, ymm1",
    "boxon_vk_safe_put_after:",
    "nop",
    "3:",
    "add rcx, 32",
    "add rdx, 32",
    "add r8, 32",
    "dec r9",
    "jnz 2b",
    "vzeroupper",
    "4:",
    "mov eax, 1",
    "ret",
    "boxon_vk_safe_put_failed:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl boxon_vk_safe_merge",
    ".globl boxon_vk_safe_merge_at",
    ".globl boxon_vk_safe_merge_after",
    ".globl boxon_vk_safe_merge_failed",
    // rcx title memory, rdx what the card holds, r8 what it held when last
    // looked at, r9 blocks of 32 bytes, fifth where the two counts go. Where
    // a byte of the second differs from the third, it goes into title memory
    // (as whole dwords, and only dwords that then differ from what is there)
    // and into the third; each block of title memory is read just before it
    // is written. rax: the blocks left when a page of title memory could not
    // be read or written (0: all done). The counts: blocks in which the
    // second and third differed, dwords stored in title memory.
    "boxon_vk_safe_merge:",
    "xor r10d, r10d",
    "xor r11d, r11d",
    "test r9, r9",
    "jz 6f",
    "vpcmpeqd ymm5, ymm5, ymm5",
    "2:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [r8]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 5f",
    "boxon_vk_safe_merge_at:",
    "vmovdqu ymm2, ymmword ptr [rcx]",
    "vpblendvb ymm3, ymm0, ymm2, ymm1",
    "vpcmpeqd ymm4, ymm3, ymm2",
    "vmovmskps eax, ymm4",
    "xor eax, 255",
    "jz 4f",
    "cmp eax, 255",
    "je 3f",
    "vpxor ymm4, ymm4, ymm5",
    "vpmaskmovd ymmword ptr [rcx], ymm4, ymm3",
    "jmp 7f",
    "3:",
    "vmovdqu ymmword ptr [rcx], ymm3",
    "boxon_vk_safe_merge_after:",
    "7:",
    "popcnt eax, eax",
    "add r11, rax",
    "4:",
    "inc r10",
    "vmovdqu ymmword ptr [r8], ymm0",
    "5:",
    "add rcx, 32",
    "add rdx, 32",
    "add r8, 32",
    "dec r9",
    "jnz 2b",
    "6:",
    "boxon_vk_safe_merge_failed:",
    "vzeroupper",
    "mov rax, qword ptr [rsp + 40]",
    "mov qword ptr [rax], r10",
    "mov qword ptr [rax + 8], r11",
    "mov rax, r9",
    "ret",
    ".globl boxon_vk_safe_changed",
    ".globl boxon_vk_safe_changed_at",
    ".globl boxon_vk_safe_changed_after",
    ".globl boxon_vk_safe_changed_failed",
    // rcx title memory, rdx what was last seen there, r8 records of 32
    // bytes, r9 a bit per record (zeroed by the caller): each record of
    // title memory is read once; where it differs from the one last seen it
    // goes over that one, and then its bit is set. eax: whether all could
    // be read (where one could not, those before it are done).
    "boxon_vk_safe_changed:",
    "xor r10d, r10d",
    "test r8, r8",
    "jz 3f",
    "2:",
    "boxon_vk_safe_changed_at:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "boxon_vk_safe_changed_after:",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [rdx]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 4f",
    "cmp dword ptr [rdx], 0x45495676",
    "vmovdqu ymmword ptr [rdx], ymm0",
    "jne 5f",
    "and eax, 0x0fff",
    "cmp eax, 0x0fff",
    "je 4f",
    "5:",
    "bts qword ptr [r9], r10",
    "4:",
    "add rcx, 32",
    "add rdx, 32",
    "inc r10",
    "cmp r10, r8",
    "jb 2b",
    "3:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    "boxon_vk_safe_changed_failed:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
);

unsafe extern "system" {
    fn boxon_vk_safe_copy(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn boxon_vk_safe_copy_at();
    fn boxon_vk_safe_copy_after();
    fn boxon_vk_safe_copy_failed();
    fn boxon_vk_safe_put_at();
    fn boxon_vk_safe_put_after();
    fn boxon_vk_safe_put_failed();
    fn boxon_vk_safe_merge_at();
    fn boxon_vk_safe_merge_after();
    fn boxon_vk_safe_merge_failed();
    fn boxon_vk_safe_changed(title: *const u8, seen: *mut u8, records: usize, bits: *mut u64) -> u32;
    fn boxon_vk_safe_changed_at();
    fn boxon_vk_safe_changed_after();
    fn boxon_vk_safe_changed_failed();
}

/// The records of 32 bytes at `title` (`records` of them) that differ from
/// those in `seen`: each is read once, goes over the one in `seen`, and gets
/// its bit in `bits` (record n: bit n % 64 of word n / 64). False if a page
/// of title memory could not be read: then the records before it are done,
/// and the others are as they were.
///
/// # Safety
/// `seen` holds `records * 32` bytes of ours that nothing else reads or
/// writes meanwhile, and `bits` at least `records.div_ceil(64)` words, all
/// 0; `title` is as [`copy`]'s source. [`on`] must have been asked.
pub(crate) unsafe fn changed(title: *const u8, seen: *mut u8, records: usize, bits: &mut [u64]) -> bool {
    assert!(bits.len() >= records.div_ceil(64));
    // SAFETY: a fault reading title memory leaves through the failing exit
    // ([`failing_exit`]); the rest is the caller's.
    unsafe { boxon_vk_safe_changed(title, seen, records, bits.as_mut_ptr()) != 0 }
}





/// Whether copies are made here and not by the kernel.
/// Reads title memory at `src` into `dst`; false if a page of it is not readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let len = dst.len();
    if on() {
        // SAFETY: the destination is mapped writable memory of `len` bytes; a source page that
        // is not there fails the copy.
        return unsafe { copy(dst.as_mut_ptr(), src, len) };
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the kernel checks the
    // source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.as_mut_ptr().cast(), len, &mut done) != 0 }
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = boxon_core::env::enabled_unless_zero("BOXON_SAFE_COPY");
        if on {
            crate::watch::install();
        }
        on
    })
}

/// Copies `len` bytes. False if a page of the source cannot be read or one
/// of the destination cannot be written; then some of the bytes may have
/// been copied.
///
/// # Safety
/// Of the two ranges, what is not title memory must be valid, and no Rust
/// reference may cover the destination. [`on`] must have been asked.
pub(crate) unsafe fn copy(dst: *mut u8, src: *const u8, len: usize) -> bool {
    // SAFETY: a fault on either side leaves through the failing exit
    // ([`failing_exit`]); the rest is the caller's.
    unsafe { boxon_vk_safe_copy(dst, src, len) != 0 }
}

/// For the fault handler: where a fault at instruction `at` is to go on, if
/// it is [`copy`]'s.
pub(crate) fn failing_exit(at: usize) -> Option<usize> {
    let (from, to) = (boxon_vk_safe_copy_at as *const () as usize, boxon_vk_safe_copy_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(boxon_vk_safe_copy_failed as *const () as usize);
    }
    let (from, to) = (boxon_vk_safe_put_at as *const () as usize, boxon_vk_safe_put_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(boxon_vk_safe_put_failed as *const () as usize);
    }
    let (from, to) = (boxon_vk_safe_changed_at as *const () as usize, boxon_vk_safe_changed_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(boxon_vk_safe_changed_failed as *const () as usize);
    }
    let (from, to) = (boxon_vk_safe_merge_at as *const () as usize, boxon_vk_safe_merge_after as *const () as usize);
    (from..to).contains(&at).then_some(boxon_vk_safe_merge_failed as *const () as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };

    struct Pages(*mut u8, usize);

    impl Pages {
        fn new(len: usize) -> Pages {
            // SAFETY: plain allocation.
            let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            assert!(!at.is_null());
            Pages(at.cast(), len)
        }
        fn fill(&self) {
            for i in 0..self.1 {
                // SAFETY: inside the allocation.
                unsafe { self.0.add(i).write((i * 31 + 7) as u8) };
            }
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: our allocation.
            unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn copies_every_length_and_alignment() {
        assert!(on());
        let (a, b) = (Pages::new(1 << 16), Pages::new(1 << 16));
        a.fill();
        for len in [0usize, 1, 3, 4, 8, 31, 64, 255, 4095, 4096, 4097, 60_000] {
            for (da, sa) in [(0usize, 0usize), (1, 0), (0, 3), (5, 2)] {
                // SAFETY: inside the two allocations.
                unsafe {
                    std::ptr::write_bytes(b.0, 0xEE, b.1);
                    assert!(copy(b.0.add(da), a.0.add(sa), len));
                    let (to, from) = (std::slice::from_raw_parts(b.0, b.1), std::slice::from_raw_parts(a.0, a.1));
                    assert_eq!(to[da..da + len], from[sa..sa + len]);
                    assert!(to[..da].iter().chain(&to[da + len..]).all(|&x| x == 0xEE));
                }
            }
        }
    }

    /// The records that differ get their bits and go over those last seen;
    /// a page that is not there fails, with the records before it done.
    #[test]
    fn changed_records_are_found_and_taken() {
        assert!(on());
        let pages = Pages::new(3 << 12);
        pages.fill();
        let records: usize = (3 << 12) / 32;
        // SAFETY: inside the allocation.
        let title = unsafe { std::slice::from_raw_parts(pages.0, pages.1) }.to_vec();
        let mut seen = title.clone();
        let mut differ = Vec::new();
        for n in [0usize, 1, 63, 64, 65, 200, 383] {
            seen[n * 32 + n % 32] ^= 0x11;
            differ.push(n);
        }
        let mut bits = vec![0u64; records.div_ceil(64)];
        // SAFETY: inside the allocation; `seen` and `bits` are ours.
        assert!(unsafe { changed(pages.0, seen.as_mut_ptr(), records, &mut bits) });
        let found: Vec<usize> = (0..records).filter(|n| bits[n / 64] >> (n % 64) & 1 != 0).collect();
        assert_eq!(found, differ);
        assert_eq!(seen, title);
        bits.fill(0);
        // SAFETY: as above.
        assert!(unsafe { changed(pages.0, seen.as_mut_ptr(), records, &mut bits) });
        assert!(bits.iter().all(|&b| b == 0));
        // The second page is not there: records 0 and 200 (on the third) differ.
        for n in [0usize, 200] {
            seen[n * 32] ^= 0x22;
        }
        // SAFETY: a page of our allocation.
        unsafe { VirtualFree(pages.0.add(4096).cast(), 4096, MEM_DECOMMIT) };
        let mut bits = vec![0u64; records.div_ceil(64)];
        // SAFETY: as above; the page that is not there fails the call.
        assert!(!unsafe { changed(pages.0, seen.as_mut_ptr(), records, &mut bits) });
        let found: Vec<usize> = (0..records).filter(|n| bits[n / 64] >> (n % 64) & 1 != 0).collect();
        assert_eq!(found, [0]);
        assert_eq!(seen[..32], title[..32]);
        assert_ne!(seen[200 * 32..201 * 32], title[200 * 32..201 * 32]);
    }

    #[test]
    fn changed_ignores_tail_bytes_when_view_key_matches() {
        assert!(on());
        let pages = Pages::new(1 << 12);
        let records = 4usize;
        let tag = crate::descriptor::VIEW_TAG.to_le_bytes();
        // SAFETY: within our page allocation.
        let title_slice = unsafe { std::slice::from_raw_parts_mut(pages.0, pages.1) };
        title_slice[0..4].copy_from_slice(&tag);
        title_slice[4..8].copy_from_slice(&11u32.to_le_bytes());
        title_slice[8..12].copy_from_slice(&2u32.to_le_bytes());
        let mut seen = title_slice[..records * 32].to_vec();

        // Tail byte change (12..32) on VIEW_TAG slot 0 updates `seen` without setting its bit.
        title_slice[20] = 0x5A;
        let mut bits = vec![0u64; 1];
        // SAFETY: within allocation.
        assert!(unsafe { changed(pages.0, seen.as_mut_ptr(), records, &mut bits) });
        assert_eq!(bits[0], 0);
        assert_eq!(seen[20], 0x5A);

        // Changing byte 8 (generation) on slot 0 sets bit 0.
        title_slice[8] ^= 1;
        assert!(unsafe { changed(pages.0, seen.as_mut_ptr(), records, &mut bits) });
        assert_eq!(bits[0], 1);
    }







    /// Missing, forbidden and read-only pages: the copy fails, at any byte,
    /// and the process goes on.
    #[test]
    fn faults_are_failures() {
        assert!(on());
        let (a, b) = (Pages::new(3 << 12), Pages::new(3 << 12));
        a.fill();
        let mut old = 0;
        // SAFETY: pages of our allocations.
        unsafe {
            assert!(copy(b.0, a.0, b.1));
            VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old);
            assert!(!copy(b.0, a.0, b.1));
            assert!(copy(b.0, a.0, 4096));
            assert!(!copy(b.0, a.0.add(8191), 1));
            assert!(copy(b.0, a.0.add(8192), 4096));
            VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
            VirtualFree(a.0.add(8192).cast(), 4096, MEM_DECOMMIT);
            assert!(!copy(b.0, a.0, b.1));
            VirtualProtect(b.0.add(4096).cast(), 4096, PAGE_READONLY, &mut old);
            assert!(!copy(b.0, a.0, 8192));
            assert!(!copy(std::ptr::without_provenance_mut(0x10), a.0, 4));
            assert!(!copy(b.0, std::ptr::without_provenance(usize::MAX - 7), 4));
            VirtualProtect(b.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
        }
        // Many faults, on several threads at once.
        let at = a.0 as usize;
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(move || {
                    let mut to = [0u8; 64];
                    for _ in 0..500 {
                        // SAFETY: a decommitted page and our own buffer.
                        assert!(!unsafe { copy(to.as_mut_ptr(), (at + 8192) as *const u8, 64) });
                    }
                });
            }
        });
    }
}
