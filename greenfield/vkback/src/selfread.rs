//! The renderer's reads of this process's own memory (title memory): `read_self` and `peek_small`
//! (moved from live.rs).

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

/// umem, for the reads' placement check ([`read_self`]).
pub(crate) static UMEM: std::sync::OnceLock<Arc<umem::Memory>> = std::sync::OnceLock::new();

/// Reads `out.len()` bytes at `addr` of this process; false when any of it is not mapped, or is
/// VRAM / write-combined GTT (umem's checked entry point: counted and warned, never read).
pub fn read_self(addr: u64, out: &mut [u8]) -> bool {
    if addr == 0 || out.is_empty() {
        return out.is_empty();
    }
    if UMEM.get().is_some_and(|m| !m.cpu_read_ok(addr as usize, out.len() as u64, "vkback live read_self")) {
        return false;
    }
    #[cfg(unix)]
    {
        let local = libc::iovec { iov_base: out.as_mut_ptr().cast(), iov_len: out.len() };
        let remote = libc::iovec { iov_base: addr as *mut libc::c_void, iov_len: out.len() };
        let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
        n == out.len() as isize
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut n = 0usize;
        unsafe {
            ReadProcessMemory(GetCurrentProcess(), addr as *const std::ffi::c_void, out.as_mut_ptr().cast(), out.len(), &mut n) != 0
                && n == out.len()
        }
    }
}

/// Reads a few bytes (a label, a fence value) at `addr` of this process, umem's mappings included:
/// through a pipe, whose write copies from our own address space with the kernel's fault-safe
/// copy (EFAULT, never a signal) and, unlike `process_vm_readv`, works on umem's PFN mappings. For
/// small reads only: from VRAM it is slow per byte, which does not matter for 8.
pub fn peek_small(addr: u64, out: &mut [u8]) -> bool {
    peek_small_inner(addr, out) || peek_backing(addr, out)
}

/// Reads through umem's backing ([`peek_small`] after the plain read failed): a GPU-only view (umem
/// `pool_view_gpu_only`, the title's 0x800 view spaces) has no CPU mapping, yet the GPU writes values
/// there that vkback waits on. Counted ([`backing_reads`]).
fn peek_backing(addr: u64, out: &mut [u8]) -> bool {
    let ok = UMEM.get().is_some_and(|m| m.read_backing(addr as usize, out).is_ok());
    if ok {
        BACKING_READS.fetch_add(1, Relaxed);
    }
    ok
}

static BACKING_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Small reads served from umem's backing so far ([`peek_backing`]).
pub fn backing_reads() -> u64 {
    BACKING_READS.load(Relaxed)
}

fn peek_small_inner(addr: u64, out: &mut [u8]) -> bool {
    static PIPE: Mutex<Option<Peeker>> = Mutex::new(None);
    let mut p = umem::lockwait::lock(&PIPE).unwrap_or_else(|e| e.into_inner());
    if p.is_none() {
        *p = Peeker::new();
    }
    p.as_ref().is_some_and(|p| p.peek(addr, out))
}

/// A pipe for fault-safe reads of this process's memory ([`peek_small`] has one behind a lock; a
/// diagnostic thread that reads a lot takes its own, so it never holds the renderer's up).
#[cfg(unix)]
pub(crate) struct Peeker {
    r: i32,
    w: i32,
}

#[cfg(windows)]
pub(crate) struct Peeker;

#[cfg(unix)]
impl Peeker {
    pub(crate) fn new() -> Option<Peeker> {
        let mut fds = [0i32; 2];
        // SAFETY: `fds` takes the two descriptors.
        (unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_NONBLOCK | libc::O_CLOEXEC) } == 0).then_some(Peeker { r: fds[0], w: fds[1] })
    }

    /// Reads `out.len()` bytes (at most 32 KiB) at `addr`; false when any of it is not mapped.
    pub(crate) fn peek(&self, addr: u64, out: &mut [u8]) -> bool {
        if addr == 0 || out.is_empty() || out.len() > 32768 {
            return false;
        }
        let (r, w) = (self.r, self.w);
        let n = out.len();
        // INVARIANT (#237): a short write is not "unmapped". The pipe holds less than `n` whenever the
        // host hands out small pipes (the kernel gives two-page pipes once the user's pipe pages pass
        // `fs.pipe-user-pages-soft`, and refuses `F_SETPIPE_SZ` then), so write what fits, take it out
        // again and go on; only an error from the kernel's fault-safe copy says the range is not mapped.
        // Whatever goes into the pipe leaves it on every path, or it stays there for good and, once the
        // pipe is full, every later peek fails (gi-chain run t1: after two such ranges every read of the
        // run was "unreadable").
        let mut sent = 0usize;
        let mut got = 0usize;
        loop {
            let before = (sent, got);
            if sent < n {
                // SAFETY: the kernel copies from our address space with its fault-safe copy (EFAULT, never a signal).
                let wrote = unsafe { libc::write(w, (addr + sent as u64) as *const libc::c_void, n - sent) };
                if wrote > 0 {
                    sent += wrote as usize;
                } else if std::io::Error::last_os_error().raw_os_error() != Some(libc::EAGAIN) {
                    break;
                }
            }
            while got < n {
                // SAFETY: `out` holds `n - got` more bytes.
                let read = unsafe { libc::read(r, out[got..].as_mut_ptr().cast(), n - got) };
                if read <= 0 {
                    break;
                }
                got += read as usize;
            }
            if got == n {
                return true;
            }
            if sent == n || (sent, got) == before {
                break;
            }
        }
        // The range is not mapped, or the pipe stopped giving back what went in: leave nothing behind.
        while got < n {
            // SAFETY: `out` holds `n - got` more bytes.
            let read = unsafe { libc::read(r, out[got..].as_mut_ptr().cast(), n - got) };
            if read <= 0 {
                break;
            }
            got += read as usize;
        }
        false
    }
}

#[cfg(unix)]
impl Drop for Peeker {
    fn drop(&mut self) {
        // SAFETY: the descriptors are this pipe's own.
        unsafe {
            libc::close(self.r);
            libc::close(self.w);
        }
    }
}

#[cfg(windows)]
impl Peeker {
    pub(crate) fn new() -> Option<Peeker> {
        Some(Peeker)
    }

    /// Reads `out.len()` bytes (at most 32 KiB) at `addr`; false when any of it is not mapped.
    pub(crate) fn peek(&self, addr: u64, out: &mut [u8]) -> bool {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        if addr == 0 || out.is_empty() || out.len() > 32768 {
            return false;
        }
        let mut n = 0usize;
        unsafe {
            ReadProcessMemory(GetCurrentProcess(), addr as *const std::ffi::c_void, out.as_mut_ptr().cast(), out.len(), &mut n) != 0
                && n == out.len()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::peek_small;

    /// Wait-audit (C2): a GPU wait value in a GPU-only view (nothing mapped for the CPU there) is read through
    /// umem's backing, with its real value, not taken as unreadable ("met"). Needs the GPU (umem's device):
    /// `cargo test -p vkback --lib -- --ignored gpu_only`.
    #[test]
    #[ignore = "needs the GPU (umem device)"]
    fn gpu_only_wait_value_is_read_through_umem() {
        let cfg = umem::Config { chunk_size: 16 << 20, ..Default::default() };
        let mem = std::sync::Arc::new(umem::Memory::new(cfg).expect("umem"));
        let w = umem::reserve(Some(0x2a00_0000_0000), 256 << 20).expect("reserve");
        let pool = mem.create_pool(umem::Kind::GttCached, 64 << 20, 4 << 20).unwrap();
        let (cpu, gpu) = (w, w + (128 << 20));
        mem.pool_view(pool, 0, 64 << 10, cpu).unwrap();
        mem.pool_view_gpu_only(pool, 0, 64 << 10, gpu, None).unwrap();
        // The value as the GPU (or another view) left it in the page.
        unsafe { ((cpu + 256) as *mut u64).write_volatile(0x0123_4567_89ab_cdef) };
        let _ = super::UMEM.set(mem.clone());
        let mut raw = [0u8; 8];
        assert!(peek_small((gpu + 256) as u64, &mut raw), "a GPU-only wait value must be readable");
        assert_eq!(u64::from_le_bytes(raw), 0x0123_4567_89ab_cdef);
        assert!(super::backing_reads() >= 1);
        // Nothing of umem's there: still unreadable (the caller's rule-32 path).
        assert!(!peek_small((gpu + (64 << 10)) as u64, &mut raw));
        mem.unview(gpu, 64 << 10).unwrap();
        mem.unview(cpu, 64 << 10).unwrap();
        mem.destroy_pool(pool).unwrap();
    }

    /// A range readable only at its start is written into the pipe in part; those bytes must not
    /// stay there (they filled the pipe, and every later peek of the run failed).
    #[test]
    fn a_peek_that_ends_in_unmapped_memory_leaves_the_pipe_empty() {
        const PAGE: usize = 4096;
        #[cfg(unix)]
        {
            // SAFETY: an anonymous mapping of our own, its second half made unreadable.
            let at = unsafe { libc::mmap(std::ptr::null_mut(), 16 * PAGE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
            assert_ne!(at, libc::MAP_FAILED);
            unsafe {
                std::ptr::write_bytes(at.cast::<u8>(), 0x5a, 8 * PAGE);
                // INVARIANT (#237): PROT_NONE, not munmap. An unmapped hole can be mapped again by
                // another test thread, so the second half turns readable and the first peek passes.
                assert_eq!(libc::mprotect(at.cast::<u8>().add(8 * PAGE).cast(), 8 * PAGE, libc::PROT_NONE), 0);
            }
            let mut out = vec![0u8; 8 * PAGE];
            // 7 readable pages, then nothing: more than a pipe holds over the 40 tries if they stayed in it.
            for _ in 0..40 {
                assert!(!peek_small(at as u64 + PAGE as u64, &mut out));
            }
            assert!(peek_small(at as u64, &mut out));
            assert!(out.iter().all(|b| *b == 0x5a));
            unsafe { libc::munmap(at, 16 * PAGE) };
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
            let at = unsafe { VirtualAlloc(std::ptr::null(), 16 * PAGE, MEM_RESERVE, PAGE_NOACCESS) };
            assert!(!at.is_null());
            let committed = unsafe { VirtualAlloc(at, 8 * PAGE, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed, at);
            unsafe { std::ptr::write_bytes(at.cast::<u8>(), 0x5a, 8 * PAGE) };
            let mut out = vec![0u8; 8 * PAGE];
            for _ in 0..40 {
                assert!(!peek_small(at as u64 + PAGE as u64, &mut out));
            }
            assert!(peek_small(at as u64, &mut out));
            assert!(out.iter().all(|b| *b == 0x5a));
            unsafe { VirtualFree(at, 0, MEM_RELEASE) };
        }
    }

    /// INVARIANT (#237): a peek larger than the pipe reads the whole range. The kernel hands out
    /// two-page pipes once the user's pipe pages pass `fs.pipe-user-pages-soft` and refuses
    /// `F_SETPIPE_SZ` then, so the write comes back short and must not be taken for "unmapped".
    /// Unix only: the Windows `Peeker` reads with `ReadProcessMemory` and has no pipe.
    #[cfg(unix)]
    #[test]
    fn a_peek_larger_than_the_pipe_reads_the_whole_range() {
        const PAGE: usize = 4096;
        let peeker = super::Peeker::new().expect("pipe");
        // One page, so every host takes the short-write path.
        assert!(unsafe { libc::fcntl(peeker.w, libc::F_SETPIPE_SZ, PAGE as libc::c_int) } > 0, "shrink the pipe");
        // SAFETY: an anonymous mapping of our own.
        let at = unsafe { libc::mmap(std::ptr::null_mut(), 8 * PAGE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        assert_ne!(at, libc::MAP_FAILED);
        unsafe { std::ptr::write_bytes(at.cast::<u8>(), 0x5a, 8 * PAGE) };
        let mut out = vec![0u8; 8 * PAGE];
        assert!(peeker.peek(at as u64, &mut out), "a peek larger than the pipe reads the whole range");
        assert!(out.iter().all(|b| *b == 0x5a));
        // The pipe is empty again, so the next peek reads the same bytes.
        assert!(peeker.peek(at as u64, &mut out));
        assert!(out.iter().all(|b| *b == 0x5a));
        unsafe { libc::munmap(at, 8 * PAGE) };
    }
}
