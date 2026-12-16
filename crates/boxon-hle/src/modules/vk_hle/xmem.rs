//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
//!
//! Use is accounted for the title alone ([`super::budget`], #223): every guest
//! allocation, commit, decommit, release and free below keeps the two
//! bandwidth-class counters `XMemGetWorkingSetStatistics` reports, and the
//! host process's own memory never enters them.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_PRIVATE,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualProtect, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{K32GetPerformanceInfo, PERFORMANCE_INFORMATION};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use super::budget::{self, Class};
use super::physlock::{self, Role, Timed, Tracked};
use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// `XMEM_2MB_ALIGN`: a 2 MiB-aligned address, whatever the page size.
const ALIGN_2M: u64 = 0x40;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;
/// The console's GPU access bits of a protection (0x800 to 0x40000): memory the GPU reaches.
const GPU_ACCESS_BITS: u32 = 0x7_f800;
/// Title addresses the GPU reaches lie below `1 << TITLE_TOP_BITS`: umem's title window, which
/// shaders read by address (`boxon_vkshader::emit::TITLE_ADDRESS_BITS`, the one definition).
/// Title memory above it is read as 0 by shaders that reach it by address; placed there it lost
/// vehicle panels and faces (#218, when the D3D12 path's directory ended there).
const TITLE_TOP_BITS: u32 = boxon_gpu_vk::TITLE_ADDRESS_BITS;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    // Below the title window's end: the title's pools fit there many times
    // over, and shaders read nothing above it.
    (1 << 32, (1 << bits.min(TITLE_TOP_BITS as u64)) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    // What the title asked, before the host-side changes below: only a commit the title
    // asked for is use (#223; `commit_whole` commits more on the host).
    let guest_kind = kind;
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M || flags & ALIGN_2M != 0 {
            2 * MIB
        } else {
            0
        },
    };
    let asked = protect;
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    // Where a title-given base lies (counted below, `memoutside`; flatva's open question).
    let given = (!base.is_null()).then(|| super::memoutside::class_of(base as usize));
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            if given.is_some() {
                super::memoutside::base_given(3, size, false);
            }
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`boxon_gpu_vk`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // A reservation committed whole at once ([`commit_whole`]), so that
    // the card can use any part of it in place (and umem can put one
    // buffer object under all of it).
    let whole = constrained && kind & MEM_RESERVE_PLACEHOLDER == 0 && kind & MEM_COMMIT == 0 && commit_whole();
    if whole {
        kind |= MEM_COMMIT;
        protect = PAGE_READWRITE;
    }
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                &mut parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    };
    if let Some(class) = given {
        super::memoutside::base_given(if at.is_null() { 4 } else { class }, size, kind & MEM_COMMIT != 0);
    }
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        if kind & MEM_COMMIT != 0 {
            commit_refused(size, "virtual memory", error);
        } else {
            tracing::warn!(
                size,
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                %error,
                "XMemVirtualAlloc refused"
            );
        }
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    // `BOXON_UMEM`: a buffer object of GPU memory under what Wine committed (every
    // reservation is committed whole then, `commit_whole`).
    if !at.is_null() && !placeholder && constrained && kind & MEM_COMMIT != 0 {
        super::umem::commit_range(asked, protect, false, at as usize, size);
    }
    if whole && !at.is_null() {
        committed_whole().insert(at as usize, size);
    }
    if !at.is_null() && !placeholder {
        boxon_gpu_vk::title_memory_allocated(at as usize, size);
    } else if !at.is_null() {
        // Pages come to be there only by views the runtime maps (`BOXON_HOLES_TOLD`).
        boxon_gpu_vk::title_placeholder_reserved(at as usize, size);
    }
    if whole && !at.is_null() {
        committed_whole().insert(at as usize, size);
    }
    // (the title asks for its 32-bit heap with kind 0x42000,
    // without the 64 KiB page bits: not `placeholder` above, though the host
    // makes a placeholder of it all the same.)
    if !at.is_null() && constrained && kind & MEM_COMMIT == 0 && flags & ADDRESS_32BIT != 0 {
        LOW_RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).push((at as usize, size));
    }
    note_protection(asked, kind, flags, at as usize, size);
    if !at.is_null() {
        let ledger = budget::global();
        if guest_kind & MEM_RESERVE != 0 {
            ledger.reserve(at as usize, size);
        }
        // INVARIANT (#223): a placeholder reservation commits nothing (its pages come
        // from `XMemAllocatePhysicalPages`, counted there); GPU-reachable memory is the
        // fast class on Series X (`budget::class_for`).
        if guest_kind & MEM_COMMIT != 0 && !placeholder {
            let class = budget::class_for(boxon_gpu_vk::console::current(), asked & GPU_ACCESS_BITS != 0);
            ledger.commit(at as usize, size, class);
        }
    }
    if !at.is_null() && constrained && kind & MEM_COMMIT == 0 {
        super::viewspace::reserved(at as usize, size, asked);
    }
    at
}

/// `BOXON_INPLACE_COMMIT=1`, under Wine: a reservation of the title's
/// (not of 64 KiB pages) is committed whole and read-write at once, and a
/// decommit of the title's inside it zeroes the pages instead
/// ([`title_virtual_free`]). The host's import of memory into the card
/// (`boxon_gpu_vk::inplace`, `BOXON_INPLACE`) takes only memory that is
/// one read-write host mapping and stays so: title memory outside buffers
/// that reaches across what the title committed piecewise (e.g. 1.4 GB of
/// 3.6 GB in streaming scenes) can then be in place too, and a decommit never
/// changes a page under a heap. Under Wine a commit costs nothing until the
/// page is touched; what the title commits later is committed already and
/// reads zeros, as it would. Off by default.
///
/// shortcut: the title's later commits with a protection other than
/// read-write still change it (and split the host mapping: such memory is
/// not put in place).
fn commit_whole() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        super::umem::enabled() || (on_wine() && boxon_core::env::flag("BOXON_INPLACE_COMMIT"))
    });
    *ON
}

/// The reservations [`commit_whole`] committed: base, bytes.
fn committed_whole() -> MutexGuard<'static, BTreeMap<usize, usize>> {
    static WHOLE: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
    WHOLE.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the title asks its memory to be (the console's protection, with the
/// bits that say how each processor reaches it: 0x200 uncached, 0x400
/// write-combined, 0x800 and on the GPU's): said for the 1st, 2nd, 4th.. time of
/// each, with how much so far. (For placing it: memory the CPU reaches
/// uncached or write-combined is memory it does not read.)
fn note_protection(protect: u32, kind: u32, flags: u64, at: usize, size: usize) {
    type Seen = std::collections::HashMap<(u32, u32, u64), (u64, usize)>;
    static SEEN: std::sync::Mutex<Option<Seen>> = std::sync::Mutex::new(None);
    let (n, bytes) = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let e = seen.get_or_insert_with(Default::default).entry((protect, kind, flags)).or_default();
        *e = (e.0 + 1, e.1 + size);
        *e
    };
    if n.is_power_of_two() {
        tracing::info!(
            "title memory asked for as protection {protect:#x}, kind {kind:#x}, flags {flags:#x}: {n} times, {} MB, last {at:#x}+{size:#x}",
            bytes >> 20
        );
    }
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        // A GPU-only pool view has no host mapping, only Wine's placeholder ([`gpu_only_space`]): told as
        // the committed read-write region it was while every view was CPU-mapped (`show_pool`), so the
        // title's queries (its BVH builder asks for graphics memory) see committed memory as expected.
        let at = address as usize;
        if gpu_only_space(at, 1) {
            let physical = physical_timed(Role::Other);
            let view = physical.views.range(..=at).next_back().filter(|(b, (size, s))| at < *b + size && s.section.pool.is_some());
            if let Some((&b, &(size, _))) = view {
                let page = at / PAGE * PAGE;
                info.host.BaseAddress = page as *mut c_void;
                info.host.AllocationBase = b as *mut c_void;
                info.host.AllocationProtect = PAGE_READWRITE;
                info.host.RegionSize = b + size - page;
                info.host.State = MEM_COMMIT;
                info.host.Protect = PAGE_READWRITE;
                info.host.Type = MEM_PRIVATE;
            }
        }
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header, just below the pointer handed out: the size the title asked for, and the
/// pointer's offset in the host block with the alignment's log2 above bit [`ALIGN_LOG2_AT`]
/// (the host block is `size + alignment` bytes: [`block_size`]). INVARIANT (#223): the title's
/// size, not the host block's, is in the header so a free uncounts exactly what the
/// allocation counted (`budget::Budget::sub`).
const HEADER: usize = 2 * size_of::<usize>();
/// The alignment the host heap gives without padding of its own.
const HEAP_ALIGN: usize = 16;
/// Where the alignment's log2 sits in the header's second word.
const ALIGN_LOG2_AT: u32 = 56;

/// The host block's size for a title's `size` at `align` (see [`layout`]).
fn block_size(size: usize, align: usize) -> usize {
    size + align
}

/// The alignment `attributes` ask for (at least 16, which leaves room for
/// the header), and the host block for `size` bytes at it: room for the
/// header and the alignment, at the host heap's own alignment. (A layout
/// at the asked alignment pays it twice: the host allocator pads an
/// over-aligned block by the alignment again, so a 64 KiB-aligned block
/// cost 192 KiB.)
fn layout(size: usize, attributes: u64) -> Option<(usize, Layout)> {
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    // From a 16-aligned block, the header and the step up to `align` take
    // at most `align` bytes (`HEADER` is 16).
    let layout = Layout::from_size_align(size.checked_add(align)?, HEAP_ALIGN).ok()?;
    debug_assert_eq!(layout.size(), block_size(size, align));
    Some((align, layout))
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// What the title asks of [`XMemAllocDefault`] (the count that justified porting fork 2c3d96931: the
/// title allocates memory types 1, 3 and 7, ~96 MB in the prison, through it): each distinct (memory type, page size, alignment, 32-bit) of
/// [`XMemAllocDefault`]'s calls, logged when first seen and at every power-of-two count with its
/// byte total. Field positions as fork 2c3d96931 decodes `XALLOC_ATTRIBUTES` (memory type 4 bits
/// at 29, page size 2 bits at 14), alignment as [`layout`] reads it (5 bits at 24).
fn count_default_alloc(size: usize, attributes: u64) {
    type SeenKey = (u64, u64, u64, bool);
    static SEEN: LazyLock<Mutex<std::collections::HashMap<SeenKey, (u64, u64)>>> = LazyLock::new(Default::default);
    let key = (attributes >> 29 & 0xf, attributes >> 14 & 3, attributes >> ALIGNMENT_SHIFT & 0x1f, attributes & ALLOC_32BIT != 0);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let e = seen.entry(key).or_default();
    e.0 += 1;
    e.1 += size as u64;
    if e.0.is_power_of_two() {
        tracing::info!(memtype = key.0, page_size = key.1, align_log2 = key.2, addr32 = key.3, calls = e.0, bytes = e.1, attributes = format_args!("{attributes:#x}"), "XMemAllocDefault: memory type seen");
    }
}

/// `XALLOC_ATTRIBUTES.MemoryType` (4 bits at 29): 0 is
/// `XALLOC_MEMTYPE_HEAP_CACHEABLE`, every other type graphics or physical
/// memory.
const MEMORY_TYPE_SHIFT: u64 = 29;
/// `XALLOC_ATTRIBUTES.PageSize` (2 bits at 14): `XALLOC_PAGESIZE_2MB`.
const PAGE_SIZE_SHIFT: u64 = 14;
const PAGE_SIZE_2MB: u64 = 2;

/// The console protection [`XMemVirtualAlloc`] gets for an `XALLOC_MEMTYPE`: GPU memory
/// (0x2000) for every graphics and physical type, so umem backs it and vkback reads it in place
/// (memtimeline 2026-11-29: with plain PAGE_READWRITE, 6430dcaa7's blocks were CPU memory to umem,
/// and vkback staged the uploads from them and landed readbacks and query results into them by
/// the CPU: t2-prison, blocks 0x2680000, 0x58920000, 0x593b0000). Write-combined types add 0x400
/// (umem places them like the title's own 0x2404 heaps), the others are GPU-cached 0x2004.
/// Type 0 (heap, cacheable) stays CPU memory.
///
/// Proven (`#310`, T2): `memtype=7` holds the title's audio DSP (`chad.dll`)
/// pools (`base`, per-block `input`/`output`, and convolution IRs) and is
/// heavily CPU-read on the title's audio thread, so placing it in
/// `WRITE_COMBINE` (`0x2404` -> `umem::Kind::Vram`) stalls audio behind slow
/// uncached PCIe BAR reads (`251-311 us` per 4 KiB block, `30-800 ms` per IR);
/// `0x2004` (`Kind::GttCached`) keeps full GPU visibility and coherency while
/// restoring cached CPU reads.
///
/// Other types follow the GDK `XALLOC_MEMTYPE` order (not all proven):
/// 1 heap write-combined, 2 graphics cacheable, 3 graphics write-combined, 4 graphics
/// write-combined GPU read-only, 5 graphics cacheable non-coherent GPU read-only, 6 physical
/// cacheable, 7 audio/CPU-read DSP cacheable (`0x2004`), 8 physical write-combined GPU read-only,
/// 9 physical uncached, 10 graphics uncached. A wrong entry changes where umem places the block
/// (speed), not what either processor reads: every umem kind is coherent for the CPU and the GPU.
fn memory_type_protection(memory_type: u64) -> u32 {
    const GPU_CACHED: u32 = 0x2000;
    const WRITE_COMBINE: u32 = 0x400;
    // INVARIANT (#310): XALLOC_MEMTYPE 7 holds CPU-read audio DSP buffers
    // (`XDspConnectWithMaximumStreamLimit` base, per-block input/output, and
    // convolution IRs). Placing it in `WRITE_COMBINE` (`0x2404` -> `umem::Kind::Vram`)
    // makes every 4 KiB `XDspSubmitCommand` input read cost 251-311 us (max 4.56 ms)
    // and every IR copy cost 30-800 ms, stalling 9-16 concurrent streams past the
    // 10 ms WASAPI period (3-10/s 480-frame dropouts). `0x2004` (`Kind::GttCached`)
    // keeps full GPU visibility and coherency in `umem`'s sparse title window while
    // restoring cached CPU reads and freeing ~30 MiB of VRAM. Asserted by
    // `tests::memtype_7_audio_dsp_memory_is_cpu_cached_gpu_memory_310`.
    match memory_type {
        0 => PAGE_READWRITE,
        1 | 3 | 4 | 8 => PAGE_READWRITE | GPU_CACHED | WRITE_COMBINE,
        _ => PAGE_READWRITE | GPU_CACHED,
    }
}

/// Blocks [`XMemAllocDefault`] took from [`XMemVirtualAlloc`], each a whole
/// reservation: [`XMemFreeDefault`] releases these and gives the others
/// back to the heap.
static VIRTUAL_BLOCKS: LazyLock<Mutex<std::collections::HashSet<usize>>> =
    LazyLock::new(Default::default);

fn virtual_blocks() -> MutexGuard<'static, std::collections::HashSet<usize>> {
    VIRTUAL_BLOCKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether [`XMemAllocDefault`] serves `attributes` from
/// [`XMemVirtualAlloc`]: graphics and physical memory types, and 32-bit
/// addresses; heap memory comes from the host heap.
fn virtual_block(attributes: u64) -> bool {
    attributes >> MEMORY_TYPE_SHIFT & 0xf != 0 || attributes & ALLOC_32BIT != 0
}

/// A block of graphics (or physical, or 32-bit) memory: committed through
/// [`XMemVirtualAlloc`], so the GPU side tracks it as title memory and
/// watches its writes, at the asked alignment (a reservation is aligned to
/// 64 KiB, or to 2 MiB for more; none above 512 KiB is named) and in
/// 2 MiB pages if asked.
// shortcut: of the memory types' cache attributes only "GPU memory, cached
// or write-combined" is applied ([`memory_type_protection`]); uncached, GPU
// read-only, non-coherent and executable are not.
fn virtual_alloc(size: usize, attributes: u64) -> *mut c_void {
    const ALLOCATION_GRANULARITY: usize = 64 << 10;
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f);
    if align > 2 * MIB {
        tracing::warn!(size, align, "XMemAllocDefault: an alignment past 2 MiB");
        return std::ptr::null_mut();
    }
    let mut flags = GRAPHICS;
    if attributes & ALLOC_32BIT != 0 {
        flags |= ADDRESS_32BIT;
    }
    if align > ALLOCATION_GRANULARITY {
        flags |= ALIGN_2M;
    }
    let mut kind = MEM_RESERVE | MEM_COMMIT;
    if attributes >> PAGE_SIZE_SHIFT & 3 == PAGE_SIZE_2MB {
        kind |= PAGES_2M;
    }
    let protect = memory_type_protection(attributes >> MEMORY_TYPE_SHIFT & 0xf);
    // GPU memory in whole 64 KiB pages (a reservation's granularity anyway): umem backs only
    // ranges of 64 KiB and up in whole 4 KiB pages (`umem::commit_range`).
    let size = if protect == PAGE_READWRITE { size.max(1) } else { size.max(1).next_multiple_of(ALLOCATION_GRANULARITY) };
    let at = XMemVirtualAlloc(std::ptr::null_mut(), size, kind, flags, protect);
    if !at.is_null() {
        virtual_blocks().insert(at as usize);
        super::memoutside::alloc_default(false, at as usize, size);
    }
    at
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    count_default_alloc(size, attributes);
    if virtual_block(attributes) {
        return virtual_alloc(size, attributes);
    }
    let Some((align, layout)) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap is not umem's, so the card never reads it in
    // place: vkback stages uploads from it and lands readbacks and query
    // results into it by the CPU (memtimeline t1-prison 2026-11-29, before
    // 6430dcaa7 took the graphics memory types off the heap: blocks up to
    // 0x43f10000, the "memory umem does not back" notes' addresses; under
    // Wine the heap lies below 4 GiB, not above 2^40 as written here before). Nothing seen builds ray-tracing structures in this memory or
    // binds a shader view over it (no "buffer view over memory umem does not
    // back" note in prison or boat). Sub-allocate from a umem reservation if
    // either changes.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        tracing::warn!(size, "XMemAllocDefault: the host heap is out of memory");
        return block.cast();
    }
    super::memoutside::alloc_default(true, block as usize, layout.size());
    let offset = (block as usize + HEADER).next_multiple_of(align) - block as usize;
    // SAFETY: the block holds the header, the step to the alignment (at
    // most `align` bytes together) and then `size` bytes.
    unsafe {
        let user = block.add(offset);
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([size, offset | (align.trailing_zeros() as usize) << ALIGN_LOG2_AT]);
        // The heap path is CPU memory: the standard class on every console.
        budget::global().add(Class::Standard, size);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned: a reservation it made is
/// released (whatever attributes come with it), anything else goes back to
/// the heap.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, _attributes: u64) {
    if address.is_null() {
        return;
    }
    if virtual_blocks().remove(&(address as usize)) {
        // What the GPU side noted of it goes first, as for the title's own.
        title_virtual_free(address, 0, MEM_RELEASE);
        return;
    }
    // SAFETY: the address came from `XMemAllocDefault`'s heap path: a
    // header-prefixed block.
    unsafe {
        let user = address.cast::<u8>();
        let [size, packed] = user.sub(HEADER).cast::<[usize; 2]>().read();
        let (offset, align) = (packed & ((1 << ALIGN_LOG2_AT) - 1), 1usize << (packed >> ALIGN_LOG2_AT));
        budget::global().sub(Class::Standard, size);
        dealloc(
            user.sub(offset),
            Layout::from_size_align_unchecked(block_size(size, align), HEAP_ALIGN),
        );
    }
}

/// Standard console memory profile has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

struct Section {
    handle: HANDLE,
    pages: usize,
    /// The bandwidth class its pages are counted in (`budget`, #223), fixed at allocation.
    class: Class,
    /// A view of the whole section, kept ([`Section::window`]); 0 if the
    /// host gave none.
    window: std::sync::OnceLock<usize>,
    /// A bit per page: committed, as far as [`Section::window`] asked.
    committed: Box<[std::sync::atomic::AtomicU64]>,
    /// `BOXON_UMEM_POOL=1`: the pages are umem's, from this pool offset
    /// (bytes) on; the section's own pages are never used.
    pool: Option<u64>,
    /// With `pool`: a bit per page, shown in the pool's window.
    windowed: Box<[std::sync::atomic::AtomicU64]>,
}

impl Section {
    /// Where bytes of `n` pages from page `index` on can be written,
    /// whether or not the pages are mapped anywhere, committed.
    ///
    /// Every DirectStorage write mapped a view of its pages, committed it,
    /// faulted each of its 4 KiB pages in and unmapped it again, all of it
    /// under the process's one address-space lock, with 24 workers, the
    /// title's own mapping calls (about 100,000 views of one page) and our
    /// guards asking for the same lock. One view of the section, kept,
    /// costs that once per page.
    /// `BOXON_SECTION_WINDOW=0`: a view for each write, as before.
    ///
    /// With `pool` (`BOXON_UMEM_POOL=1`): the pool's window instead
    /// ([`Section::pool_window`]).
    fn window(&self, index: usize, n: usize) -> Option<usize> {
        if self.pool.is_some() {
            return self.pool_window(index, n);
        }
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        static ON: LazyLock<bool> =
            LazyLock::new(|| boxon_core::env::enabled_unless_zero("BOXON_SECTION_WINDOW"));
        if !*ON || index + n > self.pages {
            return None;
        }
        let base = *self.window.get_or_init(|| {
            // SAFETY: the whole of a section we own.
            unsafe { MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, self.pages * PAGE) }.Value as usize
        });
        if base == 0 {
            return None;
        }
        let missing = |page: usize| self.committed[page / 64].load(Ordering::Acquire) >> (page % 64) & 1 == 0;
        let mut page = index;
        while page < index + n {
            if !missing(page) {
                page += 1;
                continue;
            }
            let run = (page..index + n).take_while(|&p| missing(p)).count();
            if run == 0 {
                continue; // another worker committed it meanwhile
            }
            if !commit(base + page * PAGE, run * PAGE) {
                return None;
            }
            for p in page..page + run {
                self.committed[p / 64].fetch_or(1 << (p % 64), Ordering::AcqRel);
            }
            page += run;
        }
        Some(base + index * PAGE)
    }

    /// With `pool`: where bytes of `n` pages from page `index` on can be
    /// written (the pool's window), whether or not they are mapped anywhere.
    fn pool_window(&self, index: usize, n: usize) -> Option<usize> {
        let pool = self.pool?;
        if index.checked_add(n).is_none_or(|end| end > self.pages) {
            return None;
        }
        let first = pool / PAGE as u64;
        let bit = |q: u64| {
            let p = (q - first) as usize;
            (&self.windowed[p / 64], 1u64 << (p % 64))
        };
        super::umem::pool_window(
            pool + (index * PAGE) as u64,
            n * PAGE,
            pool,
            self.pages * PAGE,
            |q| {
                let (word, bit) = bit(q);
                word.load(std::sync::atomic::Ordering::Acquire) & bit == 0
            },
            |q| {
                let (word, bit) = bit(q);
                word.fetch_or(bit, std::sync::atomic::Ordering::AcqRel);
            },
        )
    }
}

impl Section {
    /// Commits the pages from `index` on that a view at `base` shows, unless
    /// all of them are ([`lean`]): committed for one view is for all.
    fn commit_shown(&self, index: usize, base: usize, len: usize) -> bool {
        use std::sync::atomic::Ordering;
        let pages = index..(index + len / PAGE).min(self.pages);
        let bit = |p: usize| (&self.committed[p / 64], 1 << (p % 64));
        let done = || {
            pages.clone().all(|p| {
                let (word, bit) = bit(p);
                word.load(Ordering::Acquire) & bit != 0
            })
        };
        if lean() && done() {
            return true;
        }
        if !counted(Call::Commit, || commit(base, len)) {
            return false;
        }
        for p in pages {
            let (word, bit) = bit(p);
            word.fetch_or(bit, Ordering::AcqRel);
        }
        true
    }

    /// Marks the pages in `[index, index + len / PAGE)` as no longer fresh.
    ///
    /// INVARIANT (#245): `umem` pool views (`show_pool` / `map_runs`) do not call
    /// [`Self::commit_shown`], so they must still mark `committed` bits here to prevent
    /// [`arrange`] from treating already-mapped pool pages as fresh and swapping their slices.
    fn mark_committed(&self, index: usize, len: usize) {
        use std::sync::atomic::Ordering;
        let pages = index..(index + len / PAGE).min(self.pages);
        for p in pages {
            self.committed[p / 64].fetch_or(1 << (p % 64), Ordering::AcqRel);
        }
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        // No page is the title's or in a view of its any more: the pool's
        // pages go (and the window's views of them).
        if let Some(pool) = self.pool {
            super::umem::pool_free(pool, self.pages * PAGE);
        }
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if let Some(&base) = self.window.get()
            && base != 0
        {
            // SAFETY: our view; whoever writes through it holds the section.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: base as *mut c_void,
                })
            };
        }
        boxon_gpu_vk::title_memory_section_gone(self.handle as usize);
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.handle) };
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Default)]
struct Physical {
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Placeholders that are some view's own, left by its unmapping: address
    /// and length. The title may have joined one with others since.
    holes: HashMap<usize, usize>,
}

impl Physical {
    /// What the page at `at` shows.
    fn slice_at(&self, at: usize) -> Option<Slice> {
        self.views
            .range(..=at)
            .next_back()
            .filter(|(base, (size, _))| at < *base + size)
            .map(|(base, (_, s))| Slice {
                index: s.index + (at - base) / PAGE,
                section: s.section.clone(),
            })
    }
}

/// The title's pages by number.
struct Pages {
    next_page: usize,
    pages: HashMap<usize, Slice>,
}

/// The first page number given out; 0 stays unused.
const FIRST_PAGE: usize = 0x10_0000;
/// Numbers from here on do not survive the title's 21-bit `number >> 4`
/// ([`FRAMES`]).
const PAGE_LIMIT: usize = 1 << 25;

impl Pages {
    /// The first of `n` numbers, [`FRAMES`] apart, for new pages: after the
    /// last given while they fit the title's 21 bits (as before), then the
    /// lowest run of `n` freed ones. `None` if there is no such run.
    fn take(&mut self, n: usize) -> Option<usize> {
        let len = n.checked_mul(FRAMES)?;
        let end = self.next_page.checked_add(len);
        if let Some(end) = end.filter(|&end| end <= PAGE_LIMIT) {
            let first = self.next_page;
            self.next_page = end;
            return Some(first);
        }
        static REUSING: std::sync::Once = std::sync::Once::new();
        REUSING.call_once(|| {
            tracing::info!("page numbers reach the title's 21 bits: freed ones given again");
        });
        let mut used: Vec<usize> = self.pages.keys().copied().collect();
        used.sort_unstable();
        free_run(used, len)
    }
}

/// The lowest `start` from [`FIRST_PAGE`] where `len` (a multiple of
/// [`FRAMES`]) numbers up to [`PAGE_LIMIT`] are all outside `used`
/// (sorted).
fn free_run(used: impl IntoIterator<Item = usize>, len: usize) -> Option<usize> {
    let mut start = FIRST_PAGE;
    for at in used.into_iter().chain([PAGE_LIMIT]) {
        if at.checked_sub(start).is_some_and(|gap| gap >= len) {
            return Some(start);
        }
        start = start.max(at.checked_add(FRAMES)?);
    }
    None
}

/// Where the title sees its pages: [`Physical::views`] the other way.
/// Locked apart from them, and only for a moment ([`PAGES`]).
#[derive(Default)]
struct Shown {
    /// The addresses that show a page, by the page's section and index.
    /// Views of more than [`SHORT`] pages are in `long`.
    pages: HashMap<(usize, usize), Vec<usize>>,
    /// Address, bytes, section, first page.
    long: Vec<(usize, usize, usize, usize)>,
}

/// Pages of a view noted page by page in [`Shown::pages`].
const SHORT: usize = 64;

/// Taken after [`PHYSICAL`] where both are.
static SHOWN: LazyLock<RwLock<Shown>> = LazyLock::new(Default::default);

fn shown_mut() -> RwLockWriteGuard<'static, Shown> {
    SHOWN.write().unwrap_or_else(|e| e.into_inner())
}

impl Shown {
    fn note(&mut self, base: usize, len: usize, slice: &Slice) {
        let section = Arc::as_ptr(&slice.section) as usize;
        if len / PAGE > SHORT {
            self.long.push((base, len, section, slice.index));
            return;
        }
        for k in 0..len / PAGE {
            self.pages.entry((section, slice.index + k)).or_default().push(base + k * PAGE);
        }
    }

    fn forget(&mut self, base: usize, len: usize, slice: &Slice) {
        if len / PAGE > SHORT {
            self.long.retain(|view| view.0 != base);
            return;
        }
        let section = Arc::as_ptr(&slice.section) as usize;
        for k in 0..len / PAGE {
            let key = (section, slice.index + k);
            if let Some(at) = self.pages.get_mut(&key) {
                at.retain(|&at| at != base + k * PAGE);
                if at.is_empty() {
                    self.pages.remove(&key);
                }
            }
        }
    }

    /// Where the title sees the page at `slice`: addresses and bytes.
    fn at(&self, slice: &Slice) -> Vec<(usize, usize)> {
        let section = Arc::as_ptr(&slice.section) as usize;
        let mut out: Vec<(usize, usize)> =
            self.pages.get(&(section, slice.index)).into_iter().flatten().map(|&at| (at, PAGE)).collect();
        for &(base, len, of, index) in &self.long {
            if of == section && (index..index + len / PAGE).contains(&slice.index) {
                out.push((base + (slice.index - index) * PAGE, PAGE));
            }
        }
        out
    }
}

/// See [`pages_written`].
pub(crate) fn stream_notice() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| boxon_core::env::enabled_unless_zero("BOXON_STREAM_NOTICE"));
    *ON
}

/// The views, changed by the title's mapping calls; held for as long as
/// those take (the host maps, commits and unmaps under it). Taken through
/// [`physical_timed`] only: who holds it and who waits behind whom is noted
/// per frame (`physlock.rs`, `frec` `mapus` / `maplockus` / `remapus`, #231).
static PHYSICAL: LazyLock<Tracked<Physical>> = LazyLock::new(|| Tracked::new(Physical::default()));

/// [`PHYSICAL`], taken as `role` (the title's own mapping call, the GPU's page-mapping copy, or
/// anything else), with the wait and the hold timed and attributed to the roles involved.
fn physical_timed(role: Role) -> Timed<Physical> {
    PHYSICAL.lock(role)
}

/// Threads blocked on [`PHYSICAL`] now: a holder that has just let go of it between groups
/// ([`group_len`]) yields when this is above zero.
fn physical_waiters() -> usize {
    PHYSICAL.waiters()
}

/// The title's pages. Apart from the views: DirectStorage looks pages up at
/// every request, from 24 workers, and used to wait there for the title's
/// mapping calls (12,000 waits of 1 to 170 ms in a load of 90 s). Written
/// only where the title allocates or frees pages. Taken after [`PHYSICAL`]
/// where both are.
static PAGES: LazyLock<RwLock<Pages>> = LazyLock::new(|| {
    RwLock::new(Pages {
        // Page numbers are opaque to titles.
        next_page: FIRST_PAGE,
        pages: HashMap::new(),
    })
});

fn page_table() -> RwLockReadGuard<'static, Pages> {
    PAGES.read().unwrap_or_else(|e| e.into_inner())
}

fn page_table_mut() -> RwLockWriteGuard<'static, Pages> {
    PAGES.write().unwrap_or_else(|e| e.into_inner())
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    // A pagefile-backed section of `size` bytes, its pages committed when
    // first mapped or written (`commit`): the title asks for 6.1
    // GiB at once, which a busy host often cannot commit (error 1450).
    // SAFETY: plain section creation.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            // Under Wine a committed section is a sparse file, free until
            // touched, and committing a reserved one page by page costs a
            // wineserver request each that scans every range committed so
            // far: commit it whole there.
            PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
            (size as u64 >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    };
    if handle.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
        return 0;
    }
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    // For the GPU side's in-place census: only a committed section can be
    // opened as a host heap.
    boxon_gpu_vk::title_memory_section(handle as usize, size as u64, on_wine());
    let section = Arc::new(Section {
        handle,
        pages: n,
        // Physical pages back the GPU's pools: fast memory on Series X (not decoded from `flags`).
        class: budget::class_for(boxon_gpu_vk::console::current(), true),
        window: std::sync::OnceLock::new(),
        committed: (0..n.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
        pool: if super::umem::pool_enabled() { super::umem::pool_alloc(size) } else { None },
        windowed: (0..n.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
    });
    super::memoutside::physical(section.pool.is_some(), size);
    if let Some(offset) = section.pool {
        // Few (three on the title): what the title asks of each pool allocation (placement, row 5a).
        tracing::info!(flags = format_args!("{flags:#x}"), mb = size >> 20, offset_mb = offset >> 20, "physical pages allocated");
    }
    let mut table = page_table_mut();
    let Some(first) = table.take(n) else {
        drop(table);
        // The title keeps 21 bits of a number (`FRAMES`).
        tracing::warn!(n, "XMemAllocatePhysicalPages: out of page numbers");
        // SAFETY: checked non-null. The section goes with `section`.
        unsafe { count.write(0) };
        return 0;
    };
    for index in 0..n {
        let slice = Slice {
            section: section.clone(),
            index,
        };
        table.pages.insert(first + index * FRAMES, slice);
    }
    // Title memory is touched without our locks: a fault there may wait for
    // a mapping call, which takes them.
    drop(table);
    // INVARIANT (#223): physical pages are counted here, once, and uncounted by
    // `XMemFreePhysicalPages`; mapping them (`XMemMapPhysicalPages`, scatter) counts nothing.
    budget::global().add(section.class, size);
    for index in 0..n {
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(first + index * FRAMES) };
    }
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    // SAFETY: the title passes `n` page numbers.
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) }.to_vec();
    let mut table = page_table_mut();
    // Dropped without the lock: the last page of a section unmaps its window.
    let gone: Vec<Slice> = numbers.iter().filter_map(|number| table.pages.remove(number)).collect();
    drop(table);
    // Only pages the table still held are uncounted (a repeated or unknown number is not).
    for slice in &gone {
        budget::global().sub(slice.section.class, PAGE);
    }
    drop(gone);
    1
}

/// A view of our own on consecutive slices of one section, committed and
/// writable, unmapped when dropped.
struct View {
    at: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    /// A view of ours to unmap (not the pool's window).
    ours: bool,
}

impl View {
    /// Maps `n` slices from `slice` on.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        if slice.section.pool.is_some() {
            // The section's own pages are not the title's: the pool's window.
            let at = slice.section.window(slice.index, n)?;
            return Some(View { at: MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }, len, ours: false });
        }
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let at = unsafe {
            MapViewOfFile(
                slice.section.handle,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if at.Value.is_null() {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not mapped for a write");
            return None;
        }
        let view = View { at, len, ours: true };
        if !commit(at.Value as usize, len) {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not committed for a write");
            return None;
        }
        Some(view)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if self.ours {
            // SAFETY: our view.
            unsafe { UnmapViewOfFile(self.at) };
        }
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let table = page_table();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let Some(slice) = table.pages.get(page) else {
            tracing::warn!(page, offset, len, "a physical page the title does not own (any more)");
            return None;
        };
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Whether the title owns every page under bytes `[offset, offset + len)`.
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    let table = page_table();
    pages
        .get(offset / PAGE..(offset + len).div_ceil(PAGE))
        .is_some_and(|pages| pages.iter().all(|page| table.pages.contains_key(page)))
}

/// Where the title sees the pages under bytes `[offset, offset + len)` now,
/// in order (for the streaming trace: whether that changed while a request
/// wrote them).
pub(crate) fn pages_shown(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let numbers = pages.get(offset / PAGE..(offset + len).div_ceil(PAGE)).unwrap_or_default();
    let slices: Vec<Slice> = {
        let table = page_table();
        numbers.iter().filter_map(|n| table.pages.get(n)).cloned().collect()
    };
    let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
    let mut at: Vec<(usize, usize)> = slices.iter().flat_map(|slice| shown.at(slice)).collect();
    at.sort_unstable();
    at
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// One view per run of consecutive pages, not one per page: each view
/// costs a map, a commit and an unmap (which flushes every core's TLB).
/// False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let k = (n * PAGE - within).min(data.len() - done);
        if let Some(at) = slice.section.window(slice.index, *n) {
            // SAFETY: committed bytes of the section's view, which `runs`
            // holds; the title's other uses of them race as on the console.
            unsafe { std::ptr::copy_nonoverlapping(data[done..].as_ptr(), (at + within) as *mut u8, k) };
        } else {
            let Some(mut view) = View::map(slice, *n) else {
                return false;
            };
            view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        }
        (within, done) = (0, done + k);
    }
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: Window,
    within: usize,
    len: usize,
}

enum Window {
    /// In the section's own view, which the section holds.
    Kept(usize, #[expect(dead_code, reason = "held for the view")] Arc<Section>),
    Own(View),
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        match &mut self.view {
            // SAFETY: committed bytes of the section's view, ours alone as
            // far as the runtime goes (other views alias them, as the
            // console's do).
            Window::Kept(at, _) => unsafe { std::slice::from_raw_parts_mut((*at + within) as *mut u8, len) },
            Window::Own(view) => &mut view.bytes()[within..within + len],
        }
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    let runs = runs(pages, offset, len)?;
    let [(slice, n)] = runs.as_slice() else {
        return None;
    };
    let view = match slice.section.window(slice.index, *n) {
        Some(at) => Window::Kept(at, slice.section.clone()),
        None => Window::Own(View::map(slice, *n)?),
    };
    Some(PageWindow {
        view,
        within: offset % PAGE,
        len,
    })
}

/// The title addresses that show bytes `[offset, offset + len)` of `pages`
/// now, byte for byte, as runs (address, bytes) in address order: a write
/// to the pages through a view of our own ([`page_window`],
/// [`write_physical`]) lands there too, and nothing that watches those
/// addresses sees it. Empty if no view shows them. Byte for byte, not by
/// whole pages: the title packs several small textures into one page and
/// fills each with a request of its own.
pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let Some(end) = offset.checked_add(len) else {
        return Vec::new();
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return Vec::new();
    };
    let slices: Vec<Option<Slice>> = {
        let table = page_table();
        touched.iter().map(|page| table.pages.get(page).cloned()).collect()
    };
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
        for (i, slice) in slices.iter().enumerate() {
            let Some(slice) = slice else { continue };
            // The bytes of this page that the write covers.
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            pieces.extend(shown.at(slice).into_iter().map(|(at, _)| (at + lo, hi - lo)));
        }
    }
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in pieces {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => runs.push((at, bytes)),
        }
    }
    runs
}

/// DirectStorage has put bytes `[offset, offset + len)` of `pages` into
/// memory, through a view of our own: the GPU side is told where the title
/// sees them, so that what it copied there before they arrived (a texture
/// uploaded when its view was written holds whatever the pages held then)
/// is copied again. Call when the bytes are there.
/// `BOXON_STREAM_NOTICE=0`: not told; what is then done is
/// `BOXON_PAGE_WRITES`' to say (`boxon_gpu_vk::title_memory_written`).
pub(crate) fn pages_written(pages: &[usize], offset: usize, len: usize) {
    if len == 0 {
        return;
    }
    let shown = super::dstorage::stream_log::timed(super::dstorage::stream_log::Stage::Look, || shown_at(pages, offset, len));
    if stream_notice() {
        boxon_gpu_vk::title_memory_streamed_batch(&shown);
    } else {
        for (at, bytes) in shown {
            boxon_gpu_vk::title_memory_written(at, bytes, true);
        }
    }
}

/// What the title's mapping calls cost since the last asking, for the
/// streaming log (the `M` line; the first fifteen columns are counted only while that log is on,
/// the last twenty-two, [`physlock::take_costs`], always): calls, pages,
/// milliseconds in all, the longest one's and waiting for the lock; the same
/// of the GPU's page-mapping copies ([`map_alias`]; calls and milliseconds);
/// and by system call (unmap, split, map, commit) how many and their
/// milliseconds.
static MAPPING: [std::sync::atomic::AtomicU64; 15] = [const { std::sync::atomic::AtomicU64::new(0) }; 15];

pub(crate) fn map_costs() -> Option<String> {
    let n: [u64; 15] = std::array::from_fn(|i| MAPPING[i].swap(0, Ordering::Relaxed));
    let time = |i: usize| matches!(i, 2 | 3 | 4 | 6 | 8 | 10 | 12 | 14);
    // Then, always on, who held and who waited for [`PHYSICAL`] (22 columns, `physlock::take_costs`).
    let (held, who) = physlock::take_costs();
    (n[0] + n[5] > 0 || held).then(|| {
        let all: Vec<String> = n
            .iter()
            .enumerate()
            .map(|(i, &n)| if time(i) { n / 1_000_000 } else { n })
            .map(|n| n.to_string())
            .collect();
        format!("{}\t{who}", all.join("\t"))
    })
}

/// The system calls that change a mapping, as [`MAPPING`] counts them.
#[derive(Clone, Copy)]
enum Call {
    Unmap = 7,
    Split = 9,
    Map = 11,
    Commit = 13,
}

/// Runs `f`, a system call, and counts it while the streaming log is on.
fn counted<T>(call: Call, f: impl FnOnce() -> T) -> T {
    if !super::dstorage::stream_log::on() {
        return f();
    }
    let started = std::time::Instant::now();
    let done = f();
    MAPPING[call as usize].fetch_add(1, Ordering::Relaxed);
    MAPPING[call as usize + 1].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    done
}

/// Counts a mapping call when dropped.
struct Costed {
    started: std::time::Instant,
    /// `None`: a copy of mappings.
    pages: Option<usize>,
    waited: u64,
}

impl Costed {
    fn begin(pages: Option<usize>) -> Option<Costed> {
        super::dstorage::stream_log::on().then(|| Costed { started: std::time::Instant::now(), pages, waited: 0 })
    }
}

impl Drop for Costed {
    fn drop(&mut self) {
        let ns = self.started.elapsed().as_nanos() as u64;
        let Some(pages) = self.pages else {
            MAPPING[5].fetch_add(1, Ordering::Relaxed);
            MAPPING[6].fetch_add(ns, Ordering::Relaxed);
            return;
        };
        for (i, n) in [1, pages as u64, ns].into_iter().enumerate() {
            MAPPING[i].fetch_add(n, Ordering::Relaxed);
        }
        MAPPING[3].fetch_max(ns, Ordering::Relaxed);
        MAPPING[4].fetch_add(self.waited, Ordering::Relaxed);
    }
}

/// Whether a mapping change asks the host only for what it needs: no split
/// of a placeholder that is already the view's own, no commit of section
/// pages that are committed (`BOXON_MAP_LEAN=0`: both every time, as
/// before).
///
/// All of the title's streaming goes through one thread, which maps the
/// pages of a batch and then submits it. Each call waits for the process's
/// one address-space lock, behind the guards' and the driver's: 200 to 400
/// us a page in the world against 10 in a menu, 2 to 4 s of every 5 s of
/// that thread, so that models came as fast as their pages could be mapped.
/// A page took up to four calls (unmap, split, map, commit), twice: the
/// title maps a page into its pool and then has the GPU map it into its
/// tiled heap.
fn lean() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| boxon_core::env::enabled_unless_zero("BOXON_MAP_LEAN"));
    *ON
}

/// The title's streaming thread runs below normal priority, as do sixteen
/// workers of ours when pipelines are made; on the console nothing else
/// wants its core. Called where that thread maps and submits: lifts a
/// thread that is below normal to above it (`BOXON_STREAM_PRIORITY=0`:
/// left as the title set it).
pub(crate) fn lift_thread() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    static ON: LazyLock<bool> =
        LazyLock::new(|| boxon_core::env::enabled_unless_zero("BOXON_STREAM_PRIORITY"));
    if !*ON {
        return;
    }
    // SAFETY: plain calls on this thread.
    unsafe {
        let thread = GetCurrentThread();
        if matches!(GetThreadPriority(thread), -2..0) {
            SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
}

/// Renderer port 1 (`BOXON_PORT_CONSTANTS=1`; the GPU side's half is
/// `boxon_gpu_vk`'s `port`): read here for xmem's part, [`arrange`].
fn port_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| boxon_core::env::flag("BOXON_PORT_CONSTANTS"));
    *ON
}

/// The title's reservations of 64 KiB pages for 32-bit graphics memory:
/// base and bytes (one, of 185 MB, in the title).
static LOW_RESERVATIONS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Pages given another place in their section so far by [`arrange`], and
/// the times it found a page that was not fresh.
static ARRANGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Before `pages` are mapped at `base`: if `base` lies in a 32-bit graphics
/// reservation ([`LOW_RESERVATIONS`]) whose pages are all one section of
/// the same size, the page numbers are given the slices of that section in
/// the reservation's address order (each page at its offset in the
/// reservation), so that the reservation becomes one stretch of the section
/// and the GPU side can open it as one heap.
///
/// the title takes all the pages of its 185 MB heap in one call
/// and maps its five pieces in another order than their addresses (run
/// port1-1: "Scattered"). Only fresh slices are exchanged: never mapped,
/// never written (no commit bit), so every page still reads as zeros and
/// which slice a number names is not observable by the title.
fn arrange(base: usize, pages: &[usize]) {
    let Some((first, bytes)) = LOW_RESERVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .find(|&(at, len)| at <= base && base + pages.len() * PAGE <= at + len)
    else {
        return;
    };
    let mut table = page_table_mut();
    let Some(section) = pages.first().and_then(|p| table.pages.get(p)).map(|s| s.section.clone()) else {
        return;
    };
    if section.pages * PAGE < bytes
        || !pages.iter().all(|p| table.pages.get(p).is_some_and(|s| Arc::ptr_eq(&s.section, &section)))
    {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
            tracing::warn!(
                at = format_args!("{base:#x}"),
                pages = pages.len(),
                section_pages = section.pages,
                reservation = bytes / PAGE,
                "renderer port 1: pages mapped into the 32-bit heap are not of one section as big as it: left where they are"
            );
        }
        return;
    }
    let fresh = |index: usize| section.committed[index / 64].load(Ordering::Acquire) >> (index % 64) & 1 == 0;
    // Which number has which slice of the section.
    let mut owner: HashMap<usize, usize> = table
        .pages
        .iter()
        .filter(|(_, s)| Arc::ptr_eq(&s.section, &section))
        .map(|(&number, s)| (s.index, number))
        .collect();
    let mut moved = 0u64;
    for (i, number) in pages.iter().enumerate() {
        let want = (base - first) / PAGE + i;
        let Some(have) = table.pages.get(number).map(|s| s.index) else {
            continue;
        };
        if have == want {
            continue;
        }
        if !fresh(have) || !fresh(want) {
            ARRANGED[1].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if let Some(other) = owner.get(&want).copied()
            && let Some(slice) = table.pages.get_mut(&other)
        {
            slice.index = have;
            owner.insert(have, other);
        }
        if let Some(slice) = table.pages.get_mut(number) {
            slice.index = want;
        }
        owner.insert(want, *number);
        moved += 1;
    }
    if moved > 0 {
        let all = ARRANGED[0].fetch_add(moved, Ordering::Relaxed) + moved;
        tracing::info!(
            at = format_args!("{base:#x}"),
            pages = pages.len(),
            moved,
            all,
            not_fresh = ARRANGED[1].load(Ordering::Relaxed),
            "renderer port 1: the title's 32-bit graphics pages given their section's slices in address order"
        );
    }
}

// A page mapping that shows the pages asked for already, at those
// addresses, is left alone ("remap same"). The views
// stay as they are, and their guards too (a guard says the title wrote the
// pages, and the pages are the same). Its
// three whole-call checks (XMemMapPhysicalPages, the scatter form through
// [`change`], the page-mapping copy `map_alias`), same semantics;
// [`change`] also leaves single pages alone within a group that changes
// others (each such page cost umem a GPU unbind and bind). Controlled
// previously by `BOXON_REMAP_SAME`; kept enabled here because remapping identical
// pages in active scenes has no cost and preserves console semantics (same
// bytes, same mapping).

impl Physical {
    /// Whether a view shows `slice` at `at` now.
    fn shows(&self, at: usize, slice: &Slice) -> bool {
        self.slice_at(at).is_some_and(|shown| Arc::ptr_eq(&shown.section, &slice.section) && shown.index == slice.index)
    }
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    // Read before any lock is taken: a fault in title memory may wait for
    // the mapping call that holds them.
    // SAFETY: the title passes `n` page numbers, or null.
    let pages = (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, n) }.to_vec());
    if port_on()
        && let Some(pages) = &pages
    {
        arrange(base, pages);
    }
    let _role = physlock::enter(Role::Title);
    let mut costed = Costed::begin(Some(n));
    let _called = boxon_gpu_vk::timeline::span("the title's XMemMapPhysicalPages");
    let _busy = Busy::begin();
    let mut physical = physical_timed(Role::Title);
    if let Some(costed) = &mut costed {
        costed.waited = costed.started.elapsed().as_nanos() as u64;
    }
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`boxon_gpu_vk::title_memory_remapping`).
    let _changing = physlock::remapping(Role::Title);
    // Pages that show the pages asked for already, at these addresses:
    // nothing to do ("remap same", above `Physical`).
    if let Some(pages) = &pages
        && n > 0
        && {
            let table = page_table();
            pages.iter().enumerate().all(|(i, page)| table.pages.get(page).is_some_and(|slice| physical.shows(base + i * PAGE, slice)))
        }
    {
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            boxon_gpu_vk::count_page_ops(0, n as u64);
            boxon_gpu_vk::count_page_ops(1, n as u64);
        }
        return address;
    }
    let Some(pages) = pages else {
        unmap(&mut physical, base, n * PAGE);
        return address;
    };
    // Every page is looked up before the destination is touched: unmapping first left the buffer a
    // hole of placeholders when a page number was unknown (one a list kept after
    // XMemFreePhysicalPages, or one allocated late), the call returned null, the title kept using
    // the buffer and its next access faulted. A failed call changes nothing, as the documented
    // Win32 analogue MapUserPhysicalPages does ("if the function fails, no mapping is done,
    // partial or otherwise"); shortcut: the console's own XMemMapPhysicalPages is assumed to
    // behave alike (not documented; what would prove it: a console trace of a failed call).
    let slices: Vec<Option<Slice>> = {
        let table = page_table();
        pages.iter().map(|page| table.pages.get(page).cloned()).collect()
    };
    if let Some(i) = slices.iter().position(Option::is_none) {
        refused(Refused::UnknownPage, || {
            format!("XMemMapPhysicalPages({base:#x}, {n}, ...): page {} of the list is {:#x}, not the title's; nothing changed", i, pages[i])
        });
        return std::ptr::null_mut();
    }
    unmap(&mut physical, base, n * PAGE);
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        let Some(first) = slices[i].clone() else {
            unreachable!("looked up above");
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + slices[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(slice, k)| {
                slice.as_ref().is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        runs.push((base + i * PAGE, run * PAGE, first));
        i += run;
    }
    if !map_runs(&mut physical, runs, base + n * PAGE) {
        return std::ptr::null_mut();
    }
    address
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    if n == 0 {
        return 1;
    }
    lift_thread();
    let _role = physlock::enter(Role::Title);
    if n > 1 {
        // Read before any lock is taken, as in `XMemMapPhysicalPages`.
        let wanted: Vec<(usize, usize)> = (0..n)
            // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
            .map(|i| unsafe { (*addresses.add(i) as usize, if pages.is_null() { 0 } else { *pages.add(i) }) })
            .collect();
        if wanted.iter().all(|w| w.0 % PAGE == 0) {
            return scatter(&wanted).into();
        }
    }
    for i in 0..n {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (address, page) = unsafe {
            (
                *addresses.add(i),
                if pages.is_null() || *pages.add(i) == 0 {
                    std::ptr::null()
                } else {
                    pages.add(i)
                },
            )
        };
        if XMemMapPhysicalPages(address, 1, page).is_null() {
            return 0;
        }
    }
    1
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`boxon_gpu_vk`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let (to, from, len) = (to as usize, from as usize, len as usize);
    let _role = physlock::enter(Role::Remap);
    let _costed = Costed::begin(None);
    let _busy = Busy::begin();
    let mut physical = physical_timed(Role::Remap);
    // As in `XMemMapPhysicalPages`: no read in place meets the gap.
    let _changing = physlock::remapping(Role::Remap);
    // Every page of `to` shows what `from` shows there already: nothing to do
    // ("remap same", above `Physical`).
    if from != 0
        && len > 0
        && (0..len).step_by(PAGE).all(|k| physical.slice_at(from + k).is_some_and(|slice| physical.shows(to + k, &slice)))
    {
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            boxon_gpu_vk::count_page_ops(0, len.div_ceil(PAGE) as u64);
            boxon_gpu_vk::count_page_ops(1, len.div_ceil(PAGE) as u64);
        }
        return true;
    }
    // Every source page is looked up before the destination is touched:
    // `unmap` takes whole views away, so a source range that overlaps the destination
    // lost its pages with it, and a source page that is not mapped physical memory left the
    // destination a hole. The slices hold their sections alive meanwhile. A copy that cannot be
    // served changes nothing (as `XMemMapPhysicalPages` above).
    let mut slices = Vec::with_capacity(len.div_ceil(PAGE));
    if from != 0 {
        for k in (0..len).step_by(PAGE) {
            let Some(slice) = physical.slice_at(from + k) else {
                refused(Refused::CopySource, || {
                    format!("page-mapping copy to {to:#x} from {from:#x}, {len:#x} bytes: source page {:#x} shows no physical page; destination left as it was", from + k)
                });
                return false;
            };
            slices.push(slice);
        }
    }
    unmap(&mut physical, to, len);
    let mut runs: Vec<(usize, usize, Slice)> = Vec::new();
    for (k, slice) in slices.into_iter().enumerate() {
        let at = to + k * PAGE;
        match runs.last_mut() {
            Some((r_at, r_len, first))
                if *r_at + *r_len == at
                    && Arc::ptr_eq(&first.section, &slice.section)
                    && first.index + (*r_len / PAGE) == slice.index =>
            {
                *r_len += PAGE;
            }
            _ => runs.push((at, PAGE, slice)),
        }
    }
    map_runs(&mut physical, runs, to + len)
}

/// Mapping calls refused because what they name is not there (AGENTS.md rule 32: loud, never
/// repaired). The memory they would have changed is left as it was.
#[derive(Clone, Copy)]
enum Refused {
    /// `XMemMapPhysicalPages` / `...Scatter` with a page number that is not the title's.
    UnknownPage,
    /// A page-mapping copy whose source page shows no physical page.
    CopySource,
}

static REFUSED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Counts a refused mapping call; the first 16 of a kind are logged with their arguments, then
/// every power of two with the count so far.
fn refused(kind: Refused, what: impl FnOnce() -> String) {
    let n = REFUSED[kind as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        tracing::warn!(refused_so_far = n, "{}", what());
    }
}

/// How many mapping calls of each kind were refused (unknown page, copy source missing).
pub fn refused_counts() -> [u64; 2] {
    [REFUSED[0].load(Ordering::Relaxed), REFUSED[1].load(Ordering::Relaxed)]
}

/// [`map_alias`] of many ranges, in order.
///
/// // INVARIANT (#210): Always route page-aligned pool batches through `change()` (even when
/// // `side_by_side() <= 1`) and cap only non-pool host ops at `GROUP` (`64`), while still breaking
/// // groups on self-overlapping `(to, from)` pages so in-order copy semantics remain exact.
/// // INVARIANT (#231): pool pages are capped too, at `BOXON_MAP_POOL_GROUP` (512) a group
/// // ([`group_len`]; `0` is the old uncapped group), because a group is what [`PHYSICAL`] is held for:
/// // one `CopyPageMappingsBatchX` of thousands of pool pages held it for tens of milliseconds while the
/// // title's own mapping calls waited (U19, 102 ms call, 60 ms of it lock wait). Between groups the lock
/// // and the change of mapping are both dropped, and a thread waiting for [`PHYSICAL`] is let in with a
/// // `yield_now` (never while either is held); the groups still run in order, so a later group sees the
/// // earlier ones' mappings and the copy's result is the same as one big group's.
pub fn map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    let _role = physlock::enter(Role::Remap);
    let _costed = Costed::begin(None);
    lift_thread();
    for &(to, from, len) in ranges {
        super::viewspace::copy_destination(to as usize, len.div_ceil(PAGE as u64), from == 0);
    }
    if ranges.iter().any(|&(to, from, len)| {
        !(to as usize).is_multiple_of(PAGE)
            || !(len as usize).is_multiple_of(PAGE)
            || (from != 0 && !(from as usize).is_multiple_of(PAGE))
    }) {
        return ranges.iter().all(|&(to, from, len)| map_alias(to, from, len));
    }
    // By the page: the address, and the one whose page it is to show.
    let pages: Vec<(usize, Option<usize>)> = ranges
        .iter()
        .flat_map(|&(to, from, len)| {
            (0..len as usize).step_by(PAGE).map(move |k| (to as usize + k, (from != 0).then_some(from as usize + k)))
        })
        .collect();
    let pool_group = boxon_gpu_vk::map_pool_group();
    let mut ok = true;
    let mut at = 0;
    while at < pages.len() {
        {
            let _busy = Busy::begin();
            let mut physical = physical_timed(Role::Remap);
            // What each page of the group shows, looked up as the group is cut (the first page that
            // does not belong to it is looked up too, and left for the next group).
            let mut looked: Vec<(Option<Option<Slice>>, bool)> = Vec::new();
            let len = group_len(
                pages[at..].iter().map(|&(to, from)| {
                    let slice = from.map(|from| physical.slice_at(from));
                    let is_pool = match &slice {
                        Some(Some(s)) => s.section.pool.is_some(),
                        Some(None) => true,
                        None => physical
                            .views
                            .range(..=to)
                            .next_back()
                            .filter(|(b, (sz, _))| to < *b + *sz)
                            .is_none_or(|(_, (_, s))| s.section.pool.is_some()),
                    };
                    looked.push((slice, is_pool));
                    (to, from, is_pool)
                }),
                pool_group,
            );
            let mut ops: Vec<Op> = Vec::new();
            for (&(to, from), (slice, _)) in pages[at..at + len].iter().zip(looked) {
                // A source that shows no physical page leaves its destination as it was (whereas an
                // empty op would unmap the destination). Earlier
                // ranges of this call are in place already: a group ends before a page it maps from.
                if let Some(None) = slice {
                    ok = false;
                    refused(Refused::CopySource, || {
                        format!("page-mapping copy (batched) to {to:#x} from {:#x}: source shows no physical page; destination left as it was", from.unwrap_or(0))
                    });
                    continue;
                }
                ops.push(Op::new(to, slice.flatten()));
            }
            at += len;
            let _changing = physlock::remapping(Role::Remap);
            ok &= change(&mut physical, ops);
        }
        // Neither lock is held here: a thread that waited for [`PHYSICAL`] through that group
        // (the title's own mapping call) gets to take it before this one asks again.
        if at < pages.len() && physical_waiters() > 0 {
            std::thread::yield_now();
        }
    }
    ok
}

/// How many of the leading pages of a mapping batch make one group, which [`PHYSICAL`] and the change of
/// mapping are held for as a whole. A page is `(to, from, is_pool)`: the address it is mapped at, the
/// address of the page it is to show (copies; `None` for an unmap or a page number), and whether it
/// is a pool page (its op coalesces with its neighbours inside [`change`]). The group ends before a page that
///
/// - is mapped at an address the group maps already, or shows a page the group maps (in-order
///   semantics: the later one sees the earlier one's result, so it goes after it);
/// - would be the 65th non-pool page ([`GROUP`]: each is a system call of its own under the lock);
/// - would be the `pool_group`+1st pool page (`BOXON_MAP_POOL_GROUP`, [`boxon_gpu_vk::map_pool_group`];
///   `0`: no cap, as before #231).
///
/// A non-empty batch gives at least one page, so a caller that cuts groups always advances. Cutting a
/// batch into consecutive groups and concatenating them gives the batch in order.
fn group_len(pages: impl IntoIterator<Item = (usize, Option<usize>, bool)>, pool_group: usize) -> usize {
    let mut touched = std::collections::HashSet::new();
    let (mut non_pool, mut pool) = (0usize, 0usize);
    let mut len = 0;
    for (to, from, is_pool) in pages {
        if touched.contains(&to) || from.is_some_and(|from| touched.contains(&from)) {
            break;
        }
        if is_pool {
            if pool_group != 0 && pool == pool_group {
                break;
            }
            pool += 1;
        } else {
            if non_pool == GROUP {
                break;
            }
            non_pool += 1;
        }
        touched.insert(to);
        len += 1;
    }
    len
}

/// Maps (page number not 0) or unmaps each address; false if a page is not
/// the title's or the host refuses one.
fn scatter(wanted: &[(usize, usize)]) -> bool {
    let pool_group = boxon_gpu_vk::map_pool_group();
    let mut ok = true;
    let mut at = 0;
    while at < wanted.len() {
        {
            let _busy = Busy::begin();
            let mut costed = Costed::begin(None);
            let mut physical = physical_timed(Role::Title);
            if let Some(costed) = &mut costed {
                costed.waited = costed.started.elapsed().as_nanos() as u64;
            }
            let mut ops: Vec<Op> = Vec::new();
            {
                let table = page_table();
                // The slice of each page of the group (see `map_aliases`), `None` for an unknown page.
                let mut looked: Vec<(Option<Slice>, bool)> = Vec::new();
                let len = group_len(
                    wanted[at..].iter().map(|&(to, page)| {
                        let slice = (page != 0).then(|| table.pages.get(&page).cloned()).flatten();
                        // Pool ops coalesce inside `change()`; only non-pool host ops are capped at `GROUP`.
                        let is_pool = match &slice {
                            Some(s) => s.section.pool.is_some(),
                            None if page == 0 => physical
                                .views
                                .range(..=to)
                                .next_back()
                                .filter(|(b, (sz, _))| to < *b + *sz)
                                .is_none_or(|(_, (_, s))| s.section.pool.is_some()),
                            None => true,
                        };
                        looked.push((slice, is_pool));
                        (to, None, is_pool)
                    }),
                    pool_group,
                );
                for (&(to, page), (slice, _)) in wanted[at..at + len].iter().zip(looked) {
                    // An unknown page leaves its address as it was (it was unmapped), as in
                    // `XMemMapPhysicalPages`.
                    if page != 0 && slice.is_none() {
                        refused(Refused::UnknownPage, || {
                            format!("XMemMapPhysicalPagesScatter: page {page:#x} for {to:#x} is not the title's; that address left as it was")
                        });
                        ok = false;
                        continue;
                    }
                    ops.push(Op::new(to, slice));
                }
                at += len;
            }
            if let Some(costed) = &mut costed {
                costed.pages = Some(ops.len());
            }
            let _changing = physlock::remapping(Role::Title);
            ok &= change(&mut physical, ops);
        }
        // As in `map_aliases`: nothing is held here.
        if at < wanted.len() && physical_waiters() > 0 {
            std::thread::yield_now();
        }
    }
    ok
}

/// Non-pool pages changed under the locks at once (pool pages: [`group_len`]).
const GROUP: usize = 64;

/// How many threads map a group of pages side by side (`BOXON_MAP_THREADS`;
/// 8 unless set; 1: the caller alone, a page after the other; `auto`: 1 while
/// mapping takes little of the time, [`WIDE`] while the title streams as fast
/// as its pages are mapped, [`Busy`]).
///
/// shortcut: `auto` is not the default because serialized host calls under
/// heavy streaming contention can stall multi-threaded groups on the shared
/// mapping lock.
///
/// Mapping and unmapping a view wait for a lock that every protection change
/// of a view takes too, and our guards make 100,000 of those a second, from
/// many threads, in the world: 0.2 to 4 ms a page. One thread stands in that
/// queue once at a time. In a bench (60,000 views, five threads changing
/// protections) one thread mapped 1,500 pages a second, eight 30,000.
fn side_by_side() -> usize {
    match asked_threads() {
        Some(n) => n,
        None if BUSY.2.load(Ordering::Relaxed) => WIDE,
        None => 1,
    }
}

/// Threads while the title streams fast: they stand in the host's queue side
/// by side, each for a millisecond or two a page in the world's first seconds.
const WIDE: usize = 16;

/// `BOXON_MAP_THREADS` as a number; `None`: by how much there is to map.
fn asked_threads() -> Option<usize> {
    static ASKED: LazyLock<Option<usize>> = LazyLock::new(|| {
        match boxon_core::env::var("BOXON_MAP_THREADS") {
            Some(v) if v.trim() == "auto" => None,
            v => Some(v.and_then(|v| v.trim().parse().ok()).unwrap_or(8).clamp(1, 32)),
        }
    });
    *ASKED
}

/// Of the window under way: when it began, the nanoseconds spent mapping in
/// it; and whether the last one was busy.
static BUSY: (Mutex<Option<std::time::Instant>>, AtomicU64, std::sync::atomic::AtomicBool) =
    (Mutex::new(None), AtomicU64::new(0), std::sync::atomic::AtomicBool::new(false));

/// Counts the time a mapping call of the title's takes, as long as it lives.
/// More than a quarter of a window, and the calls are what loading waits for
/// (one thread of the title's makes them); less than a twentieth, they are
/// not any more.
struct Busy(std::time::Instant);

impl Busy {
    fn begin() -> Busy {
        Busy(std::time::Instant::now())
    }
}

/// Whether mapping is busy after a window of `window` with `spent` in it.
fn busy_after(was: bool, spent: std::time::Duration, window: std::time::Duration) -> bool {
    spent * if was { 20 } else { 4 } > window
}

impl Drop for Busy {
    fn drop(&mut self) {
        const WINDOW: std::time::Duration = std::time::Duration::from_millis(250);
        let now = std::time::Instant::now();
        let all = BUSY.1.fetch_add((now - self.0).as_nanos() as u64, Ordering::Relaxed) + (now - self.0).as_nanos() as u64;
        let mut began = BUSY.0.lock().unwrap_or_else(|e| e.into_inner());
        let window = now - *began.get_or_insert(self.0);
        if window < WINDOW {
            return;
        }
        *began = Some(now);
        BUSY.1.store(0, Ordering::Relaxed);
        let was = BUSY.2.load(Ordering::Relaxed);
        let is = busy_after(was, std::time::Duration::from_nanos(all), window);
        if was != is {
            BUSY.2.store(is, Ordering::Relaxed);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if asked_threads().is_none() && SAID.fetch_add(1, Ordering::Relaxed) < 200 {
                tracing::info!(
                    "title pages are mapped by {} (BOXON_MAP_THREADS): {:.0} ms of the last {:.0} ms went into mapping calls",
                    if is { "several threads" } else { "the caller alone" },
                    all as f64 / 1e6,
                    window.as_secs_f64() * 1e3
                );
            }
        }
    }
}

/// A page of address space to unmap and, with a slice, map anew.
struct Op {
    at: usize,
    slice: Option<Slice>,
    /// A view of this page alone is there, to be unmapped.
    had: bool,
    /// The placeholder is the page's own (or will be, after the unmapping).
    own: bool,
    /// The view to unmap shows umem's pool pages ([`show_pool`]).
    pool: bool,
}

impl Op {
    fn new(at: usize, slice: Option<Slice>) -> Op {
        Op { at, slice, had: false, own: false, pool: false }
    }

    /// The system calls; whether the host did as asked.
    fn run(&self) -> bool {
        if self.had && !counted(Call::Unmap, || hide(self.at, PAGE, self.pool)) {
            return false;
        }
        let Some(slice) = &self.slice else {
            return true;
        };
        show(self.at, PAGE, slice, self.own)
    }
}

/// Does `ops`, each of another page, side by side: first what is noted of
/// the pages goes, then the system calls, then what is there now is noted.
/// With [`PHYSICAL`] and the change of mapping (`title_memory_remapping`)
/// held.
fn change(physical: &mut Physical, mut ops: Vec<Op>) -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    boxon_gpu_vk::count_page_ops(0, ops.len() as u64);
    {
        // The page already shown at that address, as a view of its own: nothing changes, on the console
        // as here (same bytes, same mapping); no unmap and map again (each a GPU unbind and bind).
        let before = ops.len();
        ops.retain(|op| op.slice.as_ref().is_none_or(|want| !physical.shows(op.at, want)));
        #[cfg(all(windows, feature = "diagnostics"))]
        boxon_gpu_vk::count_page_ops(1, (before - ops.len()) as u64);
        let _ = before;
    }
    // INVARIANT (#231): collect single-page unmappings and flush `shown_mut()` +
    // `title_memory_unmapping_batch` once per `change()` batch (before any OS unmap) rather than
    // acquiring `GUARDS`, `VIEWS`, and `SHOWN` per 64 KiB page while holding `PHYSICAL`.
    let in_proc = boxon_gpu_vk::unixgate::use_in_process();
    let mut unmapping_ranges: Vec<(usize, usize)> = Vec::new();
    let mut to_forget: Vec<(usize, usize, Slice)> = Vec::new();
    for op in &mut ops {
        let there = physical
            .views
            .range(..=op.at)
            .next_back()
            .filter(|(base, view)| op.at < **base + view.0)
            .map(|(base, view)| (*base, view.0));
        match there {
            Some((base, PAGE)) if base == op.at => {
                if let Some((size, slice)) = physical.views.remove(&op.at) {
                    op.pool = slice.section.pool.is_some();
                    to_forget.push((op.at, size, slice));
                }
                unmapping_ranges.push((op.at, PAGE));
                physical.holes.remove(&op.at);
                (op.had, op.own) = (true, lean());
            }
            // Part of a larger view.
            Some(_) => {
                unmap(physical, op.at, PAGE);
            }
            None => {}
        }
        if op.had {
            continue;
        }
        op.own = physical.holes.remove(&op.at) == Some(PAGE) && lean();
        let is_pool = op.slice.as_ref().is_some_and(|s| s.section.pool.is_some());
        let gpu_only = is_pool && gpu_only_space(op.at, PAGE);
        // INVARIANT (#546): Do not pre-split 64 KiB pages for GPU-only pool views or in-process
        // native Windows `umem` pool views: `cpu_pool_maps` coalesces contiguous runs before
        // `pool_cpu_batch`, and `umem::os_win::VmTracker::take_placeholder` splits/coalesces the
        // target placeholder directly before `MapViewOfFile3`.
        if op.slice.is_some()
            && !op.own
            && needs_page_placeholder_split(is_pool, gpu_only, in_proc)
        {
            // Cut out of a larger placeholder here, not side by side: a
            // thread that maps a piece while others cut the same one can
            // fail.
            split(op.at, PAGE);
            op.own = true;
        }
    }
    if !to_forget.is_empty() {
        let mut shown = shown_mut();
        for (at, size, slice) in to_forget {
            shown.forget(at, size, &slice);
        }
    }
    boxon_gpu_vk::title_memory_unmapping_batch(&unmapping_ranges);
    let mut gpu_maps = Vec::new();
    let mut gpu_unmaps = Vec::new();
    let mut cpu_pool_maps = Vec::new();
    let mut cpu_pool_unmaps = Vec::new();
    let mut other = Vec::new();
    for op in ops {
        let is_pool = op.slice.as_ref().is_some_and(|s| s.section.pool.is_some());
        if is_pool && gpu_only_space(op.at, PAGE) && (!op.had || op.pool) {
            gpu_maps.push(op);
        } else if op.slice.is_none() && op.had && op.pool && gpu_only_space(op.at, PAGE) {
            gpu_unmaps.push(op);
        } else if is_pool && !gpu_only_space(op.at, PAGE) {
            cpu_pool_maps.push(op);
        } else if op.slice.is_none() && op.had && op.pool && !gpu_only_space(op.at, PAGE) {
            cpu_pool_unmaps.push(op);
        } else {
            other.push(op);
        }
    }
    let mut done = Vec::with_capacity(gpu_maps.len() + gpu_unmaps.len() + cpu_pool_maps.len() + cpu_pool_unmaps.len() + other.len());
    let mut batch_ops = Vec::new();
    let mut pending_maps: Vec<Vec<Op>> = Vec::new();
    if !gpu_unmaps.is_empty() {
        gpu_unmaps.sort_by_key(|op| op.at);
        let gpu_unmap_ranges: Vec<(usize, usize)> = gpu_unmaps.iter().map(|op| (op.at, PAGE)).collect();
        boxon_gpu_vk::title_gpu_only_mapped_batch(&gpu_unmap_ranges, false);
        let mut iter = gpu_unmaps.into_iter().peekable();
        while let Some(first) = iter.next() {
            let run_start = first.at;
            let mut run = vec![first];
            while iter.peek().is_some_and(|next| next.at == run_start + run.len() * PAGE) {
                run.push(iter.next().unwrap());
            }
            let run_len = run.len() * PAGE;
            super::viewspace::hidden(run_start, run_len);
            batch_ops.push(super::umem::gpu_only_unmap_op(run_start, run_len));
            for op in run {
                done.push((op, true));
            }
        }
    }
    if !gpu_maps.is_empty() {
        gpu_maps.sort_by_key(|op| op.at);
        let gpu_had_ranges: Vec<(usize, usize)> = gpu_maps.iter().filter(|op| op.had).map(|op| (op.at, PAGE)).collect();
        boxon_gpu_vk::title_gpu_only_mapped_batch(&gpu_had_ranges, false);
        let pool_off = |op: &Op| {
            let s = op.slice.as_ref().unwrap();
            s.section.pool.unwrap() + (s.index * PAGE) as u64
        };
        let mut iter = gpu_maps.into_iter().peekable();
        while let Some(first) = iter.next() {
            let run_start = first.at;
            let run_pool_off = pool_off(&first);
            let mut run = vec![first];
            while iter.peek().is_some_and(|next| {
                next.at == run_start + run.len() * PAGE && pool_off(next) == run_pool_off + (run.len() * PAGE) as u64
            }) {
                run.push(iter.next().unwrap());
            }
            let run_len = run.len() * PAGE;
            for op in &run {
                if op.had {
                    super::viewspace::hidden(op.at, PAGE);
                }
            }
            super::viewspace::shown(run_start, run_len, run_pool_off);
            batch_ops.push(super::umem::gpu_only_map_op(run_pool_off, run_len, run_start));
            pending_maps.push(run);
        }
    }
    if !batch_ops.is_empty() {
        let kind = if pending_maps.is_empty() { Call::Unmap } else { Call::Map };
        let ok_batch = counted(kind, || super::umem::pool_gpu_only_batch(&batch_ops));
        let mut gpu_on_ranges = Vec::new();
        for run in pending_maps {
            if ok_batch {
                gpu_on_ranges.extend(run.iter().map(|op| (op.at, PAGE)));
            } else if let Some(first) = run.first() {
                tracing::warn!(address = format_args!("{:#x}", first.at), len = run.len() * PAGE, "pool pages not shown (GPU-only batched view)");
            }
            for op in run {
                done.push((op, ok_batch));
            }
        }
        boxon_gpu_vk::title_gpu_only_mapped_batch(&gpu_on_ranges, true);
    }
    let mut cpu_batch_ops = Vec::new();
    let mut pending_cpu_unmaps: Vec<Vec<Op>> = Vec::new();
    let mut pending_cpu_maps: Vec<Vec<Op>> = Vec::new();
    if !cpu_pool_unmaps.is_empty() {
        cpu_pool_unmaps.sort_by_key(|op| op.at);
        let cpu_unmap_ranges: Vec<(usize, usize)> = cpu_pool_unmaps.iter().map(|op| (op.at, PAGE)).collect();
        boxon_gpu_vk::title_umem_mapped_batch(&cpu_unmap_ranges, false);
        let mut iter = cpu_pool_unmaps.into_iter().peekable();
        while let Some(first) = iter.next() {
            let run_start = first.at;
            let mut run = vec![first];
            while iter.peek().is_some_and(|next| next.at == run_start + run.len() * PAGE) {
                run.push(iter.next().unwrap());
            }
            let run_len = run.len() * PAGE;
            super::viewspace::hidden(run_start, run_len);
            cpu_batch_ops.push(super::umem::pool_unmap_op(run_start, run_len));
            pending_cpu_unmaps.push(run);
        }
    }
    if !cpu_pool_maps.is_empty() {
        cpu_pool_maps.sort_by_key(|op| op.at);
        let cpu_had_ranges: Vec<(usize, usize)> =
            cpu_pool_maps.iter().filter(|op| op.had && op.pool).map(|op| (op.at, PAGE)).collect();
        boxon_gpu_vk::title_umem_mapped_batch(&cpu_had_ranges, false);
        let mut prepared = Vec::with_capacity(cpu_pool_maps.len());
        for op in cpu_pool_maps {
            if op.had && !op.pool && !counted(Call::Unmap, || hide(op.at, PAGE, false)) {
                done.push((op, false));
                continue;
            }
            if op.had && op.pool {
                super::viewspace::hidden(op.at, PAGE);
                if !in_proc {
                    let mut old = 0;
                    // SAFETY: `op.at` is a `PAGE`-sized private commit from `show_pool`.
                    if unsafe { VirtualProtect(op.at as *const c_void, PAGE, PAGE_NOACCESS, &mut old) } == 0 {
                        tracing::warn!(address = format_args!("{:#x}", op.at), error = %std::io::Error::last_os_error(), "pool pages protect failed");
                        super::umem::pool_hide(op.at, PAGE);
                        // SAFETY: revert the private commit back to a placeholder.
                        unsafe { VirtualFree(op.at as *mut c_void, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
                        done.push((op, false));
                        continue;
                    }
                }
            } else if !in_proc {
                // In-process Windows `umem` replaces the placeholder directly via `MapViewOfFile3`
                // and needs nothing here; under Wine the placeholder is replaced by a commit here.
                //
                // INVARIANT (#231): by here `op.at` is a `PAGE`-sized placeholder: `change` cut it out
                // (`split(op.at, PAGE)`), or took the hole that was one (`op.own`), or it was a one-page
                // view that `hide` turned back into one. A `VirtualFree(op.at, PAGE, MEM_PRESERVE_PLACEHOLDER)`
                // of a placeholder that is `PAGE` long changes nothing but costs a system call under
                // `PHYSICAL` for every pool page of every batch (in-process and Wine branches both had
                // it: about twice the splits and frees of U19's `4-9k` a second); it was removed, not
                // gated. Test: `a_page_long_placeholder_is_unchanged_by_a_second_release`.
                // SAFETY: `op.at` is a `PAGE`-sized placeholder.
                let at = unsafe {
                    VirtualAlloc2(
                        GetCurrentProcess(),
                        op.at as *const c_void,
                        PAGE,
                        MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                        PAGE_NOACCESS,
                        std::ptr::null_mut(),
                        0,
                    )
                } as usize;
                if at != op.at {
                    tracing::warn!(address = format_args!("{:#x}", op.at), len = PAGE, error = %std::io::Error::last_os_error(), "mapping pool pages failed (not a placeholder?)");
                    done.push((op, false));
                    continue;
                }
            }
            prepared.push(op);
        }
        let pool_off = |op: &Op| {
            let s = op.slice.as_ref().unwrap();
            s.section.pool.unwrap() + (s.index * PAGE) as u64
        };
        let mut iter = prepared.into_iter().peekable();
        while let Some(first) = iter.next() {
            let run_start = first.at;
            let run_pool_off = pool_off(&first);
            let mut run = vec![first];
            while iter.peek().is_some_and(|next| {
                next.at == run_start + run.len() * PAGE && pool_off(next) == run_pool_off + (run.len() * PAGE) as u64
            }) {
                run.push(iter.next().unwrap());
            }
            let run_len = run.len() * PAGE;
            super::viewspace::shown(run_start, run_len, run_pool_off);
            cpu_batch_ops.push(super::umem::pool_map_op(run_pool_off, run_len, run_start));
            pending_cpu_maps.push(run);
        }
    }
    if !cpu_batch_ops.is_empty() {
        let kind = if pending_cpu_maps.is_empty() { Call::Unmap } else { Call::Map };
        let ok_batch = counted(kind, || super::umem::pool_cpu_batch(&cpu_batch_ops, false));
        for run in pending_cpu_unmaps {
            for op in run {
                let freed = if in_proc {
                    ok_batch
                } else {
                    // SAFETY: a commit of ours over a placeholder; it becomes one again.
                    (unsafe { VirtualFree(op.at as *mut c_void, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) }) != 0
                };
                done.push((op, ok_batch && freed));
            }
        }
        let mut cpu_on_ranges = Vec::new();
        for run in pending_cpu_maps {
            if !ok_batch {
                if let Some(first) = run.first() {
                    tracing::warn!(address = format_args!("{:#x}", first.at), len = run.len() * PAGE, "pool pages not shown (CPU batched view)");
                }
                for op in run {
                    if op.had && op.pool {
                        super::umem::pool_hide(op.at, PAGE);
                    }
                    if !in_proc {
                        // SAFETY: revert the commit back to a placeholder.
                        unsafe { VirtualFree(op.at as *mut c_void, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
                    }
                    done.push((op, false));
                }
                continue;
            }
            for op in run {
                if in_proc {
                    cpu_on_ranges.push((op.at, PAGE));
                    done.push((op, true));
                } else {
                    let mut old = 0;
                    // SAFETY: the commit is in place and umem mapped the pool pages over it.
                    if unsafe { VirtualProtect(op.at as *const c_void, PAGE, PAGE_READWRITE, &mut old) } != 0 {
                        cpu_on_ranges.push((op.at, PAGE));
                        done.push((op, true));
                    } else {
                        super::umem::pool_hide(op.at, PAGE);
                        // SAFETY: revert the commit back to a placeholder.
                        unsafe { VirtualFree(op.at as *mut c_void, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
                        done.push((op, false));
                    }
                }
            }
        }
        boxon_gpu_vk::title_umem_mapped_batch(&cpu_on_ranges, true);
    }
    if !other.is_empty() {
        done.extend(pool::all(other));
    }
    let mut ok = true;
    let mut remapped_ranges: Vec<(usize, usize)> = Vec::new();
    let mut view_records: Vec<(usize, usize, usize, u64)> = Vec::new();
    {
        let mut shown = shown_mut();
        for (op, done) in done {
            match op.slice {
                Some(slice) if done => {
                    // As in `map`.
                    shown.note(op.at, PAGE, &slice);
                    remapped_ranges.push((op.at, PAGE));
                    view_records.push((op.at, PAGE, slice.section.handle as usize, (slice.index * PAGE) as u64));
                    physical.views.insert(op.at, (PAGE, slice));
                }
                None if op.had && done => {
                    physical.holes.insert(op.at, PAGE);
                }
                _ => {
                    // A page the host refused to show: its old page may be gone already (`Op::run`
                    // unmaps first), so the address can be left without one.
                    if !done && op.slice.is_some() {
                        super::umem::remap_failed(op.at, PAGE);
                    }
                    ok &= done;
                }
            }
        }
    }
    boxon_gpu_vk::title_memory_remapped_batch(&remapped_ranges);
    boxon_gpu_vk::title_memory_views_batch(&view_records);
    ok
}

/// The threads that do the system calls of [`change`].
mod pool {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use super::{Op, side_by_side};

    struct Batch {
        ops: Vec<(Op, AtomicBool)>,
        next: AtomicUsize,
        /// Ops not done yet.
        left: AtomicUsize,
        over: (Mutex<bool>, Condvar),
    }

    impl Batch {
        /// Does ops until none is left to begin.
        fn work(&self) {
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                let Some((op, done)) = self.ops.get(i) else {
                    return;
                };
                done.store(op.run(), Ordering::Release);
                if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    *self.over.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    self.over.1.notify_all();
                }
            }
        }
    }

    struct Pool {
        batches: Mutex<VecDeque<Arc<Batch>>>,
        more: Condvar,
    }

    fn pool() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        static STARTED: std::sync::Once = std::sync::Once::new();
        let pool = POOL.get_or_init(|| Pool { batches: Mutex::default(), more: Condvar::new() });
        STARTED.call_once(|| {
            let started = (1..super::asked_threads().unwrap_or(super::WIDE).max(side_by_side()))
                .filter(|i| std::thread::Builder::new().name(format!("mapping {i}")).spawn(|| serve(pool)).is_ok())
                .count();
            tracing::info!(started, "threads that map pages side by side (BOXON_MAP_THREADS=1: none)");
        });
        pool
    }

    fn serve(pool: &Pool) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: a plain call on our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
        let mut batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let Some(batch) = batches.front().cloned() else {
                batches = pool.more.wait(batches).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            if batch.next.load(Ordering::Relaxed) >= batch.ops.len() {
                // All begun: nobody needs to see it any more.
                if batches.front().is_some_and(|b| Arc::ptr_eq(b, &batch)) {
                    batches.pop_front();
                }
                continue;
            }
            drop(batches);
            batch.work();
            batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Runs `ops`; each with whether the host did it.
    pub(super) fn all(ops: Vec<Op>) -> Vec<(Op, bool)> {
        // Waking the others takes longer than a few quick calls.
        if ops.len() < 3 || side_by_side() <= 1 {
            return ops
                .into_iter()
                .map(|op| {
                    let done = op.run();
                    (op, done)
                })
                .collect();
        }
        let n = ops.len();
        let batch = Arc::new(Batch {
            ops: ops.into_iter().map(|op| (op, AtomicBool::new(false))).collect(),
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(n),
            over: Default::default(),
        });
        let pool = pool();
        pool.batches.lock().unwrap_or_else(|e| e.into_inner()).push_back(batch.clone());
        if n > side_by_side() {
            pool.more.notify_all();
        } else {
            (1..n).for_each(|_| pool.more.notify_one());
        }
        batch.work();
        let mut over = batch.over.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*over {
            over = batch.over.1.wait(over).unwrap_or_else(|e| e.into_inner());
        }
        drop(over);
        // No worker changes it any more (one may still hold it for a moment).
        batch
            .ops
            .iter()
            .map(|(op, done)| {
                let op = Op { at: op.at, slice: op.slice.clone(), had: op.had, own: op.own, pool: op.pool };
                (op, done.load(Ordering::Acquire))
            })
            .collect()
    }
}

/// Maps multiple consecutive-slice runs, batching pool runs in one Wine->Unix call.
fn map_runs(physical: &mut Physical, runs: Vec<(usize, usize, Slice)>, fail_end: usize) -> bool {
    if runs.is_empty() {
        return true;
    }
    let all_pool = runs.iter().all(|(_, _, s)| s.section.pool.is_some());
    if runs.len() > 1 && all_pool {
        let all_gpu = runs.iter().all(|&(at, len, _)| gpu_only_space(at, len));
        let none_gpu = runs.iter().all(|&(at, len, _)| !gpu_only_touched(at, len));
        if all_gpu {
            let mut batch_ops = Vec::with_capacity(runs.len());
            for &(at, len, ref slice) in &runs {
                let off = slice.section.pool.unwrap() + (slice.index * PAGE) as u64;
                super::viewspace::shown(at, len, off);
                batch_ops.push(super::umem::gpu_only_map_op(off, len, at));
            }
            if !counted(Call::Map, || super::umem::pool_gpu_only_batch(&batch_ops)) {
                super::umem::remap_failed(runs[0].0, fail_end - runs[0].0);
                return false;
            }
            let mut gpu_ranges = Vec::with_capacity(runs.len());
            let mut view_records = Vec::with_capacity(runs.len());
            {
                let mut shown = shown_mut();
                for (at, len, slice) in runs {
                    slice.section.mark_committed(slice.index, len);
                    physical.holes.remove(&at);
                    gpu_ranges.push((at, len));
                    shown.note(at, len, &slice);
                    view_records.push((at, len, slice.section.handle as usize, (slice.index * PAGE) as u64));
                    physical.views.insert(at, (len, slice));
                }
            }
            boxon_gpu_vk::title_gpu_only_mapped_batch(&gpu_ranges, true);
            boxon_gpu_vk::title_memory_remapped_batch(&gpu_ranges);
            boxon_gpu_vk::title_memory_views_batch(&view_records);
            return true;
        }
        if none_gpu {
            let in_proc = boxon_gpu_vk::unixgate::use_in_process();
            let mut prepared = Vec::with_capacity(runs.len());
            let mut batch_ops = Vec::with_capacity(runs.len());
            for (at, len, slice) in runs {
                physical.holes.remove(&at);
                if in_proc {
                    // INVARIANT (#546): In-process native Windows `umem` splits/coalesces and
                    // replaces the placeholder directly inside `VmTracker::take_placeholder` +
                    // `MapViewOfFile3`; do not call `VirtualFree(..., MEM_PRESERVE_PLACEHOLDER)`
                    // here behind `VmTracker`'s back.
                } else {
                    // SAFETY: splits and replaces a placeholder as in `show_pool`.
                    let mapped_at = unsafe {
                        VirtualFree(at as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                        VirtualAlloc2(
                            GetCurrentProcess(),
                            at as *const c_void,
                            len,
                            MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                            PAGE_NOACCESS,
                            std::ptr::null_mut(),
                            0,
                        )
                    } as usize;
                    if mapped_at != at {
                        tracing::warn!(address = format_args!("{at:#x}"), len, error = %std::io::Error::last_os_error(), "mapping pool pages failed (not a placeholder?)");
                        for (pat, plen, _) in prepared {
                            // SAFETY: revert prior commits in this batch back to placeholders.
                            unsafe { VirtualFree(pat as *mut c_void, plen, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
                        }
                        super::umem::remap_failed(at, fail_end - at);
                        return false;
                    }
                }
                let off = slice.section.pool.unwrap() + (slice.index * PAGE) as u64;
                super::viewspace::shown(at, len, off);
                batch_ops.push(super::umem::pool_map_op(off, len, at));
                prepared.push((at, len, slice));
            }
            if !counted(Call::Map, || super::umem::pool_cpu_batch(&batch_ops, false)) {
                let first_at = prepared[0].0;
                if !in_proc {
                    for (at, len, _) in prepared {
                        // SAFETY: revert the commit back to a placeholder.
                        unsafe { VirtualFree(at as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
                    }
                }
                super::umem::remap_failed(first_at, fail_end - first_at);
                return false;
            }
            let mut mapped_ranges = Vec::with_capacity(prepared.len());
            let mut view_records = Vec::with_capacity(prepared.len());
            for (idx, (at, len, slice)) in prepared.iter().enumerate() {
                if !in_proc {
                    let mut old = 0;
                    // SAFETY: the commit is in place and umem mapped the pool pages over it.
                    if unsafe { VirtualProtect(*at as *const c_void, *len, PAGE_READWRITE, &mut old) } == 0 {
                        tracing::warn!(address = format_args!("{:#x}", *at), len = *len, error = %std::io::Error::last_os_error(), "pool pages protect failed");
                        for &(rat, rlen, _) in &prepared[idx..] {
                            super::umem::pool_hide(rat, rlen);
                            // SAFETY: revert the commit back to a placeholder.
                            unsafe { VirtualFree(rat as *mut c_void, rlen, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
                        }
                        if !mapped_ranges.is_empty() {
                            {
                                let mut shown = shown_mut();
                                for (pat, plen, pslice) in &prepared[..idx] {
                                    shown.note(*pat, *plen, pslice);
                                }
                            }
                            boxon_gpu_vk::title_umem_mapped_batch(&mapped_ranges, true);
                            boxon_gpu_vk::title_memory_remapped_batch(&mapped_ranges);
                            boxon_gpu_vk::title_memory_views_batch(&view_records);
                        }
                        super::umem::remap_failed(*at, fail_end - *at);
                        return false;
                    }
                }
                let _ = idx;
                slice.section.mark_committed(slice.index, *len);
                mapped_ranges.push((*at, *len));
                view_records.push((*at, *len, slice.section.handle as usize, (slice.index * PAGE) as u64));
                physical.views.insert(*at, (*len, slice.clone()));
            }
            {
                let mut shown = shown_mut();
                for (at, len, slice) in &prepared {
                    shown.note(*at, *len, slice);
                }
            }
            boxon_gpu_vk::title_umem_mapped_batch(&mapped_ranges, true);
            boxon_gpu_vk::title_memory_remapped_batch(&mapped_ranges);
            boxon_gpu_vk::title_memory_views_batch(&view_records);
            return true;
        }
    }
    for (at, len, slice) in runs {
        if !map(physical, at, len, slice) {
            super::umem::remap_failed(at, fail_end - at);
            return false;
        }
    }
    true
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    let own = physical.holes.remove(&base) == Some(len) && lean();
    if !show(base, len, &slice, own) {
        return false;
    }
    // Noted before the GPU side is told: bytes DirectStorage put in earlier,
    // without notice at these addresses ([`pages_written`]), are there by
    // the time the copies of them go.
    shown_mut().note(base, len, &slice);
    // New contents, read-write: the GPU side's copies no longer guard it.
    boxon_gpu_vk::title_memory_remapped(base, len);
    // What the range shows now, for the GPU side's in-place census.
    boxon_gpu_vk::title_memory_view(base, len, slice.section.handle as usize, (slice.index * PAGE) as u64);
    physical.views.insert(base, (len, slice));
    true
}

/// Whether [`change`] must pre-split each 64 KiB page out of its enclosing placeholder before
/// mapping (`#546`).
///
/// INVARIANT (#546): Returns `false` for `umem` pool views that are GPU-only (no CPU view) or run
/// through in-process native Windows `umem` (`in_process == true`), where
/// `umem::os_win::VmTracker::take_placeholder` splits/coalesces the coalesced multi-page run
/// directly before `MapViewOfFile3`.
#[inline]
const fn needs_page_placeholder_split(is_pool: bool, gpu_only: bool, in_process: bool) -> bool {
    !(is_pool && (gpu_only || in_process))
}

/// Cuts `[base, base + len)` out of the placeholder it is in (which fails
/// harmlessly when the range is the whole placeholder).
fn split(base: usize, len: usize) {
    // SAFETY: acts only on a placeholder.
    counted(Call::Split, || unsafe {
        VirtualFree(
            base as *mut c_void,
            len,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        )
    });
}

/// The system calls of [`map`]; `own`: the placeholder at `base` is `len`
/// long already.
fn show(base: usize, len: usize, slice: &Slice, own: bool) -> bool {
    if let Some(pool) = slice.section.pool {
        let ok = counted(Call::Map, || show_pool(base, len, pool + (slice.index * PAGE) as u64));
        if ok {
            slice.section.mark_committed(slice.index, len);
        }
        return ok;
    }
    let map_view = || {
        // SAFETY: maps the section over a placeholder; acts only on one.
        counted(Call::Map, || unsafe {
            MapViewOfFile3(
                slice.section.handle,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        })
    };
    let mut view = if own { map_view() } else { MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() } };
    if view.Value as usize != base {
        split(base, len);
        view = map_view();
    }
    if view.Value as usize != base {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "mapping physical pages failed (not a placeholder?)"
        );
        return false;
    }
    if !slice.section.commit_shown(slice.index, base, len) {
        // SAFETY: the view just mapped, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return false;
    }
    true
}

/// [`map`] of pages of umem's pool (`BOXON_UMEM_POOL=1`), from pool offset
/// `offset` on. Not a view of the section: Wine's would show the section's
/// own pages, readable by the title's threads before umem's are over them.
/// The placeholder becomes a private commit, no access until umem's pages are
/// there, then read-write (a fault in between waits for the change).
fn show_pool(base: usize, len: usize, offset: u64) -> bool {
    if gpu_only_space(base, len) {
        // A view in a GPU-only space: the GPU's mapping alone ([`gpu_only_space`]). No Wine call: the
        // placeholder stays as it is, and no CPU mapping is made.
        super::viewspace::shown(base, len, offset);
        if !super::umem::pool_show_gpu_only(offset, len, base) {
            tracing::warn!(address = format_args!("{base:#x}"), len, "pool pages not shown (GPU-only view)");
            return false;
        }
        boxon_gpu_vk::title_gpu_only_mapped(base, len, true);
        return true;
    }
    if boxon_gpu_vk::unixgate::use_in_process() {
        // INVARIANT (#546): Native Windows `umem` (`VmTracker::take_placeholder` +
        // `MapViewOfFile3(..., MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE)`) owns placeholder
        // split/coalesce for pool views; do not pre-split behind `VmTracker`'s back.
        super::viewspace::shown(base, len, offset);
        if !super::umem::pool_show(offset, len, base) {
            tracing::warn!(address = format_args!("{base:#x}"), len, "pool pages not shown");
            return false;
        }
        boxon_gpu_vk::title_umem_mapped(base, len, true);
        return true;
    }
    // SAFETY: splits the placeholder around the range (failing harmlessly
    // when the range is the whole placeholder), then replaces it; both act
    // only on placeholders.
    let at = unsafe {
        VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        VirtualAlloc2(
            GetCurrentProcess(),
            base as *const c_void,
            len,
            MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        )
    } as usize;
    if at != base {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "mapping pool pages failed (not a placeholder?)"
        );
        return false;
    }
    let mut old = 0;
    super::viewspace::shown(base, len, offset);
    let shown = super::umem::pool_show(offset, len, base)
        // SAFETY: the commit just made; Wine opens umem's mapping over it.
        && unsafe { VirtualProtect(base as *const c_void, len, PAGE_READWRITE, &mut old) } != 0;
    if !shown {
        tracing::warn!(address = format_args!("{base:#x}"), len, error = %std::io::Error::last_os_error(), "pool pages not shown");
        super::umem::pool_hide(base, len);
        // SAFETY: the commit just made, back to a placeholder.
        unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
        return false;
    }
    // Private memory as far as Windows says: watched by the guards like a view.
    boxon_gpu_vk::title_umem_mapped(base, len, true);
    true
}

/// Takes the view at `at` (`len` bytes) away, back to a placeholder: a view
/// of a section, or pool pages ([`show_pool`]), umem's first.
fn hide(at: usize, len: usize, pool: bool) -> bool {
    if pool && gpu_only_space(at, len) {
        // A GPU-only view ([`show_pool`]): only umem's GPU mapping goes; Wine's placeholder was never touched.
        boxon_gpu_vk::title_gpu_only_mapped(at, len, false);
        super::viewspace::hidden(at, len);
        super::umem::pool_hide(at, len);
        return true;
    }
    if pool {
        boxon_gpu_vk::title_umem_mapped(at, len, false);
        super::viewspace::hidden(at, len);
        super::umem::pool_hide(at, len);
        if boxon_gpu_vk::unixgate::use_in_process() {
            // In-process Windows `umem` already restored the placeholder via `UnmapViewOfFile2(..., MEM_PRESERVE_PLACEHOLDER)`.
            return true;
        }
        // SAFETY: a commit of ours over a placeholder; it becomes one again.
        return unsafe { VirtualFree(at as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } != 0;
    }
    // SAFETY: a view we mapped; it becomes a placeholder again.
    let gone = unsafe {
        UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }, MEM_PRESERVE_PLACEHOLDER)
    };
    gone != 0
}

/// Whether `[base, base + len)` lies in one of the title's GPU-only view spaces (console protection 0x800:
/// the console's CPU has no access there, viewspace.rs). A pool view there gets the GPU's mapping alone
/// ([`show_pool`]): no CPU mapping, no Wine call. Every page-mapping copy destination of
/// GPU-only spaces avoids CPU mappings and five host
/// calls under the process's address-space lock. What can still reach such a page:
/// - the title's CPU code: it faults on the console too; here the access faults on the placeholder and
///   goes to the crash reporter (rule 32: loud, never mapped);
/// - our emulation of GPU and DMA writes (DirectStorage address destinations, the GPU's timestamp
///   writes): through [`write_title`], the one entry point, which writes through the pool window;
/// - our CPU reads of GPU wait values (vkback `peek_small`): from umem's backing (`read_backing`);
/// - kernel writes the title asks for (ReadFile into such a page): refused by the kernel, as on the
///   console; files.rs names them (rule 32).
///
/// A range across two spaces is not GPU-only (title reservations do not overlap).
pub(crate) fn gpu_only_space(base: usize, len: usize) -> bool {
    use super::viewspace::{GPU_ONLY, class_at};
    len != 0 && class_at(base) == GPU_ONLY && class_at(base + len - 1) == GPU_ONLY
}

/// Whether any of `[at, at + len)` is in a GPU-only view space (either end: reservations do not overlap,
/// so a range reaching into one has an end in it).
pub(crate) fn gpu_only_touched(at: usize, len: usize) -> bool {
    use super::viewspace::{GPU_ONLY, class_at};
    len != 0 && (class_at(at) == GPU_ONLY || class_at(at + len - 1) == GPU_ONLY)
}

/// The one entry point for our writes of title memory that emulate a GPU or DMA write (DirectStorage
/// address destinations, the GPU's timestamps): writes `data` at title address `at`, through the pool
/// window where the address shows a GPU-only pool view ([`gpu_only_space`], nothing mapped for the
/// CPU), in place elsewhere. False if a GPU-only address shows no page (nothing written there).
pub(crate) fn write_title(at: usize, data: &[u8]) -> bool {
    let mut done = 0;
    let mut ok = true;
    while done < data.len() {
        let a = at + done;
        let n = (PAGE - a % PAGE).min(data.len() - done);
        let target = if gpu_only_space(a, n) {
            let slice = physical_timed(Role::Other).slice_at(a).filter(|s| s.section.pool.is_some());
            match slice.and_then(|s| s.section.window(s.index, 1)) {
                Some(w) => Some(w + a % PAGE),
                None => {
                    crate::loud::fail("write into a GPU-only address that shows no pool page (not written)", || format!("at {a:#x}, {n} bytes"));
                    ok = false;
                    None
                }
            }
        } else {
            Some(a)
        };
        if let Some(t) = target {
            // SAFETY: the pool window's committed bytes of that page, or a title address that is CPU-mapped
            // (not GPU-only); the title's other uses race as on the console.
            unsafe { std::ptr::copy_nonoverlapping(data[done..].as_ptr(), t as *mut u8, n) };
        }
        done += n;
    }
    ok
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        return true;
    }
    commit_refused(len, "physical pages", std::io::Error::last_os_error());
    false
}

/// Reports memory the host would not give: at the Windows commit limit to
/// `crashes.log`, since the title usually faults soon after on the null it
/// gets; otherwise as a warning.
fn commit_refused(len: usize, what: &str, error: std::io::Error) {
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        boxon_loader::log_crash(&commit_limit_message(
            len,
            what,
            &error,
            queried.then_some(&info),
        ));
    } else {
        tracing::warn!(len, %error, "committing {what} failed");
    }
}

fn commit_limit_message(
    len: usize,
    what: &str,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "Boxon: Windows commit limit reached while committing {len} bytes of {what}: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    if hit.len() <= 1 {
        for at in hit {
            let Some((size, slice)) = physical.views.remove(&at) else {
                continue;
            };
            shown_mut().forget(at, size, &slice);
            if at < base || at + size > end {
                boxon_gpu_vk::title_memory_splitting(at, size);
            }
            boxon_gpu_vk::title_memory_unmapping(at, size);
            let gone = counted(Call::Unmap, || hide(at, size, slice.section.pool.is_some()));
            if gone && at >= base && at + size <= end {
                physical.holes.insert(at, size);
            }
            if at < base {
                map(physical, at, base - at, slice.clone());
            }
            if at + size > end {
                let index = slice.index + (end - at) / PAGE;
                map(physical, end, at + size - end, Slice { index, ..slice });
            }
        }
        return;
    }

    let mut gpu_pool = Vec::new();
    let mut cpu_pool = Vec::new();
    let mut non_pool = Vec::new();
    let mut overhangs = Vec::new();
    let mut unmapping_ranges = Vec::with_capacity(hit.len());
    let mut to_forget = Vec::with_capacity(hit.len());
    for at in hit {
        let Some((size, slice)) = physical.views.remove(&at) else {
            continue;
        };
        if at < base || at + size > end {
            boxon_gpu_vk::title_memory_splitting(at, size);
            overhangs.push((at, size, slice.clone()));
        }
        unmapping_ranges.push((at, size));
        let is_pool = slice.section.pool.is_some();
        to_forget.push((at, size, slice));
        if is_pool {
            if gpu_only_space(at, size) {
                gpu_pool.push((at, size));
            } else {
                cpu_pool.push((at, size));
            }
        } else {
            non_pool.push((at, size));
        }
    }
    {
        let mut shown = shown_mut();
        for (at, size, slice) in to_forget {
            shown.forget(at, size, &slice);
        }
    }
    boxon_gpu_vk::title_memory_unmapping_batch(&unmapping_ranges);
    let push_unmap = |ops: &mut Vec<super::umem::GpuPoolOp>, at: usize, size: usize| {
        let op = super::umem::pool_unmap_op(at, size);
        if let Some(last) = ops.last_mut()
            && (last.at as usize) + (last.len as usize) == at
        {
            last.len += op.len;
        } else {
            ops.push(op);
        }
    };
    if !gpu_pool.is_empty() {
        boxon_gpu_vk::title_gpu_only_mapped_batch(&gpu_pool, false);
        let mut ops = Vec::new();
        for &(at, size) in &gpu_pool {
            super::viewspace::hidden(at, size);
            push_unmap(&mut ops, at, size);
        }
        let _ = counted(Call::Unmap, || super::umem::pool_gpu_only_batch(&ops));
        for (at, size) in gpu_pool {
            if at >= base && at + size <= end {
                physical.holes.insert(at, size);
            }
        }
    }
    if !cpu_pool.is_empty() {
        boxon_gpu_vk::title_umem_mapped_batch(&cpu_pool, false);
        let in_proc = boxon_gpu_vk::unixgate::use_in_process();
        let mut ops = Vec::new();
        for &(at, size) in &cpu_pool {
            super::viewspace::hidden(at, size);
            push_unmap(&mut ops, at, size);
        }
        let ok_batch = counted(Call::Unmap, || super::umem::pool_cpu_batch(&ops, false));
        for (at, size) in cpu_pool {
            let gone = if in_proc {
                ok_batch
            } else {
                // SAFETY: a commit of ours over a placeholder; it becomes one again.
                (unsafe { VirtualFree(at as *mut c_void, size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) }) != 0
            };
            if gone && at >= base && at + size <= end {
                physical.holes.insert(at, size);
            }
        }
    }
    for (at, size) in non_pool {
        let gone = counted(Call::Unmap, || hide(at, size, false));
        if gone && at >= base && at + size <= end {
            physical.holes.insert(at, size);
        }
    }
    for (at, size, slice) in overhangs {
        if at < base {
            map(physical, at, base - at, slice.clone());
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            map(physical, end, at + size - end, Slice { index, ..slice });
        }
    }
}

/// The oldest layout we know; newer titles pass other flag values (e.g.
/// `0x20000001`) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The working-set figures for the title's memory (#223): its budget
/// ([`boxon_gpu_vk::console::Console::title_memory`], less what it handed to the
/// system with [`XMemTransferMemory`]) and what *it* uses of it, counted by
/// [`super::budget`] at its own allocations: `gpu_optimal_used` the fast class,
/// `title_used` both classes together (the limit covers both). The host
/// process's memory (our heaps, the driver's, caches) is not in them. No tools
/// memory: production console memory profile.
///
/// `which` does not change what is filled: the values titles pass (the
/// original 0, newer ones such as `0x2000_0001`) select no other layout than
/// the leading fields of [`WorkingSet`], and tools and kernel-pool fields stay 0.
///
/// INVARIANT (#223): the figures come from `budget` alone, never from
/// `K32GetProcessMemoryInfo`; the limit from `Console::title_memory`, the one
/// source `IDXGIAdapter::GetDesc` reads too.
pub extern "system" fn XMemGetWorkingSetStatistics(which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let (gpu_optimal, standard) = boxon_gpu_vk::console::current().title_memory();
    let (gpu_optimal_used, standard_used) = budget::global().used();
    let stats = WorkingSet {
        title_limit: (gpu_optimal + standard).saturating_sub(TRANSFERRED.load(Ordering::Relaxed)),
        title_used: gpu_optimal_used.saturating_add(standard_used),
        gpu_optimal_limit: gpu_optimal,
        gpu_optimal_used,
        ..Default::default()
    };
    // What the title is told, logged at the first asking and at every 1,024th.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            gpu_optimal_used_mb = stats.gpu_optimal_used >> 20,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system: it lowers the
/// limit [`XMemGetWorkingSetStatistics`] reports and leaves use alone (the title frees what
/// it hands over through the calls `budget` counts). The other
/// transfers involve tools memory, which a standard console profile has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = boxon_gpu_vk::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

/// The title's own `VirtualFree`. What the GPU side noted of the memory goes
/// first: the address may be other memory's the moment it is free.
pub(crate) extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    // Splitting and joining placeholders changes nothing they show.
    const MEM_DECOMMIT: u32 = 0x4000;
    // In a reservation committed whole: a decommit zeroes the pages, as
    // committing them again would show them; a release forgets it.
    if commit_whole() && kind & (MEM_DECOMMIT | MEM_RELEASE) != 0 {
        let at = address as usize;
        let mut whole = committed_whole();
        let found = whole.range(..=at).next_back().map(|(&base, &bytes)| (base, bytes)).filter(|&(base, bytes)| at < base + bytes);
        if let Some((base, bytes)) = found {
            if kind & MEM_RELEASE != 0 {
                whole.remove(&base);
                super::umem::free_range(base, 0, true);
            } else {
                let end = if size == 0 { base + bytes } else { at.saturating_add(size).min(base + bytes) };
                drop(whole);
                // SAFETY: committed read-write memory of the title's, which
                // it gives up.
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, end - at) };
                // It is no longer the title's use, though the host keeps the pages (#223).
                let _ = budget::global().decommit(at, end - at);
                return 1;
            }
        }
    }
    if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
        if kind & MEM_RELEASE != 0 {
            // A reservation umem backs from its commit at once (`XMemVirtualAlloc` with
            // MEM_COMMIT, e.g. `XMemAllocDefault`'s GPU memory types) gives its buffer object back;
            // nothing for other addresses (`free_range` looks up blocks by their start).
            super::umem::free_range(address as usize, 0, true);
        }
        boxon_gpu_vk::title_memory_freed(address as usize, size);
    }
    // INVARIANT (#223): uncounted before the host frees, as the GPU side's notes are:
    // the address may be another allocation's the moment it is free, and its counting
    // must not be undone by ours. A refused free gives the bytes back.
    let removed = if kind & MEM_COALESCE_PLACEHOLDERS != 0 {
        None // placeholders hold no commit
    } else if kind & MEM_RELEASE != 0 && kind & MEM_PRESERVE_PLACEHOLDER == 0 && size == 0 {
        Some(budget::global().release(address as usize))
    } else if kind & (MEM_DECOMMIT | MEM_RELEASE) != 0 {
        // A decommit, or a release that keeps its placeholder: the range stops being committed.
        Some(budget::global().decommit(address as usize, size))
    } else {
        None
    };
    // SAFETY: the title's own arguments.
    let freed = unsafe { VirtualFree(address, size, kind) };
    if let Some(removed) = removed.filter(|_| freed == 0) {
        budget::global().restore(removed);
    }
    freed
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll", "kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports: vec![
            crate::HleExport { name: "VirtualFree", address: title_virtual_free as *const () as usize },
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPU-only test follows the title's reservation class (0x800 bit); `write_title`
    /// writes in place outside GPU-only spaces, and refuses (loud, nothing written) a GPU-only address that
    /// shows no pool page instead of touching an address with no CPU mapping.
    #[test]
    fn write_title_routes_by_view_space() {
        // A GPU-only space nobody maps (never touched: an access there would fault).
        let gpu = 0x7e00_0000_0000usize;
        super::super::viewspace::reserved(gpu, 1 << 30, 0x801);
        assert!(gpu_only_space(gpu, PAGE) && gpu_only_space(gpu + (1 << 30) - PAGE, PAGE));
        assert!(!gpu_only_space(gpu + (1 << 30) - PAGE, 2 * PAGE), "a range leaving the space is not GPU-only");
        assert!(gpu_only_touched(gpu - PAGE, 2 * PAGE));
        assert!(!write_title(gpu + 8, &[1, 2, 3, 4]), "no pool page shown there: refused");
        // Ordinary memory (no title reservation): written in place.
        let mut buf = vec![0u8; 3 * PAGE];
        let at = buf.as_mut_ptr() as usize;
        assert!(!gpu_only_touched(at, buf.len()));
        let data: Vec<u8> = (0..PAGE + 100).map(|i| i as u8).collect();
        assert!(write_title(at + 50, &data));
        assert_eq!(&buf[50..50 + data.len()], &data[..]);
    }

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    #[test]
    fn title_memory_stays_within_the_title_window() {
        // Every 64-bit request: no field (40 bits on the console), and fields 1..=7.
        for field in 0..8u64 {
            let (lowest, highest) = address_range(field << 12);
            assert_eq!(lowest, 1 << 32);
            assert!(highest < 1 << TITLE_TOP_BITS, "field {field}: highest {highest:#x}");
        }
        // 32-bit requests keep the low 4 GiB.
        assert_eq!(address_range(ADDRESS_32BIT), (0, u32::MAX as usize));
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    /// umem under Wine, with the unix library in `UMEM_TEST_SO`: GPU-attribute
    /// allocations get buffer objects, CPU-only ones do not, and a release gives them back.
    #[test]
    fn umem_backs_gpu_allocations() {
        let Ok(so) = std::env::var("UMEM_TEST_SO") else { return };
        // SAFETY: before any other thread reads the environment.
        unsafe {
            std::env::set_var("BOXON_UMEM_SO", so);
        }
        if !on_wine() {
            return;
        }
        let mut taken = Vec::new();
        for (attr, backed) in [(0x2004u32, true), (0x2404, true), (0x801, true), (0x4, false)] {
            let p = XMemVirtualAlloc(std::ptr::null_mut(), 2 * MIB, MEM_RESERVE, GRAPHICS, attr);
            assert!(!p.is_null());
            // SAFETY: committed read-write by commit_whole, whatever the console protection.
            unsafe {
                p.cast::<u32>().write_volatile(0x1234_5678);
                p.cast::<u8>().add(MIB).cast::<u32>().write_volatile(0xabcd);
                assert_eq!(p.cast::<u32>().read_volatile(), 0x1234_5678);
            }
            let (blocks, _) = crate::modules::vk_hle::umem::totals();
            taken.push((p, backed, blocks));
        }
        let counts: Vec<u64> = taken.iter().map(|t| t.2).collect();
        assert_eq!(counts, [1, 2, 3, 3], "three GPU allocations were taken, the CPU-only one not");
        for (p, _, _) in &taken {
            assert_eq!(title_virtual_free(*p, 0, MEM_RELEASE), 1);
        }
        assert_eq!(crate::modules::vk_hle::umem::totals().0, 0);
    }

    /// An aligned block costs the host heap its size and the alignment
    /// once: the block is the heap's own (16-aligned), not one the host
    /// allocator padded for the alignment again.
    #[test]
    fn aligned_blocks_are_padded_once() {
        use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapSize};
        for (field, align) in [(0, 16usize), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT;
            let p = XMemAllocDefault(1000, attributes);
            assert_eq!(p as usize % align, 0);
            // SAFETY: (both) the header below the block we just made.
            let [size, packed] = unsafe { p.cast::<u8>().sub(HEADER).cast::<[usize; 2]>().read() };
            let offset = packed & ((1 << ALIGN_LOG2_AT) - 1);
            assert_eq!(size, 1000, "the header keeps the title's size (#223)");
            assert_eq!(1usize << (packed >> ALIGN_LOG2_AT), align);
            assert!(HEADER <= offset && offset <= align, "{offset}");
            // SAFETY: the host block, a block of the process heap.
            let heap = unsafe { HeapSize(GetProcessHeap(), 0, p.cast::<u8>().sub(offset).cast()) };
            assert_eq!(heap, 1000 + align, "align {align}");
            XMemFreeDefault(p, attributes);
        }
    }

    /// Graphics and physical memory types come from `XMemVirtualAlloc`:
    /// aligned, writable, write-watched for the GPU side, within the range
    /// the console keeps title memory in, and released by `XMemFreeDefault`;
    /// `XALLOC_MEMTYPE_HEAP_CACHEABLE` still comes from the heap.
    #[test]
    fn memory_types_are_gpu_memory_but_the_cacheable_heap() {
        assert_eq!(memory_type_protection(0), PAGE_READWRITE);
        // Write-combined types like the title's own 0x2404 heaps, the others GPU-cached 0x2004.
        for t in [1, 3, 4, 8] {
            assert_eq!(memory_type_protection(t), 0x2404, "type {t}");
        }
        for t in [2, 5, 6, 7, 9, 10] {
            assert_eq!(memory_type_protection(t), 0x2004, "type {t}");
        }
    }

    #[test]
    fn memtype_7_audio_dsp_memory_is_cpu_cached_gpu_memory_310() {
        // INVARIANT (#310): audio DSP allocations (`memtype=7`) must be GPU-visible
        // cached GTT (`0x2004`), never write-combined VRAM (`0x2404`).
        const GPU_CACHED: u32 = 0x2000;
        const WRITE_COMBINE: u32 = 0x400;
        let prot = memory_type_protection(7);
        assert_eq!(prot, PAGE_READWRITE | GPU_CACHED);
        assert_eq!(prot & WRITE_COMBINE, 0);
    }

    #[test]
    fn graphics_memory_types_are_title_graphics_memory() {
        let reserved = |p: *mut c_void| virtual_blocks().contains(&(p as usize));
        let watched = |p: *mut c_void, size: usize| {
            let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
            // SAFETY: room for `count` addresses.
            let ok = unsafe {
                windows_sys::Win32::System::Memory::GetWriteWatch(
                    0,
                    p,
                    size,
                    found.as_mut_ptr().cast(),
                    &mut count,
                    &mut granularity,
                )
            };
            ok == 0 && count > 0
        };
        // Write-combined, GPU uncached, physical uncached; 16 bytes, 512
        // KiB and 64 KiB aligned; the last in 2 MiB pages.
        for (memory_type, alignment, page_size) in [(0x1, 0x4, 0), (0xA, 0x13, 0), (0x9, 0x10, 2)] {
            let attributes = memory_type << MEMORY_TYPE_SHIFT
                | alignment << ALIGNMENT_SHIFT
                | page_size << PAGE_SIZE_SHIFT;
            let p = XMemAllocDefault(3000, attributes);
            assert!(!p.is_null(), "type {memory_type:#x}");
            assert_eq!(p as usize % (1 << alignment), 0, "type {memory_type:#x}");
            if page_size == 2 {
                assert_eq!(p as usize % (2 * MIB), 0, "2 MiB pages");
            }
            let (lowest, highest) = address_range(GRAPHICS);
            assert!((lowest..highest).contains(&(p as usize)), "{p:p}");
            let info = query(p);
            assert_eq!((info.host.State, info.host.AllocationBase), (MEM_COMMIT, p));
            assert_eq!(info.flags, GRAPHICS);
            // SAFETY: 3000 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 3000) };
            // INVARIANT (#245): when `umem` backs a `GRAPHICS` allocation (`commit_range`),
            // it replaces the host VMA with a GPU BO mapping and registers `title_umem_mapped`
            // so the guards watch it instead of kernel `MEM_WRITE_WATCH` (`GetWriteWatch`).
            if !super::super::umem::backs(p as usize) {
                assert!(watched(p, 3000), "write-watched");
            }
            assert!(reserved(p));
            // Released whatever attributes the free names.
            XMemFreeDefault(p, 0);
            assert!(!reserved(p));
        }
        let heap = XMemAllocDefault(3000, 0x4 << ALIGNMENT_SHIFT);
        assert!(!heap.is_null() && !reserved(heap));
        assert_ne!(query(heap).host.AllocationBase, heap, "inside a heap block");
        XMemFreeDefault(heap, 0x4 << ALIGNMENT_SHIFT);
        // No alignment past 512 KiB is named; past 2 MiB is refused.
        assert!(XMemAllocDefault(16, 1 << MEMORY_TYPE_SHIFT | 0x16 << ALIGNMENT_SHIFT).is_null());
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        assert_eq!(watched, 0);
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        // `XMEM_2MB_ALIGN` with 4 KiB pages: aligned all the same, each time.
        for _ in 0..8 {
            let p = XMemVirtualAlloc(
                std::ptr::null_mut(),
                64 << 10,
                MEM_RESERVE | MEM_COMMIT,
                GRAPHICS | ALIGN_2M,
                PAGE_READWRITE,
            );
            assert!(!p.is_null());
            assert_eq!(p as usize % (2 * MIB), 0, "{p:p}");
            // SAFETY: our own reservation.
            assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        }
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = boxon_gpu_vk::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    fn stats() -> WorkingSet {
        let mut w = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut w), 1);
        w
    }

    /// The class the current console puts GPU-reachable memory in.
    fn gpu_class_is_fast() -> bool {
        boxon_gpu_vk::console::current().title_memory().0 > 0
    }

    /// #223: the limit and the use come from the console budget and the title's own
    /// allocations; the host process (here: a large touched `Vec`) does not move them.
    #[test]
    fn working_set_ignores_host_allocations_and_reports_the_console_limit() {
        let before = stats();
        let (fast, standard) = boxon_gpu_vk::console::current().title_memory();
        // (`transfers_shrink_the_title_budget` may have handed some to the system.)
        assert!(before.title_limit <= fast + standard);
        assert_eq!(before.gpu_optimal_limit, fast);
        assert_eq!((before.title_used, before.gpu_optimal_used), (0, 0));
        let host = vec![0xa5u8; 64 * MIB];
        std::hint::black_box(&host);
        let during = stats();
        assert_eq!((during.title_used, during.gpu_optimal_used), (0, 0));
        drop(host);
        // Series S: 8,000 MiB through the same figure the adapter reports.
        assert_eq!(
            boxon_gpu_vk::console::Console::SeriesS.title_memory(),
            (0, 8_000 * MIB)
        );
    }

    /// #223: heap blocks count their requested size and uncount it when freed, whatever the
    /// alignment padding the host block carries.
    #[test]
    fn heap_blocks_count_the_requested_size() {
        let mut blocks = Vec::new();
        for (field, size) in [(0u64, 1000usize), (0xc, 5000), (0x10, 70_000)] {
            let attributes = field << ALIGNMENT_SHIFT;
            blocks.push((XMemAlloc(size, attributes), attributes));
        }
        assert_eq!((stats().title_used, stats().gpu_optimal_used), (76_000, 0), "heap is standard memory");
        for (p, attributes) in blocks {
            XMemFree(p, attributes);
        }
        assert_eq!(stats().title_used, 0);
    }

    /// #223: graphics memory types come from `XMemVirtualAlloc`: counted in whole pages in the
    /// console's class for GPU memory, uncounted by `XMemFreeDefault`.
    #[test]
    fn default_virtual_blocks_count_and_free() {
        let attributes = 2u64 << MEMORY_TYPE_SHIFT; // graphics, cacheable
        let p = XMemAllocDefault(100_000, attributes);
        assert!(!p.is_null());
        // GPU memory rounds to whole 64 KiB pages.
        let used = 128 * 1024;
        let w = stats();
        assert_eq!(w.title_used, used);
        assert_eq!(w.gpu_optimal_used, if gpu_class_is_fast() { used } else { 0 });
        XMemFreeDefault(p, attributes);
        let w = stats();
        assert_eq!((w.title_used, w.gpu_optimal_used), (0, 0));
    }

    /// #223: `XMemVirtualAlloc` commits and the title's `VirtualFree`: a reservation counts
    /// nothing, commits count their bytes once (recommitting is free), a partial decommit
    /// uncounts exactly its range, a release uncounts the rest.
    #[test]
    fn virtual_commits_and_partial_decommits_are_exact() {
        const MEM_DECOMMIT: u32 = 0x4000;
        let fast = gpu_class_is_fast();
        let p = XMemVirtualAlloc(std::ptr::null_mut(), 8 * MIB, MEM_RESERVE, GRAPHICS, PAGE_READWRITE);
        assert!(!p.is_null());
        assert_eq!(stats().title_used, 0, "a reservation is not use");
        // Commit 2 MiB (GPU-reachable protection 0x2000), then 1 MiB overlapping its last half.
        let gpu = PAGE_READWRITE | 0x2000;
        assert_eq!(XMemVirtualAlloc(p, 2 * MIB, MEM_COMMIT, GRAPHICS, gpu), p);
        let again = (p as usize + MIB) as *mut c_void;
        assert!(!XMemVirtualAlloc(again, 2 * MIB, MEM_COMMIT, GRAPHICS, gpu).is_null());
        let w = stats();
        assert_eq!(w.title_used, 3 * MIB);
        assert_eq!(w.gpu_optimal_used, if fast { 3 * MIB } else { 0 });
        // A CPU-only commit is standard memory.
        let cpu = (p as usize + 4 * MIB) as *mut c_void;
        assert_eq!(XMemVirtualAlloc(cpu, MIB, MEM_COMMIT, GRAPHICS, PAGE_READWRITE), cpu);
        let w = stats();
        assert_eq!(w.title_used, 4 * MIB);
        assert_eq!(w.gpu_optimal_used, if fast { 3 * MIB } else { 0 });
        // Decommit the middle megabyte of the GPU commits, then everything under a range
        // that reaches past what was committed.
        let middle = (p as usize + MIB) as *mut c_void;
        assert_eq!(title_virtual_free(middle, MIB, MEM_DECOMMIT), 1);
        let w = stats();
        assert_eq!(w.title_used, 3 * MIB);
        assert_eq!(w.gpu_optimal_used, if fast { 2 * MIB } else { 0 });
        assert_eq!(title_virtual_free(p, 8 * MIB, MEM_DECOMMIT), 1);
        assert_eq!(stats().title_used, 0, "nothing underflows past the committed bytes");
        assert_eq!(XMemVirtualAlloc(p, MIB, MEM_COMMIT, GRAPHICS, gpu), p);
        assert_eq!(stats().title_used, MIB);
        assert_eq!(title_virtual_free(p, 0, MEM_RELEASE), 1);
        let w = stats();
        assert_eq!((w.title_used, w.gpu_optimal_used), (0, 0), "released memory returns to zero");
        // A refused free changes nothing: the title's bad address.
        assert_eq!(title_virtual_free(p, 0, MEM_RELEASE), 0);
        assert_eq!(stats().title_used, 0);
    }

    /// #223: physical pages count once, at allocation (mapping them into a reservation does not
    /// count again) and uncount at free, per page actually freed.
    #[test]
    fn physical_pages_count_at_allocation_not_at_mapping() {
        let fast = gpu_class_is_fast();
        let mut pages = [0usize; 4];
        let mut n = 4;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let w = stats();
        assert_eq!(w.title_used, 4 * PAGE);
        assert_eq!(w.gpu_optimal_used, if fast { 4 * PAGE } else { 0 });
        // A reservation of 64 KiB pages, the pages mapped into it and unmapped again.
        let at = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!at.is_null());
        assert_eq!(XMemMapPhysicalPages(at, 4, pages.as_ptr()), at);
        assert_eq!(stats().title_used, 4 * PAGE, "mapping counts nothing");
        XMemMapPhysicalPages(at, 4, std::ptr::null());
        // Two pages freed, a page number the title never had, and one freed twice.
        let bogus = pages[0] + 1;
        assert_eq!(XMemFreePhysicalPages(3, [pages[0], pages[1], bogus].as_ptr()), 1);
        assert_eq!(stats().title_used, 2 * PAGE);
        assert_eq!(XMemFreePhysicalPages(2, [pages[0], pages[2]].as_ptr()), 1);
        assert_eq!(stats().title_used, PAGE);
        assert_eq!(XMemFreePhysicalPages(1, pages[3..].as_ptr()), 1);
        let w = stats();
        assert_eq!((w.title_used, w.gpu_optimal_used), (0, 0));
        assert_eq!(title_virtual_free(at, 0, MEM_RELEASE), 1);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, "physical pages", &error, Some(&info));
        assert!(report.contains("4194304 bytes of physical pages"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, "virtual memory", &error, None);
        assert!(fallback.contains("4194304 bytes of virtual memory"));
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    #[test]
    fn the_32_bit_heap_gets_its_slices_in_address_order() {
        // As the title's heap: a 32-bit reservation of 64 KiB pages, all of
        // its pages from one call, mapped piece by piece in another order.
        // The title's own kind: reserve and 0x40000, no 64 KiB page bits.
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
        assert!(!base.is_null() && (base as usize) < 1 << 32);
        assert!(LOW_RESERVATIONS.lock().unwrap().iter().any(|r| r.0 == base as usize), "the reservation is known");
        let pages = allocate(4);
        let index = |number: usize| page_table().pages.get(&number).map(|s| s.index);
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        // The last two pages' place first, from the array's start.
        arrange(at(2) as usize, &pages[..2]);
        assert_eq!(XMemMapPhysicalPages(at(2), 2, pages.as_ptr()), at(2));
        arrange(base as usize, &pages[2..]);
        assert_eq!(XMemMapPhysicalPages(base, 2, pages[2..].as_ptr()), base);
        assert_eq!([index(pages[0]), index(pages[1]), index(pages[2]), index(pages[3])], [Some(2), Some(3), Some(0), Some(1)]);
        // Mapped already: nothing moves any more.
        arrange(base as usize, &pages[..2]);
        assert_eq!(index(pages[0]), Some(2));
        // SAFETY: mapped read-write.
        unsafe { at(3).cast::<u32>().write(7) };
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    #[test]
    fn page_numbers_freed_are_given_again_past_the_title_s_21_bits() {
        let mut table = Pages {
            next_page: PAGE_LIMIT - 2 * FRAMES,
            pages: HashMap::new(),
        };
        // The last numbers that fit, as before.
        assert_eq!(table.take(2), Some(PAGE_LIMIT - 2 * FRAMES));
        assert_eq!(table.next_page, PAGE_LIMIT);
        // Then the lowest free run, still packed into 21 bits.
        assert_eq!(table.take(3), Some(FIRST_PAGE));
        assert_eq!(table.take(usize::MAX), None);
        let f = |k: usize| FIRST_PAGE + k * FRAMES;
        assert_eq!(free_run([f(0), f(1), f(3)], FRAMES), Some(f(2)));
        assert_eq!(free_run([f(0), f(1), f(3)], 2 * FRAMES), Some(f(4)));
        assert_eq!(free_run([], PAGE_LIMIT - FIRST_PAGE), Some(FIRST_PAGE));
        assert_eq!(free_run([f(0)], PAGE_LIMIT - FIRST_PAGE), None);
        assert_eq!(free_run([], PAGE_LIMIT - FIRST_PAGE + FRAMES), None);
        let p = free_run([PAGE_LIMIT - FRAMES], FRAMES).unwrap();
        assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// A remap or a page-mapping copy that cannot be served changes nothing:
    /// an unknown page number leaves the buffer reading as before, a copy from a
    /// source with a hole leaves its destination, and a copy of two pages shifted by one onto
    /// themselves keeps the page they overlap.
    #[test]
    fn a_mapping_that_cannot_be_served_changes_nothing() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let reserve = || XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe {
            for k in 0..3 {
                at(a, k).cast::<u8>().write(10 + k as u8);
            }
        }
        // An unknown page number (here one never allocated) in the middle of the list: null,
        // and every page still shows what it showed.
        let refused = refused_counts()[0];
        let bad = [pages[1], pages[0] + (1 << 20), pages[2]];
        assert!(XMemMapPhysicalPages(a, 3, bad.as_ptr()).is_null());
        assert_eq!(refused_counts()[0], refused + 1);
        for k in 0..3 {
            assert_eq!(query(at(a, k)).host.State, MEM_COMMIT);
            // SAFETY: still mapped.
            assert_eq!(unsafe { at(a, k).cast::<u8>().read() }, 10 + k as u8);
        }
        // The same in the scatter form: that address left, the call false.
        let addresses = [at(a, 1)];
        assert_eq!(XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, bad[1..].as_ptr()), 0);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 11);

        // A copy from a range with a hole (b's page 1 is not mapped): b's page 0 is left.
        assert!(map_alias(b as u64, a as u64, PAGE as u64));
        let refused = refused_counts()[1];
        assert!(!map_alias(b as u64, at(b, 0) as u64, 2 * PAGE as u64));
        assert_eq!(refused_counts()[1], refused + 1);
        // SAFETY: still mapped.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 10);

        // Two pages shifted by one onto themselves: [a+1, a+3) shows what [a, a+2) showed.
        assert!(map_alias(at(a, 1) as u64, a as u64, 2 * PAGE as u64));
        // SAFETY: mapped read-write.
        unsafe {
            assert_eq!(a.cast::<u8>().read(), 10);
            assert_eq!(at(a, 1).cast::<u8>().read(), 10);
            assert_eq!(at(a, 2).cast::<u8>().read(), 11);
        }
        for p in [a, b] {
            assert_eq!(XMemMapPhysicalPages(p, 4, std::ptr::null()), p);
        }
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A thread that reads a mapped page in place, as the GPU side reads a
    /// texture, never meets the moment in which the runtime has taken the
    /// page's view away to map it again: mapping the same pages at the same
    /// address unmaps the view and maps a new one, and without the lock the
    /// reader faults on a page "reserved, never committed" (the crashes of
    /// runs 71 and 74).
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe {
            a.cast::<u8>().write(1);
            a.wrapping_byte_add(PAGE).cast::<u8>().write(1);
        }
        let first = a as usize;
        // The same pages at the same address are left alone
        // (`BOXON_REMAP_SAME`), so the remappings below swap two pages,
        // which both begin with the byte the reader looks for.
        let (swapped, swapped_again) = ([pages[1], pages[0], pages[2]], [pages[0], pages[2], pages[1]]);
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                // (Once at least: the mapping thread may be done before this
                // one's first turn.)
                while reads == 0 || !stop.load(Ordering::Relaxed) {
                    let _reading = boxon_gpu_vk::title_memory_reading();
                    // SAFETY: the page is mapped whenever no change of
                    // mapping is under way, and none is while `_reading`
                    // is held.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..2000 {
            // The view goes and comes back, with the same first byte.
            assert_eq!(XMemMapPhysicalPages(a, 3, swapped.as_ptr()), a);
            assert_eq!(XMemMapPhysicalPages(a, 3, swapped_again.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A title thread that reads and writes a page of a view while other
    /// pages of the view are unmapped and mapped again, as the console lets
    /// it: the page was never given up.
    #[test]
    fn a_title_thread_goes_on_using_the_rest_of_a_view() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let pages = allocate(4);
        for _ in 0..200 {
            // A new reservation each time: the pieces of a view cut up stay
            // cut up.
            let a = XMemVirtualAlloc(
                std::ptr::null_mut(),
                4 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!a.is_null());
            assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
            let (first, stop) = (a as usize, AtomicBool::new(false));
            // SAFETY: mapped read-write.
            unsafe { (first as *mut u64).write_volatile(0) };
            std::thread::scope(|s| {
                let title = s.spawn(|| {
                    let mut n = 0u64;
                    // SAFETY: the first page is the title's all
                    // the time; a fault would end the process.
                    unsafe {
                        while !stop.load(Ordering::Relaxed) {
                            assert_eq!((first as *const u64).read_volatile(), n);
                            n += 1;
                            (first as *mut u64).write_volatile(n);
                        }
                    }
                    n
                });
                // SAFETY: as above.
                while !title.is_finished() && unsafe { (first as *const u64).read_volatile() } < 100 {}
                for page in [3, 2, 1] {
                    let at = a.wrapping_byte_add(page * PAGE);
                    assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
                    assert_eq!(XMemMapPhysicalPages(at, 1, pages[page..].as_ptr()), at);
                }
                stop.store(true, Ordering::Relaxed);
                assert!(title.join().expect("the title's thread never faulted") > 0);
            });
            assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// Many pages in one call: mapped, moved over each other's addresses,
    /// given twice in one list, copied by the GPU's mappings and unmapped.
    #[test]
    fn a_scatter_of_many_pages_is_what_one_after_the_other_is() {
        const N: usize = 200;
        let pages = allocate(N);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 2 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let at = |k: usize| (a + k * PAGE) as *mut c_void;
        let first = |k: usize| at(k).cast::<u64>();
        for round in 0..4_usize {
            // Every address shows another page each round.
            let to: Vec<*mut c_void> = (0..N).map(|i| at((i + 7 * round) % N)).collect();
            assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()), 1);
            for i in 0..N {
                // SAFETY: mapped read-write.
                unsafe {
                    if round > 0 {
                        assert_eq!(first((i + 7 * round) % N).read(), (1000 * (round - 1) + i) as u64);
                    }
                    first((i + 7 * round) % N).write((1000 * round + i) as u64);
                }
            }
        }
        // The GPU's copies of the mappings, in ranges and one by one; a page
        // mapped from one the same call has mapped shows the same.
        let half = (N / 2 * PAGE) as u64;
        let (from, to) = (a as u64, at(N) as u64);
        assert!(map_aliases(&[(to, from, half), (to + half, to, half)]));
        for k in 0..N / 2 {
            // SAFETY: mapped read-write.
            unsafe {
                assert_eq!(first(N + k).read(), first(k).read());
                assert_eq!(first(N + N / 2 + k).read(), first(k).read());
                first(N + k).write(5);
                assert_eq!(first(k).read(), 5);
            }
        }
        // An address twice: the last one counts; page 0 unmaps.
        let to = [at(0), at(1), at(0), at(2), at(3), at(0)];
        let what = [pages[5], pages[6], 0, 0, pages[7], pages[8]];
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 6, what.as_ptr()), 1);
        assert_eq!(query(at(2)).host.State, MEM_RESERVE);
        // SAFETY: mapped read-write; the same page at both.
        unsafe {
            first(0).write(77);
            assert_eq!(XMemMapPhysicalPagesScatter([at(2), at(4), at(6)].as_ptr(), 3, [pages[8]; 3].as_ptr()), 1);
            assert_eq!((first(2).read(), first(4).read(), first(6).read()), (77, 77, 77));
        }
        // A page the title does not own.
        assert_eq!(XMemMapPhysicalPagesScatter([at(0), at(1)].as_ptr(), 2, [pages[0], 1].as_ptr()), 0);
        // All gone, also parts of a larger view.
        assert_eq!(XMemMapPhysicalPages(at(0), 4, std::ptr::null()), at(0));
        // SAFETY: placeholders of ours, nothing mapped in them.
        unsafe { VirtualFree(at(0), 4 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */) };
        assert_eq!(XMemMapPhysicalPages(at(0), 4, pages.as_ptr()), at(0));
        assert!(map_aliases(&[(a as u64, 0, (2 * N * PAGE) as u64)]));
        assert!((0..2 * N).all(|k| query(at(k)).host.State == MEM_RESERVE));
        assert!(physical_timed(Role::Other).views.range(a..a + 2 * N * PAGE).next().is_none());
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    /// Pages keep what they hold however often they are mapped, moved and
    /// unmapped without a commit or a split of their own.
    #[test]
    fn pages_mapped_again_hold_what_they_held() {
        let pages = allocate(3);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 8 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        let at = |k: usize| a.wrapping_byte_add(k * PAGE);
        for round in 0..6_usize {
            for (k, page) in pages.iter().enumerate() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, page), to);
                let first = to.cast::<u64>();
                // SAFETY: mapped read-write; the far end of the page too.
                unsafe {
                    if round > 0 {
                        assert_eq!(first.read(), (round * 16 + k - 16) as u64);
                        assert_eq!(first.add(PAGE / 8 - 1).read(), k as u64);
                    }
                    first.write((round * 16 + k) as u64);
                    first.add(PAGE / 8 - 1).write(k as u64);
                }
            }
            for k in 0..pages.len() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, std::ptr::null()), to);
                assert_eq!(query(to).host.State, MEM_RESERVE);
            }
            // The title joins what it unmapped: the next view splits it anew.
            if round == 3 {
                // SAFETY: placeholders of ours, nothing mapped in them.
                unsafe {
                    VirtualFree(a, 8 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */)
                };
            }
        }
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical_timed(Role::Other).views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// What a title that maps and unmaps pages all the time costs the
    /// workers that write others: 24 threads look pages up, fill one and
    /// tell of it, as a request does, while one maps.
    /// `cargo test --release -p boxon-hle --lib map_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn map_bench() {
        use std::sync::atomic::AtomicU64;
        use std::time::{Duration, Instant};
        let pages = allocate(1024);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 1024 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        for mapping in [false, true] {
            let (done, waited, worst, maps) =
                (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
            let until = Instant::now() + Duration::from_secs(3);
            std::thread::scope(|s| {
                if mapping {
                    s.spawn(|| {
                        let at: Vec<*mut c_void> = (0..256).map(|i| (a + i * PAGE) as *mut c_void).collect();
                        while Instant::now() < until {
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, pages.as_ptr()), 1);
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, std::ptr::null()), 1);
                            maps.fetch_add(512, Ordering::Relaxed);
                        }
                    });
                }
                for t in 0..24 {
                    let (pages, done, waited, worst) = (&pages, &done, &waited, &worst);
                    s.spawn(move || {
                        let mut i = 256 + t * 16;
                        while Instant::now() < until {
                            let page = &pages[i..=i];
                            i = if i == 256 + t * 16 + 15 { 256 + t * 16 } else { i + 1 };
                            let began = Instant::now();
                            assert!(pages_known(page, 0, PAGE));
                            let mut window = page_window(page, 0, PAGE).unwrap();
                            let looked = began.elapsed();
                            window.bytes().fill(t as u8);
                            let began = Instant::now();
                            pages_written(page, 0, PAGE);
                            let took = (looked + began.elapsed()).as_nanos() as u64;
                            waited.fetch_add(took, Ordering::Relaxed);
                            worst.fetch_max(took, Ordering::Relaxed);
                            done.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
            let n = done.load(Ordering::Relaxed).max(1);
            println!(
                "mapping {mapping}: {:.0} requests/s, {:.1} us of each on lookups and notices (worst {:.1} ms); {:.0} maps/s",
                n as f64 / 3.0,
                waited.load(Ordering::Relaxed) as f64 / n as f64 / 1e3,
                worst.load(Ordering::Relaxed) as f64 / 1e6,
                maps.load(Ordering::Relaxed) as f64 / 3.0
            );
        }
        assert_eq!(XMemFreePhysicalPages(1024, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through a view of our own.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = page_table().pages.get(&page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// Pages say where the title has them mapped, byte for byte (after
    /// fork PR #571's test; its runs are whole pages).
    #[test]
    fn pages_say_where_they_are_mapped() {
        let pages = allocate(3);
        let reserve = |n: usize| {
            let at = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
            assert!(!at.is_null());
            at
        };
        // `b` keeps a page unmapped at either end, so that no run at `b`
        // ever touches one at `a`, wherever the host puts the two.
        let (a, b) = (reserve(3), reserve(4));
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
        // All three at `a`; the last two at `b`, from its second page on.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        let second = b.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
        let (a, second) = (a as usize, second as usize);
        let sorted = |mut runs: Vec<(usize, usize)>| {
            runs.sort_unstable();
            runs
        };
        assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
        // A request for part of a page names those bytes alone.
        assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
        // Across two pages, shown at two addresses each: one run at each.
        assert_eq!(
            shown_at(&pages, PAGE + 1, PAGE),
            sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
        );
        // A page unmapped in the middle of a view: the rest still shows.
        let middle = (a + PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
        assert_eq!(
            shown_at(&pages, 0, 3 * PAGE),
            sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
        );
        // Too few pages for the bytes: nothing (the write fails too).
        assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
        for (at, n) in [(a, 3), (second, 2)] {
            let at = at as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, n, std::ptr::null()), at);
        }
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_is_busy_from_a_quarter_of_the_time_to_a_twentieth() {
        let ms = std::time::Duration::from_millis;
        assert!(!busy_after(false, ms(60), ms(250)) && busy_after(false, ms(70), ms(250)));
        assert!(busy_after(true, ms(15), ms(250)) && !busy_after(true, ms(12), ms(250)));
        // A window without a call, then one short one.
        assert!(!busy_after(true, ms(5), ms(4000)));
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// #231 lever B (T1): the pool path no longer frees `PAGE` of a placeholder that is `PAGE` long
    /// already (`change`: `split`, a hole or `hide` made it so). That call is a no-op on such a
    /// placeholder: the same region size and state before and after, so dropping it changes nothing but
    /// the system calls under `PHYSICAL`.
    #[test]
    fn a_page_long_placeholder_is_unchanged_by_a_second_release() {
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
        assert!(!base.is_null());
        let at = base as usize + PAGE;
        // Cut one page out of the larger placeholder, as `change` does for a page that has no hole.
        split(at, PAGE);
        let before = query(at as *const c_void).host;
        assert_eq!(before.State, MEM_RESERVE);
        // The removed call, on it: nothing changes.
        // SAFETY: acts only on a placeholder of ours.
        unsafe { VirtualFree(at as *mut c_void, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
        let after = query(at as *const c_void).host;
        assert_eq!((after.BaseAddress, after.RegionSize, after.State), (before.BaseAddress, before.RegionSize, before.State));
        // The neighbours are untouched too.
        assert_eq!(query(base).host.State, MEM_RESERVE);
        // SAFETY: the whole reservation, merged back and released.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
    }

    /// #231 lever A: `(to, from, is_pool)` of `n` distinct pages, `pool` or not, apart from each other.
    fn pages_of(n: usize, is_pool: bool, first: usize) -> Vec<(usize, Option<usize>, bool)> {
        (0..n).map(|k| ((first + k) * PAGE, None, is_pool)).collect()
    }

    /// Cuts `pages` into consecutive groups, as `map_aliases` does, and returns their lengths.
    fn cut(pages: &[(usize, Option<usize>, bool)], pool_group: usize) -> Vec<usize> {
        let mut lens = Vec::new();
        let mut at = 0;
        while at < pages.len() {
            let n = group_len(pages[at..].iter().copied(), pool_group);
            assert!(n >= 1, "a group always advances");
            lens.push(n);
            at += n;
        }
        lens
    }

    /// Groups concatenate to the batch in order: every page is in exactly one group, the groups are in
    /// order, and the sum of their lengths is the batch.
    #[test]
    fn groups_concatenate_to_the_batch_in_order() {
        let mut pages = pages_of(700, true, 0);
        pages.extend(pages_of(150, false, 10_000));
        pages.extend(pages_of(300, true, 20_000));
        for pool_group in [0, 1, 7, 64, 512, 4096] {
            let lens = cut(&pages, pool_group);
            assert_eq!(lens.iter().sum::<usize>(), pages.len(), "pool_group {pool_group}");
            // Re-cutting the same batch gives the same cut (the function is pure).
            assert_eq!(lens, cut(&pages, pool_group));
            // Each group, taken alone, is one group: nothing in it would have ended it earlier.
            let mut at = 0;
            for &n in &lens {
                assert_eq!(group_len(pages[at..at + n].iter().copied(), pool_group), n);
                at += n;
            }
        }
    }

    #[test]
    fn a_repeated_destination_ends_the_group() {
        let pages = [(PAGE, None, true), (2 * PAGE, None, true), (PAGE, None, true), (3 * PAGE, None, true)];
        assert_eq!(group_len(pages, 512), 2);
        assert_eq!(cut(&pages, 512), [2, 2]);
        // Also for non-pool pages, and with the repeat first in line for the next group.
        let pages = [(PAGE, None, false), (PAGE, None, false)];
        assert_eq!(cut(&pages, 512), [1, 1]);
    }

    #[test]
    fn a_source_the_group_maps_already_ends_the_group() {
        // The second page shows what the first page's address shows: after it, not beside it.
        let pages = [(PAGE, Some(9 * PAGE), true), (2 * PAGE, Some(PAGE), true), (3 * PAGE, Some(4 * PAGE), true)];
        assert_eq!(group_len(pages, 512), 1);
        assert_eq!(cut(&pages, 512), [1, 2]);
        // A source nothing of the group maps does not.
        let pages = [(PAGE, Some(9 * PAGE), true), (2 * PAGE, Some(8 * PAGE), true)];
        assert_eq!(group_len(pages, 512), 2);
    }

    #[test]
    fn pool_pages_are_capped_at_the_pool_group_and_others_at_64() {
        assert_eq!(group_len(pages_of(5000, true, 0), 512), 512);
        assert_eq!(cut(&pages_of(1100, true, 0), 512), [512, 512, 76]);
        assert_eq!(group_len(pages_of(5000, false, 0), 512), GROUP);
        assert_eq!(GROUP, 64);
        assert_eq!(cut(&pages_of(150, false, 0), 512), [64, 64, 22]);
        // The two kinds count apart: 64 plain pages and 512 pool pages make one group, the next page
        // of either kind the next.
        let mut mixed = Vec::new();
        for k in 0..600 {
            mixed.push((k * PAGE, None, k % 8 == 0));
        }
        let first = group_len(mixed.iter().copied(), 512);
        let (plain, pool) = mixed[..first].iter().fold((0, 0), |(a, b), p| if p.2 { (a, b + 1) } else { (a + 1, b) });
        assert!(plain <= 64 && pool <= 512 && (plain == 64 || pool == 512), "{plain} plain, {pool} pool");
        // A cap of one pool page.
        assert_eq!(cut(&pages_of(3, true, 0), 1), [1, 1, 1]);
    }

    /// `BOXON_MAP_POOL_GROUP=0` is the pre-#231 behaviour: pool pages are not capped (non-pool ones
    /// still are, as before).
    #[test]
    fn a_pool_group_of_zero_is_the_legacy_uncapped_group() {
        assert_eq!(group_len(pages_of(5000, true, 0), 0), 5000);
        assert_eq!(cut(&pages_of(5000, true, 0), 0), [5000]);
        assert_eq!(cut(&pages_of(100, false, 0), 0), [64, 36]);
        // The legacy rule, written out: break on a touched `to` / `from` or a 65th plain page.
        let mut pages = pages_of(3000, true, 0);
        pages.push((5 * PAGE, None, true));
        assert_eq!(cut(&pages, 0), [3000, 1]);
    }

    /// #231 obligation O44: while the remapper holds `PHYSICAL`, the title's wait for it is
    /// attributed to the remapper (`Remap`), and the per-frame counters `frec` reads move: the title's
    /// `maplockus` and the remapper's `remapus`.
    #[test]
    fn the_titles_wait_for_the_mapping_lock_is_blamed_on_the_remapper() {
        use std::sync::atomic::Ordering::Relaxed;
        let barrier = std::sync::Barrier::new(2);
        let (lock0, remap0) = (boxon_gpu_vk::FRAME_MAP[1].load(Relaxed), boxon_gpu_vk::FRAME_MAP[3].load(Relaxed));
        let waited = std::thread::scope(|s| {
            s.spawn(|| {
                let _role = physlock::enter(Role::Remap);
                let _held = physical_timed(Role::Remap);
                barrier.wait();
                std::thread::sleep(std::time::Duration::from_millis(80));
            });
            barrier.wait();
            let _role = physlock::enter(Role::Title);
            let title = physical_timed(Role::Title);
            title.waited
        });
        let waited = waited.expect("the remapper held the lock");
        assert_eq!(waited.behind, Role::Remap);
        assert!(waited.took >= std::time::Duration::from_millis(40), "{:?}", waited.took);
        // The counters other tests move too, so only a lower bound.
        assert!(boxon_gpu_vk::FRAME_MAP[1].load(Relaxed) - lock0 >= 40_000);
        assert!(boxon_gpu_vk::FRAME_MAP[3].load(Relaxed) - remap0 >= 40_000);
    }

    /// The `M` line's new columns: nine waits, three counts, three holds, three maxima, three
    /// `mapwr`, the most waiters.
    #[test]
    fn the_cost_line_has_a_fixed_number_of_columns() {
        let _held = physical_timed(Role::Other);
        drop(_held);
        let (moved, line) = physlock::take_costs();
        assert!(moved);
        assert_eq!(line.split('\t').count(), 22, "{line}");
    }

    #[test]
    fn native_windows_pool_views_skip_per_page_placeholder_split_546() {
        // Non-pool views always split per page (both Wine and native Windows).
        assert!(needs_page_placeholder_split(false, false, false));
        assert!(needs_page_placeholder_split(false, false, true));
        // Wine CPU-mapped pool views still split per page before `VirtualAlloc2(MEM_REPLACE_PLACEHOLDER)`.
        assert!(needs_page_placeholder_split(true, false, false));
        // GPU-only pool views never touch Win32 placeholders.
        assert!(!needs_page_placeholder_split(true, true, false));
        assert!(!needs_page_placeholder_split(true, true, true));
        // In-process native Windows pool views delegate split/coalesce to `umem::os_win::take_placeholder`.
        assert!(!needs_page_placeholder_split(true, false, true));
    }
}
