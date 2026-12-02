//! Memory for host textures only read by shaders: slots in shared heaps.
//! A texture of its own in a committed resource is a driver allocation of
//! 64 KiB at least, made and freed through the kernel; streaming D3D12.X
//! workloads allocate tens of thousands, many of some bytes.

use std::collections::{BTreeMap, HashMap};
use std::sync::{LazyLock, Mutex, RwLock};
use windows::Win32::Graphics::Direct3D12::*;

/// Textures larger than this have memory of their own.
const LARGEST: u64 = 8 << 20;

struct Slab {
    /// `None` once no slot was used.
    memory: Option<Memory>,
    free: Vec<u32>,
    slots: u32,
}

#[derive(Clone)]
enum Memory {
    Heap(ID3D12Heap),
    /// An upload buffer and where the CPU writes it.
    Upload(ID3D12Resource, usize),
}

// SAFETY: D3D12 heaps and resources are free-threaded; the CPU pointer is
// only metadata for the owning slab and is never dereferenced on drop.
unsafe impl Send for Memory {}

/// Slot size, and whether for staging, to slabs of such slots.
type Slabs = BTreeMap<(u64, bool), Vec<Slab>>;
static SLABS: Mutex<Slabs> = Mutex::new(BTreeMap::new());

/// A texture's memory, free again when dropped.
pub(crate) struct Slot {
    size: (u64, bool),
    heap: usize,
    index: u32,
}

impl Drop for Slot {
    fn drop(&mut self) {
        let retired = {
            let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(v) = slabs.get_mut(&self.size)
                && let Some(s) = v.get_mut(self.heap)
            {
                s.free.push(self.index);
                let empty = s.free.len() == s.slots as usize;
                let extra_empty = empty
                    && v.iter()
                        .filter(|x| x.memory.is_some() && x.free.len() == x.slots as usize)
                        .count()
                        > 1;
                if extra_empty {
                    v[self.heap].memory.take()
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(mem) = retired {
            crate::host::retire(mem);
        }
    }
}

/// The slot size for `bytes`: a multiple of 4 KiB, or of a quarter of its
/// power of two.
fn class(bytes: u64) -> u64 {
    if bytes <= 64 << 10 {
        return bytes.next_multiple_of(4 << 10);
    }
    let step = ((bytes.next_power_of_two() / 2) / 4).max(64 << 10);
    bytes.next_multiple_of(step)
}

/// A free slot and its slab's memory, which `make` makes more of.
fn slot(size: (u64, bool), make: impl FnOnce(u64) -> Option<Memory>) -> Option<(Slot, Memory)> {
    {
        let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(of) = slabs.get_mut(&size)
            && let Some(at) = of.iter().position(|s| s.memory.is_some() && !s.free.is_empty())
        {
            let s = &mut of[at];
            let index = s.free.pop()?;
            debug_assert!(index < s.slots);
            return Some((Slot { size, heap: at, index }, s.memory.clone()?));
        }
    }
    let bytes = (size.0 * 8).clamp(1 << 20, 16 << 20).next_multiple_of(64 << 10);
    let created = make(bytes)?;
    let slots = (bytes / size.0) as u32;
    let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
    let of = slabs.entry(size).or_default();
    let at = match of.iter().position(|s| s.memory.is_none()) {
        Some(at) => {
            let s = &mut of[at];
            s.memory = Some(created);
            at
        }
        None => {
            of.push(Slab {
                memory: Some(created),
                free: (0..slots).rev().collect(),
                slots,
            });
            of.len() - 1
        }
    };
    let s = &mut of[at];
    let index = s.free.pop()?;
    debug_assert!(index < s.slots);
    Some((Slot { size, heap: at, index }, s.memory.clone()?))
}

type AllocKey = (i32, u64, u32, u16, u16, i32, u32, i32, i32);
const ALLOC_INFO_CAP: usize = 4096;
static ALLOC_INFO: LazyLock<RwLock<HashMap<AllocKey, Option<(u64, u64)>>>> =
    LazyLock::new(|| RwLock::new(HashMap::with_capacity(ALLOC_INFO_CAP)));

fn cached_alloc_info(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<(u64, u64)> {
    let key: AllocKey = (
        desc.Dimension.0,
        desc.Width,
        desc.Height,
        desc.DepthOrArraySize,
        desc.MipLevels,
        desc.Format.0,
        desc.SampleDesc.Count,
        desc.Layout.0,
        desc.Flags.0,
    );
    if let Some(&hit) = ALLOC_INFO.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return hit;
    }
    let mut probe = *desc;
    // Small textures may lie on multiples of 4 KiB.
    probe.Alignment = 4 << 10;
    // SAFETY: a whole description.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[probe]) };
    let mut used_align = 4 << 10;
    if info.Alignment != 4 << 10 || info.SizeInBytes == u64::MAX {
        probe.Alignment = 0;
        used_align = 0;
        // SAFETY: as above.
        info = unsafe { device.GetResourceAllocationInfo(0, &[probe]) };
    }
    let entry = (info.SizeInBytes > 0 && info.SizeInBytes <= LARGEST && info.Alignment <= 64 << 10)
        .then_some((info.SizeInBytes, used_align));
    let mut cache = ALLOC_INFO.write().unwrap_or_else(|e| e.into_inner());
    if cache.len() >= ALLOC_INFO_CAP && !cache.contains_key(&key) {
        cache.clear();
    }
    cache.insert(key, entry);
    entry
}

/// Upload memory for `bytes`: a buffer, where the CPU writes it from its
/// start, the offset in it; `None` if it is to have a buffer of its own.
pub(crate) fn staging(
    host: &crate::host::Host,
    bytes: u64,
) -> Option<(ID3D12Resource, *mut u8, u64, Slot)> {
    if cfg!(test) || bytes > LARGEST {
        return None;
    }
    let size = class(bytes.max(1));
    let (slot, memory) = slot((size, true), |bytes| {
        let (buffer, data) = host.upload_buffer_host(bytes)?;
        crate::host::name(&buffer, || format!("texpool staging slab ({bytes})"));
        Some(Memory::Upload(buffer, data as usize))
    })?;
    let Memory::Upload(buffer, data) = memory else {
        return None;
    };
    let offset = u64::from(slot.index) * size;
    Some((buffer, data as *mut u8, offset, slot))
}

/// A texture as `desc` says in `state`, in a slot; `None` if it is to have
/// memory of its own.
pub(crate) fn place(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, Slot, u64)> {
    if cfg!(test) || desc.Flags.0 != 0 || desc.SampleDesc.Count > 1 {
        return None;
    }
    let (alloc_bytes, used_align) = cached_alloc_info(device, desc)?;
    let mut desc = *desc;
    desc.Alignment = used_align;
    let size = class(alloc_bytes);
    let (slot, memory) = slot((size, false), |bytes| {
        let heap = D3D12_HEAP_DESC {
            SizeInBytes: bytes,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 64 << 10,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
        };
        let mut made: Option<ID3D12Heap> = None;
        // SAFETY: a whole description.
        unsafe { device.CreateHeap(&heap, &mut made) }.ok()?;
        let heap = made?;
        crate::memstat::track(&heap, 4, bytes);
        Some(Memory::Heap(heap))
    })?;
    let Memory::Heap(heap) = memory else {
        return None;
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the slot is inside the heap and no other texture's.
    unsafe {
        device.CreatePlacedResource(
            &heap,
            u64::from(slot.index) * size,
            &desc,
            state,
            None,
            &mut texture,
        )
    }
    .ok()?;
    Some((texture?, slot, alloc_bytes))
}
