# The host's view heap limit

The console's descriptor heaps have no 1,000,000-entry ceiling. The host's
do: `D3D12_MAX_SHADER_VISIBLE_DESCRIPTOR_HEAP_SIZE_TIER_1` and `_TIER_2`
are 1,000,000 views, and `D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE` is
2,048 samplers on every tier. NVIDIA reports tier 2, so a title heap larger
than that cannot exist on the host as one heap.

`descriptor::host::HostHeap::new` creates the largest heap it can and keeps
`PORTABLE_VIEWS - DYNAMIC` of the title's slots. A sampler heap over 2,048
fails outright and `new` returns `None`, losing the heap entirely.

Reported as a device hang on first-boot screens (RTX 4060) and a lost device
with black frames in-world (RTX 5070 Ti). All four mitigations described below
have since been implemented on `main`: creation-time cap warning in
`HostHeap::new`, root descriptor table remapping (`#21`), direct-indexed heap
compaction via `StrideTable` `REMAP_AT`, and `2,048`-entry sampler heap
handling.

## What the title does with a heap

Two different usage patterns constrain how heaps larger than host tier caps
must be handled.

### 1. Root descriptor tables

`SetGraphicsRootDescriptorTable(param, handle)` takes `handle` as the GPU
address of a slot. `draw.rs` maps a table handle back to a title index with
`Heap::index`. `State::tables` copies a table afresh into the per-list dynamic
area whenever it holds a constant buffer (the host requires 256-byte alignment,
whereas the console requires 16) or whenever any of its entries reaches past the
host heap's title slots (`#21`).

### 2. Directly indexed heaps (SM 6.6 `ResourceDescriptorHeap`)

Here the shader indexes the descriptor heap itself, and the index space the
driver presents is the single heap the stage has bound. Two bound view heaps do
not merge into one index space, so chunking cannot serve a shader that indexes
past the cap.

Boxon solves this by compacting directly indexed heaps past `PORTABLE_VIEWS`
(`1,000,000`) into `DIRECT_CAPPED` (`343,616`) + `COMPACT_CAPPED` (`131,072`) +
`DYNAMIC_CAPPED` (`524,287`), and emitting a `StrideTable` `REMAP_AT` (`t0` in
`STRIDE_SPACE`) virtual-to-physical lookup in `Shader::heap_handle` whenever
`Target::remap_views()` is true (with zero overhead on tier-3 uncapped hosts).

## Samplers

`D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE` is 2,048 on every tier. Rather than
letting `CreateDescriptorHeap` fail and returning `None` when a title requests a
larger sampler heap, `HostHeap::new` partitions the `2,048` host slots into
`SAMPLERS - SAMPLER_DYNAMIC - 1` direct slots, `SAMPLER_DYNAMIC = 256` dynamic
slots, and one permanent null sentinel.

## Where the cap was measured

This limit was observed on NVIDIA RTX 4060 and RTX 5070 Ti GPUs reporting
D3D12 tier 2 (`1,000,000`-view cap). On the AMD RX 7600 reference GPU, the host
accepted a `1,100,001`-slot view heap natively, confirming the cap is NVIDIA's
tier-2 ceiling rather than a universal host limit.

## Summary of landed fixes

1. Report the title's heap size, the host's cap, and any slots remapped at
   creation.
2. Remap root descriptor tables past the cap (`#21`, landed).
3. Compact directly indexed view heaps past `PORTABLE_VIEWS` (`1,000,000`) via
   `DIRECT_CAPPED` (`343,616`) + `COMPACT_CAPPED` (`131,072`) + `DYNAMIC_CAPPED`
   (`524,287`) and a `StrideTable` `REMAP_AT` (`t0` in `STRIDE_SPACE`) virtual-to-physical
   lookup emitted in `Shader::heap_handle` when `Target::remap_views()` is true (landed,
   with zero overhead on tier-3 uncapped hosts).
4. Handle the sampler heap's `2,048` limit without losing the heap (`SAMPLERS -
   SAMPLER_DYNAMIC - 1` direct + `SAMPLER_DYNAMIC = 256` dynamic + permanent null sentinel, landed).
