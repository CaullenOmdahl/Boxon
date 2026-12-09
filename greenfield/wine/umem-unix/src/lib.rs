//! The Linux (unix) side of the Wine unix library: `umem` plus its own Vulkan device,
//! living in the Wine process. Loaded by the PE side through
//! `NtQueryVirtualMemory(MemoryWineLoadUnixLibByName)`; Wine looks up the exported table
//! `__wine_unix_call_funcs` and the PE side calls entries through
//! `__wine_unix_call_dispatcher(handle, code, args)`. An entry is `NTSTATUS (*)(void *args)`.
//! All entries are thread safe and do not care which thread calls them.

use std::ffi::c_void;

extern "C" fn hello(args: *mut c_void) -> i32 {
    umem_ops::hello_with(args, umem_ops::UMEM_OP_COUNT)
}

extern "C" fn init(args: *mut c_void) -> i32 {
    umem_ops::init_with(args, false, |_| {})
}

extern "C" fn gpu_copy(args: *mut c_void) -> i32 {
    umem_ops::gpu_copy_with(args, umem_ops::default_submit)
}

extern "C" fn gpu_fill(args: *mut c_void) -> i32 {
    umem_ops::gpu_fill_with(args, umem_ops::default_submit)
}

/// Wine unix-call dispatch table for standalone `umem-unix` (`OP_HELLO..=OP_LAST_ERROR`).
#[no_mangle]
pub static __wine_unix_call_funcs: [umem_ops::Entry; umem_ops::UMEM_OP_COUNT] =
    umem_ops::umem_table(hello, init, gpu_copy, gpu_fill);
