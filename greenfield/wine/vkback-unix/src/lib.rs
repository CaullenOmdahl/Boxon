//! Wine Unix library entrypoint exporting `__wine_unix_call_funcs` for `vkback-bridge`.
#![cfg(unix)]

#[no_mangle]
pub static __wine_unix_call_funcs: [vkback_bridge::Entry; vkback_bridge::LIVE_OP_COUNT] =
    *vkback_bridge::funcs_ptr();
