//! Offline XSAPI (`Xbl*`) stubs: lifecycle, service configuration id, context
//! handles, and telemetry/social/presence/achievement stubs that fail cleanly with
//! [`E_XBL_OFFLINE`] offline without crashing or hanging.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CString, c_char, c_void};
use std::sync::Mutex;

use super::xasync::{self, AsyncBlock, E_INVALIDARG};
use super::xgameruntime::{HRESULT, S_OK, put};
use super::{xnetworking, xuser};
use crate::{HleModule, hle_export, runtime};

/// Offline network failure returned by XSAPI service requests.
pub const E_XBL_OFFLINE: HRESULT = xnetworking::UNREACHABLE;

static CLEANUP_CALL: u8 = 0;
static OFFLINE_CALL: u8 = 0;
static CONTEXT: u8 = 0;
static DEFAULT_SCID: &[u8] = b"00000000-0000-0000-0000-000000000000\0";
static CACHED_SCID: Mutex<Option<(String, usize)>> = Mutex::new(None);

fn scid_cstr() -> *const c_char {
    let scid = runtime::title().scid;
    let trimmed = scid.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return DEFAULT_SCID.as_ptr().cast();
    }
    let mut guard = CACHED_SCID.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((cached, ptr)) = guard.as_ref()
        && cached == trimmed
    {
        return (*ptr) as *const c_char;
    }
    let Ok(cstr) = CString::new(trimmed) else {
        return DEFAULT_SCID.as_ptr().cast();
    };
    let leaked: &'static CString = Box::leak(Box::new(cstr));
    let ptr = leaked.as_ptr() as usize;
    *guard = Some((trimmed.to_owned(), ptr));
    ptr as *const c_char
}

fn offline_async(block: *mut AsyncBlock, what: &str) -> HRESULT {
    tracing::debug!(what, "XSAPI offline async call");
    xasync::finished(block, (&raw const OFFLINE_CALL).cast(), E_XBL_OFFLINE)
}

pub extern "system" fn XblInitialize(_args: *const c_void) -> HRESULT {
    S_OK
}

pub extern "system" fn XblCleanup() {}

pub extern "system" fn XblCleanupAsync(block: *mut AsyncBlock) -> HRESULT {
    xasync::finished(block, (&raw const CLEANUP_CALL).cast(), S_OK)
}

pub extern "system" fn XblMemSetFunctions(_alloc: *const c_void, _free: *const c_void) -> HRESULT {
    S_OK
}

pub extern "system" fn XblGetScid(scid_out: *mut *const c_char) -> HRESULT {
    put(scid_out, scid_cstr())
}

pub extern "system" fn XblContextCreateHandle(
    _user: *const c_void,
    out: *mut *const c_void,
) -> HRESULT {
    put(out, (&raw const CONTEXT).cast())
}

pub extern "system" fn XblContextDuplicateHandle(
    context: *const c_void,
    out: *mut *const c_void,
) -> HRESULT {
    if context.is_null() {
        return E_INVALIDARG;
    }
    put(out, context)
}

pub extern "system" fn XblContextCloseHandle(_context: *const c_void) {}

pub extern "system" fn XblContextGetUser(
    _context: *const c_void,
    out: *mut *const c_void,
) -> HRESULT {
    put(out, (&raw const CONTEXT).cast())
}

pub extern "system" fn XblContextGetXboxUserId(
    _context: *const c_void,
    out: *mut u64,
) -> HRESULT {
    put(out, xuser::active_xuid())
}

pub extern "system" fn XblEventsWriteInGameEvent(
    _context: *const c_void,
    _event_name: *const c_char,
    _dimensions_json: *const c_char,
    _measurements_json: *const c_char,
) -> HRESULT {
    S_OK
}

pub extern "system" fn XblSocialGetSocialRelationshipsAsync(
    _context: *const c_void,
    _xuid: u64,
    _filter: u32,
    _start_index: usize,
    _max_items: usize,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline_async(block, "XblSocialGetSocialRelationshipsAsync")
}

pub extern "system" fn XblSocialGetSocialRelationshipsResultSize(
    block: *mut AsyncBlock,
    _count: *mut usize,
) -> HRESULT {
    xasync::XAsyncGetStatus(block, false)
}

pub extern "system" fn XblSocialGetSocialRelationshipsResult(
    block: *mut AsyncBlock,
    _out: *mut *const c_void,
) -> HRESULT {
    xasync::XAsyncGetStatus(block, false)
}

pub extern "system" fn XblPresenceGetPresenceAsync(
    _context: *const c_void,
    _xuid: u64,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline_async(block, "XblPresenceGetPresenceAsync")
}

pub extern "system" fn XblPresenceGetPresenceResult(
    block: *mut AsyncBlock,
    _out: *mut *const c_void,
) -> HRESULT {
    xasync::XAsyncGetStatus(block, false)
}

pub extern "system" fn XblPresenceSetPresenceAsync(
    _context: *const c_void,
    _is_in_title: bool,
    _data: *const c_void,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline_async(block, "XblPresenceSetPresenceAsync")
}

pub extern "system" fn XblPresenceRecordCloseHandle(_handle: *const c_void) {}

pub extern "system" fn XblAchievementsGetAchievementsForTitleIdAsync(
    _context: *const c_void,
    _xuid: u64,
    _title_id: u32,
    _type_: u32,
    _unlocked_only: bool,
    _order_by: u32,
    _skip_items: u32,
    _max_items: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline_async(block, "XblAchievementsGetAchievementsForTitleIdAsync")
}

pub extern "system" fn XblAchievementsGetAchievementsForTitleIdResult(
    block: *mut AsyncBlock,
    _out: *mut *const c_void,
) -> HRESULT {
    xasync::XAsyncGetStatus(block, false)
}

pub extern "system" fn XblAchievementsResultCloseHandle(_handle: *const c_void) {}

pub extern "system" fn XblProfileGetUserProfileAsync(
    _context: *const c_void,
    _xuid: u64,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline_async(block, "XblProfileGetUserProfileAsync")
}

pub extern "system" fn XblProfileGetUserProfileResult(
    block: *mut AsyncBlock,
    _profile: *mut c_void,
) -> HRESULT {
    xasync::XAsyncGetStatus(block, false)
}

pub extern "system" fn XblMultiplayerGetActivitiesForUsersAsync(
    _context: *const c_void,
    _xuids: *const u64,
    _xuids_count: usize,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline_async(block, "XblMultiplayerGetActivitiesForUsersAsync")
}

pub extern "system" fn XblMultiplayerGetActivitiesForUsersResult(
    block: *mut AsyncBlock,
    _size: usize,
    _buffer: *mut c_void,
    _results: *mut *const c_void,
    _count: *mut usize,
    _used: *mut usize,
) -> HRESULT {
    xasync::XAsyncGetStatus(block, false)
}

pub extern "system" fn XblTitleStorageGetBlobMetadataAsync(
    _context: *const c_void,
    _scid: *const c_char,
    _storage_type: u32,
    _blob_path: *const c_char,
    _xuid: u64,
    _skip_items: u32,
    _max_items: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    offline_async(block, "XblTitleStorageGetBlobMetadataAsync")
}

pub extern "system" fn XblTitleStorageGetBlobMetadataResult(
    block: *mut AsyncBlock,
    _out: *mut *const c_void,
) -> HRESULT {
    xasync::XAsyncGetStatus(block, false)
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xsapi",
        dlls: &[
            "microsoft.xbox.services.141.gdk.c.thunks.dll",
            "microsoft.xbox.services.142.gdk.c.thunks.dll",
            "xsapi.dll",
            "xboxservices.dll",
        ],
        exports: vec![
            hle_export!(XblInitialize),
            hle_export!(XblCleanup),
            hle_export!(XblCleanupAsync),
            hle_export!(XblMemSetFunctions),
            hle_export!(XblGetScid),
            hle_export!(XblContextCreateHandle),
            hle_export!(XblContextDuplicateHandle),
            hle_export!(XblContextCloseHandle),
            hle_export!(XblContextGetUser),
            hle_export!(XblContextGetXboxUserId),
            hle_export!(XblEventsWriteInGameEvent),
            hle_export!(XblSocialGetSocialRelationshipsAsync),
            hle_export!(XblSocialGetSocialRelationshipsResultSize),
            hle_export!(XblSocialGetSocialRelationshipsResult),
            hle_export!(XblPresenceGetPresenceAsync),
            hle_export!(XblPresenceGetPresenceResult),
            hle_export!(XblPresenceSetPresenceAsync),
            hle_export!(XblPresenceRecordCloseHandle),
            hle_export!(XblAchievementsGetAchievementsForTitleIdAsync),
            hle_export!(XblAchievementsGetAchievementsForTitleIdResult),
            hle_export!(XblAchievementsResultCloseHandle),
            hle_export!(XblProfileGetUserProfileAsync),
            hle_export!(XblProfileGetUserProfileResult),
            hle_export!(XblMultiplayerGetActivitiesForUsersAsync),
            hle_export!(XblMultiplayerGetActivitiesForUsersResult),
            hle_export!(XblTitleStorageGetBlobMetadataAsync),
            hle_export!(XblTitleStorageGetBlobMetadataResult),
        ],
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use boxon_loader::{ImportResolver, Provenance, Resolution};
    use boxon_pe::ImportSymbol;

    use super::*;
    use crate::{HleResolver, HostPolicy};

    #[test]
    fn xsapi_offline_stubs_cover_lifecycle_scid_context_and_async() {
        let _title = runtime::TITLE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(XblInitialize(std::ptr::null()), S_OK);
        runtime::set_title(runtime::Title {
            id: 0x4444_0001,
            scid: "00000000-0000-0000-0000-000044440001".to_owned(),
            ..Default::default()
        });
        let mut scid = std::ptr::null();
        assert_eq!(XblGetScid(&mut scid), S_OK);
        assert!(!scid.is_null());
        // SAFETY: `scid_cstr` returns a static NUL-terminated C string.
        let scid_text = unsafe { CStr::from_ptr(scid) }.to_str().unwrap();
        assert_eq!(scid_text, "00000000-0000-0000-0000-000044440001");

        let mut ctx = std::ptr::null();
        assert_eq!(XblContextCreateHandle(std::ptr::null(), &mut ctx), S_OK);
        let mut xuid = 0u64;
        assert_eq!(XblContextGetXboxUserId(ctx, &mut xuid), S_OK);
        assert_eq!(xuid, xuser::active_xuid());
        assert_eq!(
            XblEventsWriteInGameEvent(ctx, c"test_event".as_ptr(), std::ptr::null(), std::ptr::null()),
            S_OK
        );

        let mut block = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(XblPresenceGetPresenceAsync(ctx, xuid, &mut block), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut block, true), E_XBL_OFFLINE);
        assert_eq!(
            XblPresenceGetPresenceResult(&mut block, std::ptr::null_mut()),
            E_XBL_OFFLINE
        );
        XblContextCloseHandle(ctx);

        let resolver = HleResolver::new(HostPolicy::none());
        let sym = ImportSymbol::Name {
            hint: 0,
            name: "XblInitialize".into(),
        };
        assert!(matches!(
            resolver.resolve("xsapi.dll", &sym),
            Resolution::Found {
                provenance: Provenance::Hle,
                ..
            }
        ));
    }
}
