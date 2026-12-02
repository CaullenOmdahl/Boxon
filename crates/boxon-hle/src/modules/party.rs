//! Offline PlayFab Party, GameChat2, and XAccessibility stubs.
//!
//! Offline runs cannot establish multiplayer party networks or chat channels:
//! initialization and frame state-change pumping succeed cleanly with zero state
//! changes, while network connection calls return [`super::xnetworking::UNREACHABLE`].
//! `XAccessibility` C thunks share state with `modules::speech`.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

use super::speech::{
    XClosedCaptionProperties, closed_caption_get_properties, closed_caption_set_enabled,
    high_contrast_get_mode, speech_to_text_begin,
};
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK, put};
use super::xnetworking;
use crate::{HleModule, hle_export};

static PARTY_HANDLE: u8 = 0;
static PARTY_USER: u8 = 0;
static GAMECHAT_HANDLE: u8 = 0;

pub extern "system" fn PartyInitialize(
    _title_id: *const c_char,
    handle: *mut *const c_void,
) -> HRESULT {
    put(handle, (&raw const PARTY_HANDLE).cast())
}

pub extern "system" fn PartyCleanup(_handle: *const c_void) -> HRESULT {
    S_OK
}

pub extern "system" fn PartyStartProcessingStateChanges(
    _handle: *const c_void,
    change_count: *mut u32,
    changes: *mut *const *const c_void,
) -> HRESULT {
    let hr = put(change_count, 0);
    if hr < 0 {
        return hr;
    }
    put(changes, std::ptr::null())
}

pub extern "system" fn PartyFinishProcessingStateChanges(
    _handle: *const c_void,
    _change_count: u32,
    _changes: *const *const c_void,
) -> HRESULT {
    S_OK
}

pub extern "system" fn PartyCreateLocalUser(
    _handle: *const c_void,
    _xuid: u64,
    local_user: *mut *const c_void,
) -> HRESULT {
    put(local_user, (&raw const PARTY_USER).cast())
}

pub extern "system" fn PartyDestroyLocalUser(
    _handle: *const c_void,
    _local_user: *const c_void,
    _async_identifier: *mut c_void,
) -> HRESULT {
    S_OK
}

pub extern "system" fn PartyConnectToNetwork(
    _handle: *const c_void,
    _network_descriptor: *const c_void,
    _async_identifier: *mut c_void,
    network: *mut *const c_void,
) -> HRESULT {
    if !network.is_null() {
        // SAFETY: checked non-null; null out handle when offline connection fails.
        unsafe { network.write(std::ptr::null()) };
    }
    xnetworking::UNREACHABLE
}

pub extern "system" fn PartyGetErrorMessage(
    _handle: *const c_void,
    _error: i32,
    message: *mut *const c_char,
) -> HRESULT {
    if message.is_null() {
        return E_INVALIDARG;
    }
    put(message, c"offline".as_ptr())
}

pub extern "system" fn GameChat2Initialize(
    _max_chat_users: u32,
    _flags: u32,
    out: *mut *const c_void,
) -> HRESULT {
    if out.is_null() {
        return S_OK;
    }
    put(out, (&raw const GAMECHAT_HANDLE).cast())
}

pub extern "system" fn GameChat2Cleanup() -> HRESULT {
    S_OK
}

pub extern "system" fn GameChat2StartProcessingStateChanges(
    change_count: *mut u32,
    changes: *mut *const *const c_void,
) -> HRESULT {
    let hr = put(change_count, 0);
    if hr < 0 {
        return hr;
    }
    put(changes, std::ptr::null())
}

pub extern "system" fn GameChat2FinishProcessingStateChanges(
    _change_count: u32,
    _changes: *const *const c_void,
) -> HRESULT {
    S_OK
}

pub extern "system" fn GameChat2AddLocalUser(_xuid: u64) -> HRESULT {
    S_OK
}

pub extern "system" fn GameChat2RemoveUser(_xuid: u64) -> HRESULT {
    S_OK
}

pub extern "system" fn XClosedCaptionGetProperties(
    properties: *mut XClosedCaptionProperties,
) -> HRESULT {
    closed_caption_get_properties(properties)
}

pub extern "system" fn XClosedCaptionSetEnabled(enabled: bool) -> HRESULT {
    closed_caption_set_enabled(enabled)
}

pub extern "system" fn XHighContrastGetMode(mode: *mut u32) -> HRESULT {
    high_contrast_get_mode(mode)
}

pub extern "system" fn XSpeechToTextSetPositionHint(_location: u32) -> HRESULT {
    S_OK
}

pub extern "system" fn XSpeechToTextSendString(
    _speaker: *const c_char,
    _content: *const c_char,
    _speech_type: u32,
) -> HRESULT {
    S_OK
}

pub extern "system" fn XSpeechToTextBeginHypothesisString(
    _speaker: *const c_char,
    _content: *const c_char,
    _speech_type: u32,
    hypothesis_id: *mut u32,
) -> HRESULT {
    speech_to_text_begin(hypothesis_id)
}

pub extern "system" fn XSpeechToTextUpdateHypothesisString(
    _hypothesis_id: u32,
    _content: *const c_char,
) -> HRESULT {
    S_OK
}

pub extern "system" fn XSpeechToTextFinalizeHypothesisString(
    _hypothesis_id: u32,
    _content: *const c_char,
) -> HRESULT {
    S_OK
}

pub extern "system" fn XSpeechToTextCancelHypothesisString(_hypothesis_id: u32) -> HRESULT {
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "party",
        dlls: &["party.dll", "partyxboxlive.dll", "gamechat2.dll", "xaccessibility.dll"],
        exports: vec![
            hle_export!(PartyInitialize),
            hle_export!(PartyCleanup),
            hle_export!(PartyStartProcessingStateChanges),
            hle_export!(PartyFinishProcessingStateChanges),
            hle_export!(PartyCreateLocalUser),
            hle_export!(PartyDestroyLocalUser),
            hle_export!(PartyConnectToNetwork),
            hle_export!(PartyGetErrorMessage),
            hle_export!(GameChat2Initialize),
            hle_export!(GameChat2Cleanup),
            hle_export!(GameChat2StartProcessingStateChanges),
            hle_export!(GameChat2FinishProcessingStateChanges),
            hle_export!(GameChat2AddLocalUser),
            hle_export!(GameChat2RemoveUser),
            hle_export!(XClosedCaptionGetProperties),
            hle_export!(XClosedCaptionSetEnabled),
            hle_export!(XHighContrastGetMode),
            hle_export!(XSpeechToTextSetPositionHint),
            hle_export!(XSpeechToTextSendString),
            hle_export!(XSpeechToTextBeginHypothesisString),
            hle_export!(XSpeechToTextUpdateHypothesisString),
            hle_export!(XSpeechToTextFinalizeHypothesisString),
            hle_export!(XSpeechToTextCancelHypothesisString),
        ],
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use boxon_loader::{ImportResolver, Provenance, Resolution};
    use boxon_pe::ImportSymbol;

    use super::*;
    use crate::modules::{speech, xgameruntime};
    use crate::{HleResolver, HostPolicy};

    #[test]
    fn party_gamechat2_and_xaccessibility_offline_stubs() {
        let mut party = std::ptr::null();
        assert_eq!(PartyInitialize(c"44440001".as_ptr(), &mut party), S_OK);
        assert!(!party.is_null());

        let mut count = 99u32;
        let mut changes = std::ptr::dangling();
        assert_eq!(
            PartyStartProcessingStateChanges(party, &mut count, &mut changes),
            S_OK
        );
        assert_eq!(count, 0);
        assert!(changes.is_null());
        assert_eq!(PartyFinishProcessingStateChanges(party, 0, changes), S_OK);

        let mut net = std::ptr::dangling();
        assert_eq!(
            PartyConnectToNetwork(
                party,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut net,
            ),
            xnetworking::UNREACHABLE
        );
        assert!(net.is_null());

        let mut err_msg = std::ptr::null();
        assert_eq!(PartyGetErrorMessage(party, xnetworking::UNREACHABLE, &mut err_msg), S_OK);
        // SAFETY: `PartyGetErrorMessage` returns a static NUL-terminated string.
        assert_eq!(unsafe { CStr::from_ptr(err_msg) }, c"offline");
        assert_eq!(PartyCleanup(party), S_OK);

        let mut chat = std::ptr::null();
        assert_eq!(GameChat2Initialize(8, 0, &mut chat), S_OK);
        assert_eq!(GameChat2AddLocalUser(1), S_OK);
        assert_eq!(GameChat2StartProcessingStateChanges(&mut count, &mut changes), S_OK);
        assert_eq!(count, 0);
        assert_eq!(GameChat2FinishProcessingStateChanges(0, changes), S_OK);
        assert_eq!(GameChat2Cleanup(), S_OK);

        assert_eq!(XClosedCaptionSetEnabled(true), S_OK);
        let mut props = speech::XClosedCaptionProperties::default();
        assert_eq!(XClosedCaptionGetProperties(&mut props), S_OK);
        assert!(props.enabled);
        let mut mode = 9u32;
        assert_eq!(XHighContrastGetMode(&mut mode), S_OK);
        assert_eq!(mode, 0);
        let mut hyp_id = 0u32;
        assert_eq!(
            XSpeechToTextBeginHypothesisString(c"Player".as_ptr(), c"hi".as_ptr(), 0, &mut hyp_id),
            S_OK
        );
        assert_ne!(hyp_id, 0);
        assert_eq!(XSpeechToTextFinalizeHypothesisString(hyp_id, c"hi".as_ptr()), S_OK);

        // Verify COM QueryApiImpl for the XAccessibility / speech provider succeeds.
        let mut com_obj = std::ptr::null_mut();
        assert_eq!(
            xgameruntime::QueryApiImpl(&speech::PROVIDER, &speech::IID, &mut com_obj),
            S_OK
        );
        assert!(!com_obj.is_null());

        let resolver = HleResolver::new(HostPolicy::none());
        for (dll, name) in [
            ("party.dll", "PartyInitialize"),
            ("partyxboxlive.dll", "PartyConnectToNetwork"),
            ("gamechat2.dll", "GameChat2Initialize"),
            ("xaccessibility.dll", "XHighContrastGetMode"),
        ] {
            let sym = ImportSymbol::Name {
                hint: 0,
                name: name.into(),
            };
            assert!(
                matches!(
                    resolver.resolve(dll, &sym),
                    Resolution::Found {
                        provenance: Provenance::Hle,
                        ..
                    }
                ),
                "{dll}!{name}"
            );
        }
    }
}
