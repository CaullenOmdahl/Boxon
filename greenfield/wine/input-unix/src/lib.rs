//! Boxon's native Linux controller backend (`#296`): a Wine unix library that reads and drives
//! pads with SDL3, so a run under Wine / Proton no longer goes through Wine's HID / XInput
//! translation (`SetupDi*` / `HidD_*` -> winebus -> hidraw).
//!
//! Built as `libboxon_input_unix.so` (`tools/build-boxon-vulkan.sh`, in its own cargo
//! invocation: never with `translate-dir`, AGENTS.md Rule 3) and loaded by the PE side exactly
//! like `libvkback_unix.so`: `NtQueryVirtualMemory(MemoryWineLoadUnixLibByName)` with its path,
//! or the builtin stub `boxon_input.dll` paired with `x86_64-unix/boxon_input.so` on
//! `WINEDLLPATH` (`boxon-gpu-vk` `unixgate::load_unixlib`). Wine looks up
//! [`__wine_unix_call_funcs`]; the PE side (`boxon-hle` `modules::sdl_pads`) calls an entry
//! through `__wine_unix_call_dispatcher(handle, op, args)`. An entry is `NTSTATUS (*)(void *)`.
//!
//! * ABI: `input_abi` (versioned, fixed-layout structs; a mismatch is refused, never guessed).
//! * SDL3 is loaded at run time ([`dl::DlSdl`], `dlopen("libSDL3.so.0")`); without it
//!   `op::INIT` reports `ST_NO_SDL` and the PE side keeps Wine's HID path.
//! * The logic ([`core::Core`]) runs over the [`sdl::Sdl`] trait and is tested with a fake;
//!   no test opens a device or calls `SDL_Init`.
//!
//! Threading: every entry takes the library's one mutex ([`State`]) except `op::HELLO` (no state)
//! and `op::QUIET` (try-lock: a crash path must not wait). Every entry catches panics: an
//! `extern "C"` function must not unwind into Wine.
//!
//! Process end: the PE side calls `op::SHUTDOWN` from `modules::before_process_end` before
//! `unixgate::close`, which waits for the calls under way (the same drain as `vkback`'s), so no
//! thread is inside this library when Wine ends the threads.

pub mod core;
#[cfg(unix)]
pub mod dl;
pub mod sdl;

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};

use input_abi::{
    ABI_VERSION, Bare, Effect, Header, Hello, Init, MAGIC, Output, Poll, ST_BAD_ARGS, ST_BUSY,
    ST_NO_SDL, ST_NOT_READY, ST_OK, ST_PANIC, ST_REFUSED, ST_SDL_FAILED, ST_VERSION,
    STATUS_INVALID_PARAMETER, STATUS_REVISION_MISMATCH, STATUS_SUCCESS, Wire, get_str, op, put_str,
};

use crate::core::Core;
use crate::sdl::Sdl;

/// The library's state.
pub enum State<S> {
    /// Loaded, `op::INIT` not yet (or it failed: it may be retried).
    Idle,
    Running(Core<S>),
    /// `op::SHUTDOWN` ran; SDL is gone for the life of the process.
    Shut,
}

fn lock<S>(state: &Mutex<State<S>>) -> MutexGuard<'_, State<S>> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Checks `args` as a `T` and runs `f` on it, catching a panic. Returns the NTSTATUS.
///
/// INVARIANT (#296): nothing past the header of a struct from another ABI version (or of
/// another size) is read or written; the header's status says why (`ST_VERSION`).
///
/// # Safety
/// `args` is null or points to at least a [`Header`], and to a whole `T` when the header says
/// it is one (the PE side's contract).
unsafe fn with<T: Wire>(args: *mut c_void, f: impl FnOnce(&mut T) -> i32) -> i32 {
    if args.is_null() {
        return STATUS_INVALID_PARAMETER;
    }
    // SAFETY: at least a header (caller).
    let header = unsafe { &mut *args.cast::<Header>() };
    if let Err(status) = header.check::<T>() {
        if header.magic == MAGIC {
            header.status = ST_VERSION;
        }
        return status;
    }
    // SAFETY: a whole `T` (the header says so; caller).
    let call = unsafe { &mut *args.cast::<T>() };
    let status = catch_unwind(AssertUnwindSafe(|| f(call))).unwrap_or(ST_PANIC);
    // SAFETY: as above; re-borrowed after `f` is done with the struct.
    unsafe { (*args.cast::<Header>()).status = status };
    STATUS_SUCCESS
}

/// One call: `op` on `args`, against `state`, loading SDL with `load` at `op::INIT`.
///
/// # Safety
/// As `with` (header check, panic catch) for the struct of `op`.
pub unsafe fn dispatch<S: Sdl>(
    state: &Mutex<State<S>>,
    load: impl FnOnce() -> Result<S, String>,
    op: u32,
    args: *mut c_void,
) -> i32 {
    // SAFETY: every arm hands `args` to the checker of `op`'s struct (caller's contract).
    unsafe { dispatch_checked(state, load, op, args) }
}

/// [`dispatch`]'s body.
///
/// # Safety
/// As [`dispatch`].
unsafe fn dispatch_checked<S: Sdl>(
    state: &Mutex<State<S>>,
    load: impl FnOnce() -> Result<S, String>,
    op: u32,
    args: *mut c_void,
) -> i32 {
    // SAFETY: in every arm `args` is `op`'s struct (caller); `with` checks it before reading.
    unsafe {
        match op {
            op::HELLO => hello(args),
            op::INIT => {
                with::<Init>(args, |init| {
                    let mut state = lock(state);
                    match &*state {
                        State::Running(_) => return ST_OK,
                        State::Shut => return ST_NOT_READY,
                        State::Idle => {}
                    }
                    let sdl = match load() {
                        Ok(sdl) => sdl,
                        Err(why) => {
                            put_str(&mut init.error, &why);
                            return ST_NO_SDL;
                        }
                    };
                    let lines = if init.mappings_ptr == 0 || init.mappings_len == 0 {
                        String::new()
                    } else {
                        // The PE side's buffer of `mappings_len` bytes, alive for the call.
                        let bytes = std::slice::from_raw_parts(
                            init.mappings_ptr as *const u8,
                            init.mappings_len as usize,
                        );
                        String::from_utf8_lossy(bytes).into_owned()
                    };
                    match Core::start(sdl, &lines) {
                        Ok((core, started)) => {
                            init.sdl_version = started.sdl_version;
                            init.mappings_added = started.mappings_added;
                            init.mappings_failed = started.mappings_failed;
                            *state = State::Running(core);
                            ST_OK
                        }
                        Err(why) => {
                            put_str(&mut init.error, &why);
                            ST_SDL_FAILED
                        }
                    }
                })
            }
            op::POLL => with::<Poll>(args, |poll| match &mut *lock(state) {
                State::Running(core) => {
                    core.poll(poll);
                    ST_OK
                }
                _ => {
                    poll.count = 0;
                    ST_NOT_READY
                }
            }),
            op::OUTPUT => with::<Output>(args, |out| match &mut *lock(state) {
                State::Running(core) => {
                    let (status, applied) = core.output(out);
                    out.applied = applied;
                    status
                }
                _ => ST_NOT_READY,
            }),
            op::EFFECT => with::<Effect>(args, |effect| {
                let Some(bytes) = effect.bytes() else {
                    return ST_BAD_ARGS;
                };
                match &mut *lock(state) {
                    // INVARIANT (#296): a packet SDL refuses (no HIDAPI driver for the pad) is
                    // reported, so the PE side falls back to rumble and LED (`sdl_pads::UnixSink`)
                    // instead of a DualSense that plays nothing.
                    State::Running(core) => match core.effect(effect.id, bytes) {
                        Ok(true) => ST_OK,
                        Ok(false) => ST_REFUSED,
                        Err(status) => status,
                    },
                    _ => ST_NOT_READY,
                }
            }),
            op::SHUTDOWN => with::<Bare>(args, |_| {
                let mut state = lock(state);
                if let State::Running(core) = std::mem::replace(&mut *state, State::Shut) {
                    core.shutdown();
                }
                ST_OK
            }),
            op::QUIET => with::<Bare>(args, |_| match state.try_lock() {
                Ok(mut guard) => quiet(&mut guard),
                Err(TryLockError::Poisoned(e)) => quiet(&mut e.into_inner()),
                Err(TryLockError::WouldBlock) => ST_BUSY,
            }),
            _ => STATUS_INVALID_PARAMETER,
        }
    }
}

fn quiet<S: Sdl>(state: &mut State<S>) -> i32 {
    match state {
        State::Running(core) => {
            core.quiet();
            ST_OK
        }
        _ => ST_NOT_READY,
    }
}

/// `op::HELLO`: answers the library's version whatever the caller's, so the PE side can refuse a
/// mismatch too; the status says whether the versions agree.
///
/// # Safety
/// `args` is null or a [`Hello`] (its layout is frozen).
unsafe fn hello(args: *mut c_void) -> i32 {
    if args.is_null() {
        return STATUS_INVALID_PARAMETER;
    }
    // SAFETY: a `Hello` (caller).
    let hello = unsafe { &mut *args.cast::<Hello>() };
    if hello.header.magic != MAGIC || hello.header.size != size_of::<Hello>() as u32 {
        return STATUS_INVALID_PARAMETER;
    }
    hello.unix_version = ABI_VERSION;
    hello.op_count = op::COUNT;
    if hello.header.version == ABI_VERSION {
        hello.header.status = ST_OK;
        STATUS_SUCCESS
    } else {
        hello.header.status = ST_VERSION;
        STATUS_REVISION_MISMATCH
    }
}

#[cfg(unix)]
mod entries {
    use super::*;
    use crate::dl::DlSdl;

    static STATE: Mutex<State<DlSdl>> = Mutex::new(State::Idle);

    macro_rules! entry {
        ($name:ident, $op:expr) => {
            extern "C" fn $name(args: *mut c_void) -> i32 {
                // SAFETY: Wine passes the PE side's argument pointer for this op unchanged.
                unsafe { dispatch(&STATE, DlSdl::load, $op, args) }
            }
        };
    }

    entry!(hello, op::HELLO);
    entry!(init, op::INIT);
    entry!(poll, op::POLL);
    entry!(output, op::OUTPUT);
    entry!(effect, op::EFFECT);
    entry!(shutdown, op::SHUTDOWN);
    entry!(quiet, op::QUIET);

    /// Wine's unix-call table, indexed by `input_abi::op`.
    #[unsafe(no_mangle)]
    pub static __wine_unix_call_funcs: [extern "C" fn(*mut c_void) -> i32; op::COUNT as usize] =
        [hello, init, poll, output, effect, shutdown, quiet];
}

#[cfg(unix)]
pub use entries::__wine_unix_call_funcs;

/// The library's message for a failed `op::INIT` (for logs and tests).
pub fn init_error(init: &Init) -> String {
    get_str(&init.error)
}

#[cfg(test)]
mod tests {
    use input_abi::{OUT_RUMBLE, OUT_TRIGGERS, PS5_RELEASE_EFFECT, ST_NO_DEVICE, button, get_str};

    use super::*;
    use crate::core::fake::{Call, FakeSdl, dualsense, xbox_series};

    fn call<T: Wire>(state: &Mutex<State<FakeSdl>>, op: u32, args: &mut T) -> i32 {
        call_with(state, FakeSdl::default, op, args)
    }

    fn call_with<T: Wire>(
        state: &Mutex<State<FakeSdl>>,
        sdl: impl FnOnce() -> FakeSdl,
        op: u32,
        args: &mut T,
    ) -> i32 {
        // SAFETY: `args` is a whole `T`, the struct of `op` in every test.
        unsafe { dispatch(state, || Ok(sdl()), op, (args as *mut T).cast()) }
    }

    #[test]
    fn hello_answers_its_version_and_refuses_another() {
        let mut hello = Hello::new();
        // SAFETY: a `Hello`.
        let status = unsafe { super::hello((&raw mut hello).cast()) };
        assert_eq!(status, STATUS_SUCCESS);
        assert_eq!(
            (hello.unix_version, hello.op_count),
            (ABI_VERSION, op::COUNT)
        );
        assert_eq!(hello.header.status, ST_OK);

        let mut newer = Hello::new();
        newer.header.version = ABI_VERSION + 1;
        // SAFETY: a `Hello`.
        let status = unsafe { super::hello((&raw mut newer).cast()) };
        assert_eq!(status, STATUS_REVISION_MISMATCH);
        assert_eq!(newer.header.status, ST_VERSION);
        assert_eq!(
            newer.unix_version, ABI_VERSION,
            "still says which version it is"
        );
        // SAFETY: null is refused before it is read.
        let status = unsafe { super::hello(std::ptr::null_mut()) };
        assert_eq!(status, STATUS_INVALID_PARAMETER);
    }

    #[test]
    fn a_struct_of_another_version_is_never_read() {
        let state = Mutex::new(State::Idle);
        let mut poll = Poll::new();
        poll.header.version = ABI_VERSION + 1;
        poll.count = 77;
        assert_eq!(call(&state, op::POLL, &mut poll), STATUS_REVISION_MISMATCH);
        assert_eq!(poll.header.status, ST_VERSION);
        assert_eq!(poll.count, 77, "nothing past the header was written");

        let mut output = Output::new(1);
        output.header.size -= 4;
        assert_eq!(
            call(&state, op::OUTPUT, &mut output),
            STATUS_REVISION_MISMATCH
        );
        let mut bare = Bare::new();
        bare.header.magic = 0;
        assert_eq!(
            call(&state, op::SHUTDOWN, &mut bare),
            STATUS_INVALID_PARAMETER
        );
        assert_eq!(bare.header.status, ST_OK, "a bad magic is not written to");
        assert!(matches!(*lock(&state), State::Idle));
        assert_eq!(call(&state, 99, &mut Bare::new()), STATUS_INVALID_PARAMETER);
    }

    #[test]
    fn init_poll_output_and_shutdown_round_trip_through_the_abi() {
        let state = Mutex::new(State::Idle);
        // Before init: not ready.
        let mut poll = Poll::new();
        assert_eq!(call(&state, op::POLL, &mut poll), STATUS_SUCCESS);
        assert_eq!(poll.header.status, ST_NOT_READY);

        let lines = b"030000005e040000130b000000000000,Pad,a:b0,platform:Linux,\n";
        let mut init = Init::new(lines);
        let mut sdl = FakeSdl::default();
        sdl.plug(7, xbox_series());
        sdl.plug(9, dualsense());
        let log = sdl.log.clone();
        assert_eq!(
            call_with(&state, || sdl, op::INIT, &mut init),
            STATUS_SUCCESS
        );
        assert_eq!(init.header.status, ST_OK);
        assert_eq!((init.sdl_version, init.mappings_added), (3_004_022, 1));
        assert!(log.calls().contains(&Call::Mapping(
            "030000005e040000130b000000000000,Pad,a:b0,platform:Linux,".into()
        )));
        // A second init is a no-op that succeeds.
        let mut again = Init::new(&[]);
        assert_eq!(call(&state, op::INIT, &mut again), STATUS_SUCCESS);
        assert_eq!(again.header.status, ST_OK);

        assert_eq!(call(&state, op::POLL, &mut poll), STATUS_SUCCESS);
        assert_eq!(poll.header.status, ST_OK);
        let pads = poll.pads();
        assert_eq!(pads.len(), 2);
        assert_eq!((pads[0].id, pads[1].id), (7, 9));
        assert!(pads[0].held(button::SOUTH));
        assert_eq!(get_str(&pads[1].name), "DualSense Wireless Controller");

        let mut out = Output::new(7);
        (out.flags, out.low, out.right_trigger) = (OUT_RUMBLE | OUT_TRIGGERS, 1, 2);
        assert_eq!(call(&state, op::OUTPUT, &mut out), STATUS_SUCCESS);
        assert_eq!(
            (out.header.status, out.applied),
            (ST_OK, OUT_RUMBLE | OUT_TRIGGERS)
        );
        let mut gone = Output::new(5);
        call(&state, op::OUTPUT, &mut gone);
        assert_eq!(gone.header.status, ST_NO_DEVICE);

        let mut effect = Effect::new(9, &PS5_RELEASE_EFFECT).unwrap();
        assert_eq!(call(&state, op::EFFECT, &mut effect), STATUS_SUCCESS);
        assert_eq!(effect.header.status, ST_OK);
        effect.len = 999;
        call(&state, op::EFFECT, &mut effect);
        assert_eq!(effect.header.status, ST_BAD_ARGS);
        // SDL without its HIDAPI driver for the pad refuses effect packets: the PE side is
        // told, so it falls back to rumble and LED.
        if let State::Running(core) = &mut *lock(&state) {
            core.sdl_mut().refuse_effects = true;
        }
        let mut refused = Effect::new(9, &PS5_RELEASE_EFFECT).unwrap();
        assert_eq!(call(&state, op::EFFECT, &mut refused), STATUS_SUCCESS);
        assert_eq!(refused.header.status, ST_REFUSED);
        if let State::Running(core) = &mut *lock(&state) {
            core.sdl_mut().refuse_effects = false;
        }

        let mut quiet = Bare::new();
        assert_eq!(call(&state, op::QUIET, &mut quiet), STATUS_SUCCESS);
        assert_eq!(quiet.header.status, ST_OK);
        // Quiet does not wait for a busy library.
        {
            let _held = lock(&state);
            let mut busy = Bare::new();
            assert_eq!(call(&state, op::QUIET, &mut busy), STATUS_SUCCESS);
            assert_eq!(busy.header.status, ST_BUSY);
        }

        let mut shutdown = Bare::new();
        assert_eq!(call(&state, op::SHUTDOWN, &mut shutdown), STATUS_SUCCESS);
        assert!(
            log.calls()
                .ends_with(&[Call::Close(7), Call::Close(9), Call::Quit])
        );
        // Shut for good.
        assert_eq!(call(&state, op::INIT, &mut Init::new(&[])), STATUS_SUCCESS);
        let mut late = Init::new(&[]);
        call(&state, op::INIT, &mut late);
        assert_eq!(late.header.status, ST_NOT_READY);
        call(&state, op::POLL, &mut poll);
        assert_eq!((poll.header.status, poll.count), (ST_NOT_READY, 0));
    }

    #[test]
    fn a_missing_or_failing_sdl_reports_why_and_can_be_retried() {
        let state: Mutex<State<FakeSdl>> = Mutex::new(State::Idle);
        let mut init = Init::new(&[]);
        // SAFETY: an `Init`.
        let status = unsafe {
            dispatch(
                &state,
                || Err("SDL3 not found (libSDL3.so.0: cannot open shared object file)".into()),
                op::INIT,
                (&raw mut init).cast(),
            )
        };
        assert_eq!(status, STATUS_SUCCESS);
        assert_eq!(init.header.status, ST_NO_SDL);
        assert!(init_error(&init).starts_with("SDL3 not found"));

        let mut init = Init::new(&[]);
        let failing = || FakeSdl {
            init_error: Some("SDL_Init: no udev".into()),
            ..FakeSdl::default()
        };
        call_with(&state, failing, op::INIT, &mut init);
        assert_eq!(init.header.status, ST_SDL_FAILED);
        assert_eq!(init_error(&init), "SDL_Init: no udev");
        assert!(matches!(*lock(&state), State::Idle));

        let mut init = Init::new(&[]);
        call(&state, op::INIT, &mut init);
        assert_eq!(init.header.status, ST_OK);
    }

    #[cfg(unix)]
    #[test]
    fn the_exported_table_has_every_op() {
        assert_eq!(__wine_unix_call_funcs.len(), op::COUNT as usize);
        let mut hello = Hello::new();
        // Entry 0 is hello, which touches no SDL state.
        assert_eq!(
            __wine_unix_call_funcs[op::HELLO as usize]((&raw mut hello).cast()),
            0
        );
        assert_eq!(hello.unix_version, ABI_VERSION);
    }

    /// The function table resolves against the SDL3 installed here (dlopen + dlsym only: no
    /// `SDL_Init`, no device). A machine without SDL3 reports it the way `op::INIT` would.
    #[cfg(unix)]
    #[test]
    fn sdl3_resolves_or_reports_itself_missing() {
        match crate::dl::DlSdl::load() {
            Ok(_) => {}
            Err(why) => assert!(
                why.starts_with("SDL3 not found") || why.contains("SDL 3.2"),
                "{why}"
            ),
        }
    }
}
