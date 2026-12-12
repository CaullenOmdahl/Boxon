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
//! * SDL3 is loaded at run time ([`dl::DlSdl`]: `BOXON_SDL3_LIB`, else a `libSDL3.so.0` bundled
//!   next to this library, else the system's); without one `op::INIT` reports `ST_NO_SDL` and
//!   the PE side keeps Wine's HID path. `op::INIT` reports which one loaded (`Init::sdl_from`).
//! * The logic ([`core::Core`]) runs over the [`sdl::Sdl`] trait and is tested with a fake;
//!   no test opens a device or calls `SDL_Init`.
//!
//! Threading: every entry takes the library's one mutex ([`Library`]'s [`State`]) except
//! `op::HELLO` (no state), `op::QUIET` (try-lock only) and `op::SHUTDOWN` (try-lock for at most
//! [`SHUTDOWN_WAIT`]): the stop path never waits on a lock a faulting thread may hold. When the
//! lock is busy they set [`Library`]'s lock-free stop request, which the call holding the lock
//! carries out before it unlocks (or the next call as it locks). Every entry catches panics: an
//! `extern "C"` function must not unwind into Wine.
//!
//! Process end: the PE side calls `op::SHUTDOWN` from `modules::before_process_end` before
//! `unixgate::close`, which waits (at most its drain time) for the calls under way, so no thread
//! is inside this library when Wine ends the threads.

pub mod core;
#[cfg(unix)]
pub mod dl;
pub mod sdl;

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::{Duration, Instant};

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

/// How long `op::SHUTDOWN` waits for the library's lock before it leaves a stop request instead.
pub const SHUTDOWN_WAIT: Duration = Duration::from_millis(100);

/// The library: its [`State`] behind the one mutex, and a stop request that needs no lock.
pub struct Library<S> {
    state: Mutex<State<S>>,
    /// Set by a stop (`op::QUIET`, `op::SHUTDOWN`) that found the lock held; carried out by
    /// whoever holds or next takes the lock ([`Library::locked`]).
    stop: AtomicBool,
}

impl<S> Default for Library<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> Library<S> {
    pub const fn new() -> Library<S> {
        Library {
            state: Mutex::new(State::Idle),
            stop: AtomicBool::new(false),
        }
    }

    /// The state, for tests.
    #[cfg(test)]
    fn lock(&self) -> MutexGuard<'_, State<S>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The state without waiting: `None` when another call holds it.
    fn try_lock(&self) -> Option<MutexGuard<'_, State<S>>> {
        match self.state.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }
}

impl<S: Sdl> Library<S> {
    /// Runs `f` under the lock, carrying out a pending stop request as it locks and as it unlocks.
    ///
    /// INVARIANT (#296): a stop that found the lock held is never lost. The holder may be a
    /// normal call (it carries the stop out before it unlocks) or a thread that faulted inside
    /// SDL and never unlocks (then nothing can stop the pads from here; the PE side never waits
    /// on it, `crate` docs).
    fn locked<R>(&self, f: impl FnOnce(&mut State<S>) -> R) -> R {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.carry_out_stop(&mut state);
        let result = f(&mut state);
        self.carry_out_stop(&mut state);
        result
    }

    fn carry_out_stop(&self, state: &mut State<S>) {
        if self.stop.swap(false, Ordering::AcqRel)
            && let State::Running(core) = state
        {
            core.quiet();
        }
    }

    /// `op::QUIET`: stops every motor now, or leaves the stop to the call holding the lock.
    ///
    /// INVARIANT (#296): never waits. The request is set before the try-lock, so a holder that
    /// unlocks between the two still finds it (or the next call does).
    fn quiet(&self) -> i32 {
        self.stop.store(true, Ordering::Release);
        let Some(mut state) = self.try_lock() else {
            return ST_BUSY;
        };
        self.stop.store(false, Ordering::Release);
        match &mut *state {
            State::Running(core) => {
                core.quiet();
                ST_OK
            }
            _ => ST_NOT_READY,
        }
    }

    /// `op::SHUTDOWN`: stops, darkens and closes every pad and quits SDL, waiting at most
    /// [`SHUTDOWN_WAIT`] for the lock; past that it leaves a stop request (as [`Library::quiet`]).
    ///
    /// INVARIANT (#296): the exit path waits a bounded time, never on a lock a thread that
    /// faulted inside SDL may hold for good.
    fn shutdown(&self) -> i32 {
        let deadline = Instant::now() + SHUTDOWN_WAIT;
        let mut state = loop {
            if let Some(state) = self.try_lock() {
                break state;
            }
            if Instant::now() >= deadline {
                self.stop.store(true, Ordering::Release);
                return ST_BUSY;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        self.stop.store(false, Ordering::Release);
        if let State::Running(core) = std::mem::replace(&mut *state, State::Shut) {
            core.shutdown();
        }
        ST_OK
    }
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

/// One call: `op` on `args`, against `lib`, loading SDL with `load` at `op::INIT`.
///
/// # Safety
/// As `with` (header check, panic catch) for the struct of `op`.
pub unsafe fn dispatch<S: Sdl>(
    lib: &Library<S>,
    load: impl FnOnce() -> Result<S, String>,
    op: u32,
    args: *mut c_void,
) -> i32 {
    // SAFETY: every arm hands `args` to the checker of `op`'s struct (caller's contract).
    unsafe { dispatch_checked(lib, load, op, args) }
}

/// [`dispatch`]'s body.
///
/// # Safety
/// As [`dispatch`].
unsafe fn dispatch_checked<S: Sdl>(
    lib: &Library<S>,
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
                    lib.locked(|state| {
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
                                put_str(&mut init.sdl_from, &started.sdl_from);
                                *state = State::Running(core);
                                ST_OK
                            }
                            Err(why) => {
                                put_str(&mut init.error, &why);
                                ST_SDL_FAILED
                            }
                        }
                    })
                })
            }
            op::POLL => with::<Poll>(args, |poll| {
                lib.locked(|state| match state {
                    State::Running(core) => {
                        core.poll(poll);
                        ST_OK
                    }
                    _ => {
                        poll.count = 0;
                        ST_NOT_READY
                    }
                })
            }),
            op::OUTPUT => with::<Output>(args, |out| {
                lib.locked(|state| match state {
                    State::Running(core) => {
                        let (status, applied) = core.output(out);
                        out.applied = applied;
                        status
                    }
                    _ => ST_NOT_READY,
                })
            }),
            op::EFFECT => with::<Effect>(args, |effect| {
                let Some(bytes) = effect.bytes() else {
                    return ST_BAD_ARGS;
                };
                lib.locked(|state| match state {
                    // INVARIANT (#296): a packet SDL refuses (no HIDAPI driver for the pad) is
                    // reported, so the PE side falls back to rumble and LED (`sdl_pads::UnixSink`)
                    // instead of a DualSense that plays nothing.
                    State::Running(core) => match core.effect(effect.id, bytes) {
                        Ok(true) => ST_OK,
                        Ok(false) => ST_REFUSED,
                        Err(status) => status,
                    },
                    _ => ST_NOT_READY,
                })
            }),
            op::SHUTDOWN => with::<Bare>(args, |_| lib.shutdown()),
            op::QUIET => with::<Bare>(args, |_| lib.quiet()),
            _ => STATUS_INVALID_PARAMETER,
        }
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

    static LIBRARY: Library<DlSdl> = Library::new();

    macro_rules! entry {
        ($name:ident, $op:expr) => {
            extern "C" fn $name(args: *mut c_void) -> i32 {
                // SAFETY: Wine passes the PE side's argument pointer for this op unchanged.
                unsafe { dispatch(&LIBRARY, DlSdl::load, $op, args) }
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
    use std::time::Instant;

    use super::*;
    use crate::core::fake::{Call, FakeSdl, dualsense, xbox_series};

    fn call<T: Wire>(state: &Library<FakeSdl>, op: u32, args: &mut T) -> i32 {
        call_with(state, FakeSdl::default, op, args)
    }

    fn call_with<T: Wire>(
        state: &Library<FakeSdl>,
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
        let state = Library::new();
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
        assert!(matches!(*state.lock(), State::Idle));
        assert_eq!(call(&state, 99, &mut Bare::new()), STATUS_INVALID_PARAMETER);
    }

    #[test]
    fn init_poll_output_and_shutdown_round_trip_through_the_abi() {
        let state = Library::new();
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
        assert_eq!(
            get_str(&init.sdl_from),
            "bundled: /opt/boxon/libSDL3.so.0",
            "which SDL3 loaded goes back to the PE side's log"
        );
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
        if let State::Running(core) = &mut *state.lock() {
            core.sdl_mut().refuse_effects = true;
        }
        let mut refused = Effect::new(9, &PS5_RELEASE_EFFECT).unwrap();
        assert_eq!(call(&state, op::EFFECT, &mut refused), STATUS_SUCCESS);
        assert_eq!(refused.header.status, ST_REFUSED);
        if let State::Running(core) = &mut *state.lock() {
            core.sdl_mut().refuse_effects = false;
        }

        let mut quiet = Bare::new();
        assert_eq!(call(&state, op::QUIET, &mut quiet), STATUS_SUCCESS);
        assert_eq!(quiet.header.status, ST_OK);
        // Quiet does not wait for a busy library.
        {
            let _held = state.lock();
            let mut busy = Bare::new();
            assert_eq!(call(&state, op::QUIET, &mut busy), STATUS_SUCCESS);
            assert_eq!(busy.header.status, ST_BUSY);
        }

        let mut shutdown = Bare::new();
        assert_eq!(call(&state, op::SHUTDOWN, &mut shutdown), STATUS_SUCCESS);
        assert!(log.calls().ends_with(&[
            Call::Close(7),
            Call::Led(9, [0; 3]),
            Call::Player(9, -1),
            Call::Close(9),
            Call::Quit
        ]));
        // Shut for good.
        assert_eq!(call(&state, op::INIT, &mut Init::new(&[])), STATUS_SUCCESS);
        let mut late = Init::new(&[]);
        call(&state, op::INIT, &mut late);
        assert_eq!(late.header.status, ST_NOT_READY);
        call(&state, op::POLL, &mut poll);
        assert_eq!((poll.header.status, poll.count), (ST_NOT_READY, 0));
    }

    /// INVARIANT (#296) P5: the crash / exit stop path never waits on a call stuck inside SDL
    /// with the library's lock held. `op::QUIET` answers at once and `op::SHUTDOWN` within its
    /// bound, both with `ST_BUSY`; the stuck call carries the stop out before it unlocks, so the
    /// motors stop as soon as it comes back.
    #[test]
    fn the_stop_path_never_waits_on_a_call_stuck_inside_sdl() {
        let state: Library<FakeSdl> = Library::new();
        let (entered_tx, entered) = std::sync::mpsc::channel();
        let (release, release_rx) = std::sync::mpsc::channel();
        let mut sdl = FakeSdl::default();
        sdl.plug(7, xbox_series());
        let log = sdl.log.clone();
        call_with(&state, || sdl, op::INIT, &mut Init::new(&[]));
        call(&state, op::POLL, &mut Poll::new());
        let mut rumble = Output::new(7);
        (rumble.flags, rumble.low, rumble.right_trigger) = (OUT_RUMBLE | OUT_TRIGGERS, 500, 600);
        call(&state, op::OUTPUT, &mut rumble);
        if let State::Running(core) = &mut *state.lock() {
            core.sdl_mut().pump_gate = Some((entered_tx, release_rx));
        }
        log.clear();

        // Measured inside, asserted after the stuck call is released (a failed assertion
        // inside the scope would wait for it forever).
        let (quiet, quiet_took, shutdown, shutdown_took, busy_calls, stuck) =
            std::thread::scope(|scope| {
                // A poll that stops inside `SDL_PumpEvents` with the lock held.
                let stuck = scope.spawn(|| {
                    let mut poll = Poll::new();
                    call(&state, op::POLL, &mut poll);
                    poll.header.status
                });
                entered.recv().unwrap();
                let started = Instant::now();
                let mut quiet = Bare::new();
                let quiet_nt = call(&state, op::QUIET, &mut quiet);
                let quiet_took = started.elapsed();
                let started = Instant::now();
                let mut shutdown = Bare::new();
                let shutdown_nt = call(&state, op::SHUTDOWN, &mut shutdown);
                let shutdown_took = started.elapsed();
                let busy_calls = log.calls();
                // SDL comes back: the stuck call stops the motors before it unlocks.
                release.send(()).unwrap();
                (
                    (quiet_nt, quiet.header.status),
                    quiet_took,
                    (shutdown_nt, shutdown.header.status),
                    shutdown_took,
                    busy_calls,
                    stuck.join().unwrap(),
                )
            });
        assert_eq!(quiet, (STATUS_SUCCESS, ST_BUSY));
        assert!(
            quiet_took < SHUTDOWN_WAIT,
            "quiet never waits: {quiet_took:?}"
        );
        assert_eq!(shutdown, (STATUS_SUCCESS, ST_BUSY));
        assert!(
            shutdown_took >= SHUTDOWN_WAIT && shutdown_took < SHUTDOWN_WAIT * 20,
            "shutdown waits its bound, no more: {shutdown_took:?}"
        );
        assert!(busy_calls.is_empty(), "nothing reached SDL: {busy_calls:?}");
        assert_eq!(stuck, ST_OK);
        // The stuck poll renewed the rumble it was asked for; the stop request comes after it,
        // so the last word to the pad is zero.
        assert!(
            log.calls()
                .ends_with(&[Call::Rumble(7, 0, 0, 0), Call::Triggers(7, 0, 0, 0)]),
            "{:?}",
            log.calls()
        );
        // Carried out once: the next call does not repeat it.
        if let State::Running(core) = &mut *state.lock() {
            core.sdl_mut().pump_gate = None;
        }
        log.clear();
        call(&state, op::POLL, &mut Poll::new());
        assert!(log.calls().is_empty(), "{:?}", log.calls());
        // The library still shuts down when asked again.
        let mut shutdown = Bare::new();
        call(&state, op::SHUTDOWN, &mut shutdown);
        assert_eq!(shutdown.header.status, ST_OK);
        assert!(matches!(*state.lock(), State::Shut));
    }

    /// A stop request left while the library was busy is carried out by the next call that takes
    /// the lock, even when the holder unlocked between the request and the try-lock.
    #[test]
    fn a_stop_request_is_carried_out_by_the_next_call() {
        let state: Library<FakeSdl> = Library::new();
        let mut sdl = FakeSdl::default();
        sdl.plug(7, xbox_series());
        let log = sdl.log.clone();
        call_with(&state, || sdl, op::INIT, &mut Init::new(&[]));
        call(&state, op::POLL, &mut Poll::new());
        let mut rumble = Output::new(7);
        (rumble.flags, rumble.low) = (OUT_RUMBLE, 500);
        call(&state, op::OUTPUT, &mut rumble);
        {
            let _held = state.lock();
            let mut quiet = Bare::new();
            call(&state, op::QUIET, &mut quiet);
            assert_eq!(quiet.header.status, ST_BUSY);
        }
        log.clear();
        call(&state, op::POLL, &mut Poll::new());
        assert_eq!(
            log.calls(),
            vec![Call::Rumble(7, 0, 0, 0), Call::Triggers(7, 0, 0, 0)]
        );
    }

    #[test]
    fn a_missing_or_failing_sdl_reports_why_and_can_be_retried() {
        let state: Library<FakeSdl> = Library::new();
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
        assert!(matches!(*state.lock(), State::Idle));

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
            // Nothing is bundled next to the test binary: the system's, by its real file.
            Ok(sdl) if std::env::var_os(crate::dl::SDL3_VAR).is_none() => {
                let from = sdl.origin();
                assert!(from.starts_with("system: /"), "{from}");
                assert!(from.contains("libSDL3.so"), "{from}");
            }
            Ok(_) => {}
            Err(why) => assert!(
                why.starts_with("SDL3 not found") || why.contains("SDL 3.2"),
                "{why}"
            ),
        }
    }
}
