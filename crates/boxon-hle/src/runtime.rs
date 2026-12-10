//! Process-wide state the implementations need.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

static MAIN_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Records where the title's main image is mapped. The title expects
/// `GetModuleHandle(NULL)` and friends to return this, not our own exe.
pub fn set_main_image(base: usize) {
    MAIN_IMAGE_BASE.store(base, Ordering::Release);
}

pub fn main_image() -> Option<usize> {
    match MAIN_IMAGE_BASE.load(Ordering::Acquire) {
        0 => None,
        base => Some(base),
    }
}

/// Original file of each title image we mapped, by base address.
static IMAGE_PATHS: Mutex<Vec<(usize, PathBuf)>> = Mutex::new(Vec::new());

/// Records the file a title image was mapped from: the title asks for its
/// own path (`GetModuleFileName`) to find its data, and must not get our
/// cache copy.
pub fn set_image_path(base: usize, path: &Path) {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    let mut paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
    paths.push((base, path));
}

/// Forgets a title image that was unmapped again.
pub fn forget_image(base: usize) {
    let mut paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
}

pub fn image_path(base: usize) -> Option<PathBuf> {
    let paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(b, _)| *b == base)
        .map(|(_, p)| p.clone())
}

/// The title image whose original file is called `file` (any case).
pub fn image_named(file: &str) -> Option<usize> {
    let paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(_, p)| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(file)))
        .map(|(b, _)| *b)
}

/// Maps a title DLL the title loads itself (`LoadLibrary`) and returns its
/// base; `Ok(None)` if `file` is not one of the title's DLLs.
pub type TitleDllLoader = Box<dyn Fn(&str) -> Result<Option<usize>, String> + Send + Sync>;

static TITLE_DLL_LOADER: std::sync::OnceLock<TitleDllLoader> = std::sync::OnceLock::new();

/// Set once, by whoever mapped the title (it knows the folders and the
/// resolver); later calls are ignored.
pub fn set_title_dll_loader(loader: TitleDllLoader) {
    let _ = TITLE_DLL_LOADER.set(loader);
}

pub fn load_title_dll(file: &str) -> Result<Option<usize>, String> {
    TITLE_DLL_LOADER.get().map_or(Ok(None), |load| load(file))
}

static COMMAND_LINE: Mutex<Option<(&'static [u8], &'static [u16])>> = Mutex::new(None);

/// Quotes a single argument following standard Win32 `CommandLineToArgvW` rules.
pub fn quote_win32_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.contains([' ', '\t', '\n', '\x0b', '"']) {
        return arg.to_owned();
    }
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        if ch == '\\' {
            backslashes += 1;
        } else if ch == '"' {
            out.extend(std::iter::repeat_n('\\', backslashes * 2 + 1));
            out.push('"');
            backslashes = 0;
        } else {
            out.extend(std::iter::repeat_n('\\', backslashes));
            out.push(ch);
            backslashes = 0;
        }
    }
    out.extend(std::iter::repeat_n('\\', backslashes * 2));
    out.push('"');
    out
}

/// Formats a process-wide Win32 command line from `exe` and trailing title arguments.
pub fn format_command_line(exe: &str, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(1 + args.len());
    parts.push(quote_win32_arg(exe));
    for arg in args {
        parts.push(quote_win32_arg(arg));
    }
    parts.join(" ")
}

fn alloc_command_line_buffers(cmd: &str) -> (&'static [u8], &'static [u16]) {
    let sanitized: String = cmd.chars().map(|c| if c == '\0' { ' ' } else { c }).collect();
    let mut narrow = sanitized.as_bytes().to_vec();
    narrow.push(0);
    let mut wide: Vec<u16> = sanitized.encode_utf16().collect();
    wide.push(0);
    (Box::leak(narrow.into_boxed_slice()), Box::leak(wide.into_boxed_slice()))
}

/// Sets the NUL-terminated command line exposed via `GetCommandLineA` / `GetCommandLineW`.
pub fn set_command_line(exe: &str, args: &[String]) {
    let cmd = format_command_line(exe, args);
    let bufs = alloc_command_line_buffers(&cmd);
    let mut guard = COMMAND_LINE.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(bufs);
}

fn ensure_command_line() -> (&'static [u8], &'static [u16]) {
    let mut guard = COMMAND_LINE.lock().unwrap_or_else(|e| e.into_inner());
    *guard.get_or_insert_with(|| {
        let exe = main_image()
            .and_then(image_path)
            .map_or_else(|| "G:\\title.exe".to_owned(), |p| p.to_string_lossy().into_owned());
        alloc_command_line_buffers(&quote_win32_arg(&exe))
    })
}

/// Pointer returned by `GetCommandLineA` for the guest PE.
pub fn command_line_a() -> *const u8 {
    ensure_command_line().0.as_ptr()
}

/// Pointer returned by `GetCommandLineW` for the guest PE.
pub fn command_line_w() -> *const u16 {
    ensure_command_line().1.as_ptr()
}

/// What the title's manifest (`MicrosoftGame.config` beside its executable)
/// says about it, and where its persistent local storage lives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Title {
    pub id: u32,
    /// The store's product id (empty if the manifest has none).
    pub store_id: String,
    /// Persistent local storage: our folder for it and the title's quota.
    /// Game saves live beside it ([`Title::saves`]).
    pub storage: PathBuf,
    pub storage_bytes: u64,
    pub identity: boxon_formats::manifest::Identity,
    pub scid: String,
    pub msa_app_id: String,
    pub display_name: String,
    pub splash_image: String,
    pub logo_image: String,
    pub executables: Vec<boxon_formats::manifest::ExecutableEntry>,
    pub languages: Vec<String>,
    pub target_device_family: String,
    pub virtual_memory_mb: Option<u64>,
}

impl Title {
    /// Parses `MicrosoftGame.config` metadata (zero or empty where absent);
    /// the storage folder is left for the caller.
    pub fn from_manifest(text: &str) -> Title {
        let parsed = boxon_formats::manifest::GameManifest::parse(text);
        let display_name = parsed.display_name().to_owned();
        Title {
            id: parsed.title_id,
            store_id: parsed.store_id,
            storage: PathBuf::new(),
            storage_bytes: parsed.storage_mb.saturating_mul(1 << 20),
            identity: parsed.identity,
            scid: parsed.scid,
            msa_app_id: parsed.msa_app_id,
            display_name,
            splash_image: parsed.visuals.splash_screen_image,
            logo_image: parsed.visuals.square_150x150_logo,
            executables: parsed.executables,
            languages: parsed.languages,
            target_device_family: parsed.target_device_family,
            virtual_memory_mb: parsed.virtual_memory_mb,
        }
    }

    /// Where game saves live: next to persistent local storage, under the
    /// data directory, never the cache.
    pub fn saves(&self) -> PathBuf {
        self.storage.with_file_name("saves")
    }
}

static TITLE: Mutex<Option<Title>> = Mutex::new(None);

/// Held by every test that sets or reads the process-wide title, so parallel tests do not see
/// each other's title between their calls.
#[cfg(test)]
pub static TITLE_TESTS: Mutex<()> = Mutex::new(());

pub fn set_title(title: Title) {
    *TITLE.lock().unwrap_or_else(|e| e.into_inner()) = Some(title);
}

/// The running title; the default (id 0, no storage) until set.
pub fn title() -> Title {
    TITLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default()
}

static TITLE_EXIT_HOOK: std::sync::OnceLock<fn(i32)> = std::sync::OnceLock::new();

/// Registers a host callback invoked when the target binary exits via CRT `exit(code)`.
pub fn set_on_title_exit(hook: fn(i32)) {
    let _ = TITLE_EXIT_HOOK.set(hook);
}

/// Invokes the registered title exit callback, if any.
pub fn notify_title_exit(code: i32) {
    if let Some(hook) = TITLE_EXIT_HOOK.get() {
        hook(code);
    }
}

/// Gives the process the console's millisecond timers. Titles pace
/// themselves with short waits (e.g. a target's audio mixer sleeps
/// about 4 ms per 5.3 ms block) and cannot tune the timer on the console;
/// a desktop process waits in 15.6 ms ticks unless it asks for finer ones,
/// and Windows 11 drops that request while the window is hidden unless the
/// process opts out. Process-wide, for the whole run.
#[cfg(windows)]
pub fn use_console_timers() {
    use windows_sys::Win32::Media::timeBeginPeriod;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
        ProcessPowerThrottling, SetProcessInformation,
    };
    let keep = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        StateMask: 0,
    };
    // SAFETY: plain process settings; `keep` outlives the call.
    unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (&raw const keep).cast(),
            size_of_val(&keep) as u32,
        );
        timeBeginPeriod(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_title_id_store_id_and_storage_quota() {
        let text = "\u{feff}<?xml version=\"1.0\"?>\n<Game configVersion=\"1\">\
                    <!-- <TitleId>00000000</TitleId> -->\
                    <Identity Name=\"x\"/>\n  <TitleId>639AA8DD</TitleId>\n\
                    <![CDATA[ <TitleId>1</TitleId> ]]>                    <StoreId>9&amp;C</StoreId><Other><SizeMB>7</SizeMB></Other>\
                    <PersistentLocalStorage>\n  <SizeMB>1024</SizeMB> <!-- c -->\n\
                    </PersistentLocalStorage></Game>";
        let t = Title::from_manifest(text);
        assert_eq!((t.id, t.storage_bytes), (0x639A_A8DD, 1024 << 20));
        assert_eq!(t.store_id, "9&C");
        assert_eq!(Title::from_manifest("").storage_bytes, 0);
    }

    #[test]
    fn manifest_extracts_scid_msa_visuals_executables_and_handles_malformed() {
        let text = "\u{feff}<?xml version=\"1.0\" encoding=\"utf-8\"?>\n\
            <Game configVersion=\"1\">\n\
              <!-- <TitleId>00000000</TitleId> -->\n\
              <![CDATA[ <TitleId>BAD00000</TitleId> ]]>\n\
              <Identity Name=\"Boxon.Sample\" Publisher=\"CN=Boxon\" Version=\"2.0.0.0\"/>\n\
              <TitleId>BEEF4444</TitleId>\n\
              <StoreId>9NBLGGH4NNS1</StoreId>\n\
              <MSAAppId>0000000040123456</MSAAppId>\n\
              <ExtendedProperties>\n\
                <ExtendedProperty Name=\"Scid\" Value=\"00000000-0000-0000-0000-0000BEEF4444\"/>\n\
              </ExtendedProperties>\n\
              <ShellVisuals DefaultDisplayName=\"Homebrew GDK Probe\" SplashScreenImage=\"Assets\\Splash.png\" Square150x150Logo=\"Assets\\Logo.png\"/>\n\
              <ExecutableList>\n\
                <Executable Name=\"stub_gdk_matrix.exe\" Id=\"Game\" TargetDeviceFamily=\"Scarlett\"/>\n\
              </ExecutableList>\n\
              <PersistentLocalStorage><SizeMB>512</SizeMB></PersistentLocalStorage>\n\
              <Resources><Resource Language=\"en-us\"/></Resources>\n\
            </Game>";
        let t = Title::from_manifest(text);
        assert_eq!(t.id, 0xBEEF_4444);
        assert_eq!(t.store_id, "9NBLGGH4NNS1");
        assert_eq!(t.msa_app_id, "0000000040123456");
        assert_eq!(t.scid, "00000000-0000-0000-0000-0000BEEF4444");
        assert_eq!(t.display_name, "Homebrew GDK Probe");
        assert_eq!(t.splash_image, "Assets\\Splash.png");
        assert_eq!(t.logo_image, "Assets\\Logo.png");
        assert_eq!(t.executables.len(), 1);
        assert_eq!(t.executables[0].name, "stub_gdk_matrix.exe");
        assert_eq!(t.target_device_family, "Scarlett");
        assert_eq!(t.storage_bytes, 512 << 20);
        assert_eq!(t.languages, vec!["en-us"]);

        let truncated = Title::from_manifest("<Game><TitleId>1234");
        assert_eq!(truncated.storage_bytes, 0);
    }

    #[test]
    fn command_line_formats_quotes_and_round_trips() {
        assert_eq!(quote_win32_arg("-skipToIIS"), "-skipToIIS");
        assert_eq!(
            quote_win32_arg(r#"two "words" \tail\"#),
            r#""two \"words\" \tail\\""#
        );
        let formatted = format_command_line(
            r"G:\game.exe",
            &[
                "-skipToIIS".to_owned(),
                "with spaces".to_owned(),
                r#"quote\"arg"#.to_owned(),
            ],
        );
        assert_eq!(
            formatted,
            r#"G:\game.exe -skipToIIS "with spaces" "quote\\\"arg""#
        );

        set_command_line(r"G:\title.exe", &["-skipToIIS".to_owned(), "foo bar".to_owned()]);
        // SAFETY: `command_line_a` and `command_line_w` return static NUL-terminated buffers.
        unsafe {
            let a = std::ffi::CStr::from_ptr(command_line_a().cast()).to_string_lossy();
            assert_eq!(a, r#"G:\title.exe -skipToIIS "foo bar""#);
            let w_ptr = command_line_w();
            let w_len = (0..).take_while(|&i| *w_ptr.add(i) != 0).count();
            let w = String::from_utf16_lossy(std::slice::from_raw_parts(w_ptr, w_len));
            assert_eq!(w, r#"G:\title.exe -skipToIIS "foo bar""#);
        }
    }
}
