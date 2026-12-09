//! Title profile adapters and re-entrant late-loaded target DLL binding support for `run`.
//!
//! ## Ownership, Threading, and Dataflow
//! - Profile conversion helpers (`descriptor_sites_for`, `frame_rate_for`, `resolution_for`,
//!   `check_startup_archive`, `prepared_image_name`) run single-threaded on the launch thread,
//!   translating external `boxon_game` specifications into `boxon_loader` hook descriptors.
//! - `LateDlls` owns the dynamic `LoadLibrary` table (`mapped`) behind a poison-safe `Mutex` and
//!   serializes recursive `DllMain` loads on target threads through the re-entrant `LoaderLock`.

#[cfg(windows)]
use std::path::Path;

#[cfg(windows)]
use anyhow::Result;

#[cfg(windows)]
pub(crate) fn descriptor_sites_for(
    specs: &[boxon_game::DescriptorSiteSpec],
) -> Vec<boxon_loader::descriptor_sites::Site> {
    specs
        .iter()
        .map(|s| boxon_loader::descriptor_sites::Site {
            window: s.window_rva,
            store: s.store_offset,
            len: s.store_len,
            kind: match s.kind {
                boxon_game::DescriptorStoreKind::SingleSib => {
                    boxon_loader::descriptor_sites::StoreKind::SingleSib
                }
                boxon_game::DescriptorStoreKind::FourUnrolled => {
                    boxon_loader::descriptor_sites::StoreKind::FourUnrolled {
                        base_reg: s.base_reg,
                    }
                }
            },
            bytes: s.expect.clone(),
        })
        .collect()
}

#[cfg(windows)]
pub(crate) fn frame_rate_for(
    spec: &boxon_game::FrameRateSpec,
) -> (Vec<boxon_loader::frame_rate::Site>, Option<usize>, u32) {
    let sites = spec
        .sites
        .iter()
        .map(|s| boxon_loader::frame_rate::Site {
            at: s.rva,
            kind: match s.kind {
                boxon_game::FrameRateSiteKind::Load => boxon_loader::frame_rate::Kind::Load,
                boxon_game::FrameRateSiteKind::SimRate => boxon_loader::frame_rate::Kind::SimRate,
            },
            bytes: s.expect.clone(),
            sim_resume_offset: s.sim_resume_offset,
        })
        .collect();
    (sites, spec.frame_us_rva, spec.default_fps)
}

#[cfg(windows)]
pub(crate) fn resolution_for(
    spec: &boxon_game::ResolutionSpec,
) -> boxon_loader::resolution::ResolutionSpec {
    use boxon_loader::resolution::{
        FfxScaleSpec, OutputSpec, OwnScaleSpec, PoolCheckSpec, ResolutionSpec, Site,
    };
    ResolutionSpec {
        modes: spec.modes.clone(),
        valid_upscaler_kinds: spec.valid_upscaler_kinds.clone(),
        output: spec.output_site.as_ref().and_then(|o| {
            Some(OutputSpec {
                site: Site {
                    at: o.rva,
                    what: o.what.clone(),
                    bytes: o.expect.clone(),
                },
                set_screen_size_rva: spec.set_screen_size_rva?,
                screen_height_rva: spec.screen_height_rva?,
                height_changed_rva: spec.height_changed_rva?,
                settings_width_offset: o.settings_width_offset,
                settings_height_offset: o.settings_height_offset,
            })
        }),
        pool_check: spec.pool_check_site.as_ref().map(|p| PoolCheckSpec {
            site: Site {
                at: p.rva,
                what: p.what.clone(),
                bytes: p.expect.clone(),
            },
            jump_byte_offset: p.jump_byte_offset,
            jump_opcode: p.jump_opcode,
            patch_len: p.patch_len,
        }),
        own_scale: spec.own_scale_site.as_ref().map(|s| OwnScaleSpec {
            site: Site {
                at: s.rva,
                what: s.what.clone(),
                bytes: s.expect.clone(),
            },
            prefix_len: s.prefix_len,
            scale_field_offset: spec.upscaler_scale_field_offset,
            max_field_offset: spec.upscaler_max_field_offset,
        }),
        ffx_scale: spec.ffx_scale_site.as_ref().map(|f| FfxScaleSpec {
            site: Site {
                at: f.rva,
                what: f.what.clone(),
                bytes: f.expect.clone(),
            },
            load_offsets: f.load_offsets,
            slot_offset: f.slot_offset,
            live_window: f.live_window,
            min_scale: spec.ffx_min_scale,
        }),
        picker: spec.picker_site.as_ref().map(|p| Site {
            at: p.rva,
            what: p.what.clone(),
            bytes: p.expect.clone(),
        }),
        ffx_min_scale: spec.ffx_min_scale,
        upscaler_scale_field_offset: spec.upscaler_scale_field_offset,
    }
}

#[cfg(windows)]
pub(crate) fn prepared_image_name(exe: &Path) -> String {
    exe.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

#[cfg(windows)]
pub(crate) fn check_startup_archive(path: &Path, expected_magic: Option<[u8; 4]>) -> Result<()> {
    use std::io::Read;
    use anyhow::Context;

    let mut magic = [0; 4];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .with_context(|| {
            format!(
                "Cannot read startup archive {}. Check that the file from your package is present and readable.",
                path.display()
            )
        })?;
    if let Some(expected) = expected_magic {
        anyhow::ensure!(
            magic == expected,
            "Invalid archive header in {}. Restore the startup archive from your package.",
            path.display()
        );
    }
    Ok(())
}

/// DLLs the host or our runtime provide are never taken from the title.
#[cfg(windows)]
pub(crate) fn title_dll(host: &boxon_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !boxon_hle::registry().iter().any(|m| m.serves(dll))
}

/// Target DLLs loaded dynamically (`LoadLibrary`) that nothing imports directly,
/// e.g. a target's upscaler plugin behind its FidelityFX loader.
#[cfg(windows)]
pub(crate) struct LateDlls {
    pub(crate) host: boxon_hle::HostPolicy,
    pub(crate) title_dir: std::path::PathBuf,
    pub(crate) cache_dir: std::path::PathBuf,
    pub(crate) policy: boxon_loader::UnimplementedPolicy,
    /// Every target DLL mapped so far, to bind new ones against.
    pub(crate) mapped: std::sync::Mutex<Vec<(String, boxon_loader::LoadedImage)>>,
    pub(crate) lock: LoaderLock,
}

#[cfg(windows)]
impl LateDlls {
    /// Every `LoadLibrary` of the target comes here first. Returns a target
    /// image called `file`, mapping it and the target DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no target image.
    pub(crate) fn load(
        &self,
        file: &str,
        show: impl Fn(&str, boxon_loader::BindReport),
    ) -> Result<Option<usize>> {
        use boxon_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = boxon_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = boxon_hle::HleResolver::new(self.host.clone());
                let old = boxon_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = boxon_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the target)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no target code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(windows)]
#[derive(Default)]
pub(crate) struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(windows)]
impl LoaderLock {
    pub(crate) fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        struct Guard<'a>(&'a LoaderLock);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let mut owner = self.0.owner.lock().unwrap_or_else(|e| e.into_inner());
                owner.1 -= 1;
                if owner.1 == 0 {
                    owner.0 = None;
                    self.0.free.notify_one();
                }
            }
        }
        let me = std::thread::current().id();
        {
            let mut owner = self.owner.lock().unwrap_or_else(|e| e.into_inner());
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let _guard = Guard(self);
        f()
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::sync::{Arc, Mutex};

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }

    #[test]
    fn loader_lock_releases_on_panic_and_reentrant_unwind() {
        let lock = Arc::new(super::LoaderLock::default());
        let first = lock.clone();
        assert!(
            std::thread::spawn(move || {
                first.hold(|| first.hold(|| panic!("unwind under loader lock")));
            })
            .join()
            .is_err()
        );
        let (tx, rx) = std::sync::mpsc::channel();
        let second = lock.clone();
        std::thread::spawn(move || {
            let value = second.hold(|| 42);
            let _ = tx.send(value);
        });
        assert_eq!(
            rx.recv_timeout(std::time::Duration::from_secs(2)),
            Ok(42),
            "loader lock stayed held after a panicking closure unwound"
        );
    }
}
