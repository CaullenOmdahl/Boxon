//! Slot rewrites vkback starts itself (not a title write), counted with those made while a
//! submission was in flight. Port of the measurement in boxon-gpu-vk 4679615a (upstream,
//! descriptor/host.rs `VIEWS_REMADE`, `texture_views_remade`): there the layer's own pass that
//! makes view slots again writes live slots of the heap the card reads, at a moment the title
//! knows nothing of, so a list already sent may read a slot while it is written (D3D12 asks that a
//! descriptor a submitted list reads is left alone until the list has run). vkback writes its
//! descriptor buffer in place too (arena.rs `hold_new`), and starts three kinds of such rewrites:
//! - supersede: slots of placed textures made stale by a new one nulled (placed.rs `supersede_placed`);
//! - level: slots of an image replaced by one with more levels nulled (placed.rs `hold_lower`);
//! - retry: slots written again at an Execute (`take_retry_slots`: texture-room refusals, level
//!   growth, `hold_new` holds).
//!
//! Measurement only, as 4679615a's default (its BOXON_VIEWS_REMADE_QUIET switch, which defers the
//! pass, is not ported): whether these rewrites are behind a device loss is not known. In flight:
//! a batch handed to submission (`serial`) the timeline has not reached yet.

#[derive(Clone, Copy)]
pub(crate) enum Why {
    Supersede = 0,
    Level = 1,
    Retry = 2,
}

/// Per `Why`: (slots rewritten, of them while a submission was in flight), since the start.
#[derive(Default)]
pub struct Remade([(u64, u64); 3]);

impl Remade {
    pub(crate) fn add(&mut self, why: Why, slots: u64, flying: bool) {
        let c = &mut self.0[why as usize];
        c.0 += slots;
        if flying {
            c.1 += slots;
        }
    }

    /// For the 5-s summary line.
    pub fn report(&self) -> String {
        let [s, l, r] = self.0;
        format!("slots rewritten by vkback {} ({} with a submission in flight: supersede {}/{} level {}/{} retry {}/{})", s.0 + l.0 + r.0, s.1 + l.1 + r.1, s.1, s.0, l.1, l.0, r.1, r.0)
    }
}

impl crate::VulkanBackend {
    /// Counts `slots` rewrites of kind `why` (one timeline read per call, not per slot).
    pub(crate) fn count_remade(&mut self, why: Why, slots: usize) {
        if slots == 0 {
            return;
        }
        let flying = self.completed_serial() < self.sync.serial;
        self.desc.remade.add(why, slots as u64, flying);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn report() {
        let mut r = super::Remade::default();
        r.add(super::Why::Supersede, 3, true);
        r.add(super::Why::Retry, 2, false);
        r.add(super::Why::Level, 1, true);
        assert_eq!(r.report(), "slots rewritten by vkback 6 (4 with a submission in flight: supersede 3/3 level 1/1 retry 0/2)");
    }
}
