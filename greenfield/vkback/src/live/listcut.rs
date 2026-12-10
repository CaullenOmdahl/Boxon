//! Cutting a list at its value waits into parts (boxon-gpu-vk `list::cut`), as indices into the
//! list's recording (`Cut`); moved out of live.rs (rule 4) when the parts stopped copying Recs.

use super::{Rec, ValueWait};
use frame::decode::{self, Call};

/// Whether a call only sets state (replayed ahead of a later part of a cut list, so the part
/// starts with the state the list had there).
fn state_call(c: &Call) -> bool {
    matches!(
        c,
        Call::SetPipeline(_)
            | Call::Heaps { .. }
            | Call::Topology { .. }
            | Call::Viewports { .. }
            | Call::Scissors { .. }
            | Call::BlendFactor { .. }
            | Call::StencilRef { .. }
            | Call::SetQuadSampleMask { .. }
            | Call::DepthBounds { .. }
            | Call::Targets { .. }
            | Call::IndexBuffer { .. }
            | Call::VertexBuffers { .. }
            | Call::GraphicsConstant { .. }
            | Call::GraphicsConstants { .. }
            | Call::GraphicsTable { .. }
            | Call::GraphicsView { .. }
            | Call::ComputeConstant { .. }
            | Call::ComputeConstants { .. }
            | Call::ComputeTable { .. }
            | Call::ComputeView { .. }
    )
}

/// A part of a cut list (`cut_parts`), as indices into the list's recording: the list's reset,
/// the state calls before the part (replayed without their slot reads, done already), the part's
/// calls, the list's close. Indices instead of copies: the copied Recs (args, slots, targets) were
/// a fresh allocation per held part, and their first touches a quarter of the renderer's minor
/// faults in the dip (streaming.md, hand-off 3).
#[derive(Debug, PartialEq)]
pub(super) enum Cut {
    Whole(u32),
    Sliced {
        reset: Option<u32>,
        state: Vec<u32>,
        body: Vec<u32>,
        close: Option<u32>,
    },
}

impl Cut {
    #[inline]
    pub(super) fn is_whole(&self) -> bool {
        matches!(self, Cut::Whole(_))
    }

    /// (index, with its slot reads), in the order the part runs.
    pub(super) fn picks(&self) -> Box<dyn Iterator<Item = (usize, bool)> + '_> {
        match self {
            &Cut::Whole(n) => Box::new((0..n as usize).map(|i| (i, true))),
            Cut::Sliced { reset, state, body, close } => Box::new(
                reset
                    .map(|i| (i as usize, true))
                    .into_iter()
                    .chain(state.iter().map(|&i| (i as usize, false)))
                    .chain(body.iter().map(|&i| (i as usize, true)))
                    .chain(close.map(|i| (i as usize, true))),
            ),
        }
    }
}

/// boxon-gpu-vk `list::cut`: a list cut at its value waits into parts, each with the waits it
/// starts behind. Each part is a list of its own: the list's reset, the state calls before the
/// part (without their slot reads, done already), the part's calls, the list's close. A wait
/// before any work joins the waits of the part it starts. A list without a reset and a close is
/// one part of all its calls.
pub(super) fn cut_parts(calls: &[Rec], args_buf: &[u8], list_id: u64) -> Vec<(Vec<ValueWait>, Cut)> {
    use vicrec::event::Entry;
    let has_wait = calls.iter().any(|c| matches!(Entry::from_u16(c.entry), Some(Entry::WaitValue | Entry::WaitValue64)));
    if !has_wait {
        let reset = calls.iter().position(|c| c.entry == Entry::ListReset as u16);
        let close = calls.iter().rposition(|c| c.entry == Entry::ListClose as u16);
        match (reset, close) {
            (Some(0), Some(last)) if last + 1 == calls.len() => return whole(calls.len()),
            (None, _) | (_, None) => return whole(calls.len()),
            _ => {}
        }
    }
    let decoded: Vec<Option<Call>> = calls.iter().map(|c| decode::decode_call(c.entry, list_id, super::liststage::args_of(args_buf, c)).ok().map(|r| r.call)).collect();
    let reset = calls.iter().zip(&decoded).position(|(_, d)| matches!(d, Some(Call::ListReset { .. })));
    let close = calls.iter().zip(&decoded).rposition(|(_, d)| matches!(d, Some(Call::ListClose)));
    let (Some(reset), Some(close)) = (reset, close) else {
        return whole(calls.len());
    };
    let mut parts = vec![];
    let mut gate: Vec<ValueWait> = vec![];
    let mut state: Vec<u32> = vec![];
    let mut body: Vec<u32> = vec![];
    let mut body_works = false;
    let mut part_state = 0usize;
    let (reset_at, close_at) = (Some(reset as u32), Some(close as u32));
    let mut waits_slotless = true;
    for i in reset as u32 + 1..close as u32 {
        match &decoded[i as usize] {
            Some(Call::WaitValue { address, op, value }) | Some(Call::WaitValue64 { address, op, value }) => {
                let w = ValueWait { address: *address, op: *op, value: *value, wide: matches!(decoded[i as usize], Some(Call::WaitValue64 { .. })) };
                if calls[i as usize].slots_len > 0 {
                    waits_slotless = false;
                }
                if body_works {
                    parts.push((std::mem::take(&mut gate), Cut::Sliced { reset: reset_at, state: state[..part_state].to_vec(), body: std::mem::take(&mut body), close: close_at }));
                    body_works = false;
                    part_state = state.len();
                }
                gate.push(w);
            }
            Some(d) => {
                if state_call(d) {
                    state.push(i);
                } else {
                    body_works = true;
                }
                body.push(i);
            }
            // Not decodable by boxon-gpu-vk's `Call`: the VRS state entries still carry list state for
            // every later part (INVARIANT (#214): a cut list keeps its shading rate and image).
            None => {
                if matches!(Entry::from_u16(calls[i as usize].entry), Some(Entry::SetShadingRate | Entry::SetShadingRateImage)) {
                    state.push(i);
                }
                body.push(i);
            }
        }
    }
    state.truncate(part_state);
    if parts.is_empty() && reset == 0 && close + 1 == calls.len() && waits_slotless {
        return vec![(gate, Cut::Whole(calls.len() as u32))];
    }
    parts.push((gate, Cut::Sliced { reset: reset_at, state, body, close: close_at }));
    parts
}

/// A list without a reset or a close: one part of all its calls, in order, with their slot reads
/// (an empty list: one empty part, as before).
fn whole(n: usize) -> Vec<(Vec<ValueWait>, Cut)> {
    vec![(vec![], Cut::Whole(n as u32))]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::Rec;
    use vicrec::event::Entry;

    fn rec(buf: &mut Vec<u8>, e: Entry, args: &[u8]) -> Rec {
        let off = buf.len() as u32;
        buf.extend_from_slice(args);
        Rec { seq: 0, args_off: off, args_len: args.len() as u32, slots_off: 0, slots_len: 0, targets_off: 0, entry: e as u16, targets_len: 0 }
    }

    /// A list cut at a value wait: each part runs the reset, the state before it (without its slot
    /// reads), its own calls and the close; the wait itself runs in no part (boxon-gpu-vk `list::cut`).
    #[test]
    fn a_wait_cuts_a_list_into_parts_by_index() {
        let draw = [0u8; 16];
        let mut wait = vec![];
        wait.extend_from_slice(&0x1000u64.to_le_bytes());
        wait.extend_from_slice(&1u32.to_le_bytes());
        wait.extend_from_slice(&7u64.to_le_bytes());
        let mut buf = vec![];
        let calls = vec![
            rec(&mut buf, Entry::ListReset, &[0; 16]),
            rec(&mut buf, Entry::SetPipeline, &5u64.to_le_bytes()),
            rec(&mut buf, Entry::Draw, &draw),
            rec(&mut buf, Entry::WaitValue, &wait),
            rec(&mut buf, Entry::SetPipeline, &6u64.to_le_bytes()),
            rec(&mut buf, Entry::Draw, &draw),
            rec(&mut buf, Entry::ListClose, &[]),
        ];
        let parts = cut_parts(&calls, &buf, 0);
        assert_eq!(parts.len(), 2);
        assert!(parts[0].0.is_empty());
        assert_eq!(parts[0].1.picks().collect::<Vec<_>>(), vec![(0, true), (1, true), (2, true), (6, true)]);
        assert_eq!(parts[1].0.len(), 1);
        assert_eq!((parts[1].0[0].address, parts[1].0[0].value), (0x1000, 7));
        assert_eq!(parts[1].1.picks().collect::<Vec<_>>(), vec![(0, true), (1, false), (4, true), (5, true), (6, true)]);
        // No reset and close: one part of every call.
        assert_eq!(cut_parts(&calls[1..3], &buf, 0)[0].1.picks().collect::<Vec<_>>(), vec![(0, true), (1, true)]);
    }

    /// The VRS entries are state: a later part of a cut list replays the rate and image set before the wait.
    #[test]
    fn shading_rate_entries_carry_over_into_later_parts() {
        let draw = [0u8; 16];
        let mut wait = vec![];
        wait.extend_from_slice(&0x1000u64.to_le_bytes());
        wait.extend_from_slice(&1u32.to_le_bytes());
        wait.extend_from_slice(&7u64.to_le_bytes());
        let mut buf = vec![];
        let calls = vec![
            rec(&mut buf, Entry::ListReset, &[0; 16]),
            rec(&mut buf, Entry::SetShadingRate, &[0; 12]),
            rec(&mut buf, Entry::Draw, &draw),
            rec(&mut buf, Entry::WaitValue, &wait),
            rec(&mut buf, Entry::Draw, &draw),
            rec(&mut buf, Entry::ListClose, &[]),
        ];
        let parts = cut_parts(&calls, &buf, 0);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[1].1.picks().collect::<Vec<_>>(), vec![(0, true), (1, false), (4, true), (5, true)]);
    }
}
