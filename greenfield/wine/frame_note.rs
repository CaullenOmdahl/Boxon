// The words of a title frame note (`OP_LIVE_FRAME`, vkback frec.rs `pe_frame`): one definition for both
// sides (included by crates/boxon-gpu-vk vklive.rs and greenfield/vkback frec.rs, as codes.rs is).
//
// Each of the five words a1..a5 carries the frame's old counter in its low 32 bits (saturated) and a new
// one in its high 32 bits (saturated): the call has no room for more words, and the old counters
// (microseconds, KiB, requests) fit 32 bits for any frame shorter than 71 minutes.

/// Packs `lo` and `hi` into one word, each saturated to 32 bits.
#[allow(dead_code)]
pub const fn note_pack(lo: u64, hi: u64) -> u64 {
    let (lo, hi) = (if lo > u32::MAX as u64 { u32::MAX as u64 } else { lo }, if hi > u32::MAX as u64 { u32::MAX as u64 } else { hi });
    lo | (hi << 32)
}

/// Splits a word of [`note_pack`] into `(lo, hi)`.
#[allow(dead_code)]
pub const fn note_unpack(word: u64) -> (u64, u64) {
    (word & 0xffff_ffff, word >> 32)
}
