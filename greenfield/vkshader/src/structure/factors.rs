//! A lane condition as the AND or OR of simpler ones (`#259`).
//!
//! The lowering builds each [`Bool`] it needs from its decision diagram, whose
//! top variable is the oldest test. Built node by node that puts the oldest test
//! outermost, `a & (b & (c & x))`: two guards that differ only in `x` share
//! nothing, every test stays live in a register of its own, and each guard is
//! computed from all of them again. The console instead keeps the parent mask
//! (`a & b & c`) and narrows it once per nesting level. [`Bools::factors`]
//! gives the parts to join oldest first, `((a & b) & c) & x`, so a guard starts
//! from its parent's value.
//!
//! Exact boolean algebra on this module's tables, run on a copy by
//! `emit::lower` (new nodes may be made), single threaded per translation.

use super::{Bool, Bools, Map};

/// How the parts of [`Bools::factors`] join to the whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Join {
    And,
    Or,
}

impl Bools {
    /// `b` as at least two simpler conditions joined by one operator, oldest
    /// first (by the youngest variable each tests); `None` where it does not
    /// split so, or the tables are full (the caller then builds it node by
    /// node). Each part tests fewer variables than `b`.
    pub(crate) fn factors(&mut self, b: Bool) -> Option<(Join, Vec<Bool>)> {
        let all = self.conjuncts(b);
        if all.len() > 1 {
            return (!self.overflow).then_some((Join::And, all));
        }
        // De Morgan: the conjuncts of the negation are the negated terms.
        let not = self.not(b);
        let any: Vec<Bool> = self.conjuncts(not).into_iter().map(|c| self.not(c)).collect();
        (any.len() > 1 && !self.overflow).then_some((Join::Or, any))
    }

    /// The literals every lane of `b` satisfies, and what is left of `b` given
    /// them, by youngest variable.
    fn conjuncts(&mut self, b: Bool) -> Vec<Bool> {
        let mut vars = self.vars(b);
        vars.sort_unstable();
        let mut rest = b;
        let mut parts = Vec::new();
        for v in vars {
            for value in [false, true] {
                // No lane of `b` has `v != value`.
                if self.restrict(b, v, !value, &mut Map::default()) == Bool::FALSE {
                    let (lo, hi) = if value { (Bool::FALSE, Bool::TRUE) } else { (Bool::TRUE, Bool::FALSE) };
                    parts.push((v, self.mk(v, lo, hi)));
                    rest = self.restrict(rest, v, value, &mut Map::default());
                }
            }
        }
        if rest != Bool::TRUE {
            let youngest = self.vars(rest).into_iter().max().unwrap_or(0);
            parts.push((youngest, rest));
        }
        parts.sort_unstable_by_key(|p| p.0);
        parts.into_iter().map(|p| p.1).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::Atom;
    use super::*;

    fn joined(b: &mut Bools, join: Join, parts: &[Bool]) -> Bool {
        let mut all = parts[0];
        for &p in &parts[1..] {
            all = match join {
                Join::And => b.and(all, p),
                Join::Or => b.or(all, p),
            };
        }
        all
    }

    #[test]
    fn the_parts_join_to_the_condition_and_each_is_smaller() {
        let mut b = Bools::new();
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut random = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        let mut f: Vec<Bool> = (0..8).map(|i| b.atom(Atom::Constant(i + 2), 0)).collect();
        for _ in 0..600 {
            let (x, y) = (f[random(f.len())], f[random(f.len())]);
            let made = match random(4) {
                0 => b.and(x, y),
                1 => b.or(x, y),
                2 => b.xor(x, y),
                _ => b.not(x),
            };
            f.push(made);
        }
        let (mut ands, mut ors) = (0, 0);
        for x in f {
            let Some((join, parts)) = b.factors(x) else {
                continue;
            };
            assert!(parts.len() > 1);
            // Reduced and ordered: equal functions are equal nodes.
            assert_eq!(joined(&mut b, join, &parts), x);
            let size = b.vars(x).len();
            assert!(parts.iter().all(|&p| b.vars(p).len() < size));
            match join {
                Join::And => ands += 1,
                Join::Or => ors += 1,
            }
        }
        assert!(ands > 20 && ors > 20, "{ands} {ors}");
    }

    #[test]
    fn sibling_guards_start_from_their_parents_parts() {
        // INVARIANT (#259): `p & x` and `p & y` begin with `p`'s own parts in
        // `p`'s order, so one value of `p` serves all three.
        let mut b = Bools::new();
        let t: Vec<Bool> = (0..5).map(|i| b.atom(Atom::Constant(i + 2), 0)).collect();
        let ab = b.and(t[0], t[1]);
        let p = b.and(ab, t[2]);
        let (px, py) = (b.and(p, t[3]), b.and(p, t[4]));
        assert_eq!(b.factors(p), Some((Join::And, vec![t[0], t[1], t[2]])));
        assert_eq!(b.factors(px), Some((Join::And, vec![t[0], t[1], t[2], t[3]])));
        assert_eq!(b.factors(py), Some((Join::And, vec![t[0], t[1], t[2], t[4]])));
        // The same for lanes that came by any of several ways.
        let any = b.or(t[0], t[1]);
        let more = b.or(any, t[3]);
        assert_eq!(b.factors(more), Some((Join::Or, vec![t[0], t[1], t[3]])));
        assert_eq!(b.factors(t[0]), None);
    }
}
