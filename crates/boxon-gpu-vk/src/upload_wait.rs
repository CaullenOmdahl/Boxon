//! Which upload blocks ([`crate::upload`]) of reset lists the card may still read (vkback).
//!
//! On the console a list's upload memory is the list's until its reset, and the card reads it
//! when the list runs. vkback runs a queue's lists behind the title's calls (and holds a queue
//! behind its waits), in the queue's own order, so a block is kept until the card has reached a
//! signal recorded on the queue that ran the list, after the list's reset.

/// Blocks (`T`) waiting for the card.
pub(crate) struct Waiting<T> {
    /// Of lists reset since their queue's last signal: (queue, block).
    fresh: Vec<(usize, T)>,
    /// Behind a signal: (queue, fence, value, blocks), in the order the signals were recorded.
    behind: Vec<(usize, usize, u64, Vec<T>)>,
}

impl<T> Waiting<T> {
    pub(crate) const fn new() -> Self {
        Self {
            fresh: Vec::new(),
            behind: Vec::new(),
        }
    }

    /// A list that `queue` ran was reset: its blocks.
    pub(crate) fn retire(&mut self, queue: usize, blocks: Vec<T>) {
        self.fresh.extend(blocks.into_iter().map(|b| (queue, b)));
    }

    /// A signal was recorded on `queue`: its blocks retired so far lie before it.
    pub(crate) fn signalled(&mut self, queue: usize, fence: usize, value: u64) {
        if !self.fresh.iter().any(|f| f.0 == queue) {
            return;
        }
        let (mine, others) = std::mem::take(&mut self.fresh)
            .into_iter()
            .partition(|f| f.0 == queue);
        self.fresh = others;
        let mine: Vec<(usize, T)> = mine;
        self.behind
            .push((queue, fence, value, mine.into_iter().map(|f| f.1).collect()));
    }

    /// The card has reached `value` of `fence`: the blocks behind that signal, and behind the
    /// signals recorded before it on the same queue (a queue's signals are reached in order).
    pub(crate) fn reached(&mut self, fence: usize, value: u64) -> Vec<T> {
        let Some(last) = self
            .behind
            .iter()
            .rposition(|&(_, f, v, _)| f == fence && v <= value)
        else {
            return Vec::new();
        };
        let queue = self.behind[last].0;
        let mut free = Vec::new();
        let mut i = 0;
        self.behind.retain_mut(|b| {
            let take = i <= last && b.0 == queue;
            i += 1;
            if take {
                free.append(&mut b.3);
            }
            !take
        });
        free
    }

    #[cfg(test)]
    fn held(&self) -> usize {
        self.fresh.len() + self.behind.iter().map(|b| b.3.len()).sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::Waiting;

    const Q: usize = 0x100;
    const OTHER: usize = 0x200;

    #[test]
    fn blocks_wait_for_a_signal_recorded_after_the_reset() {
        let mut w = Waiting::new();
        // A signal recorded before the reset says nothing about the list's submissions.
        w.signalled(Q, 0x10, 5);
        w.retire(Q, vec!['a', 'b']);
        assert!(w.reached(0x10, 5).is_empty());
        assert_eq!(w.held(), 2);
        // The next signal lies behind them; another list is reset after it.
        w.signalled(Q, 0x10, 6);
        w.retire(Q, vec!['c']);
        assert!(w.reached(0x10, 5).is_empty());
        assert_eq!(w.reached(0x10, 6), vec!['a', 'b']);
        assert_eq!(w.held(), 1);
        // Never signalled behind: kept.
        assert!(w.reached(0x10, 99).is_empty());
        assert_eq!(w.held(), 1);
    }

    #[test]
    fn another_queues_signal_frees_nothing_of_this_queue() {
        // vkback holds a queue behind a wait: what another queue signals meanwhile is reached
        // before the held queue's list has run.
        let mut w = Waiting::new();
        w.retire(Q, vec![1]);
        w.signalled(OTHER, 0x20, 7);
        assert!(w.reached(0x20, 7).is_empty());
        w.retire(OTHER, vec![2]);
        w.signalled(Q, 0x10, 1);
        w.retire(Q, vec![3]);
        w.signalled(OTHER, 0x20, 8);
        w.signalled(Q, 0x10, 2);
        assert_eq!(w.reached(0x20, 8), vec![2]);
        // A later signal of the queue reached: the earlier ones were too.
        assert_eq!(w.reached(0x10, 2), vec![1, 3]);
        assert!(w.reached(0x30, 1).is_empty());
        assert_eq!(w.held(), 0);
    }
}
