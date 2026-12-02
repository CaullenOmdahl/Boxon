//! A collector of things that could not be resolved, by category.

use std::collections::BTreeMap;

#[derive(Default, Debug)]
pub struct Issues {
    pub by_cat: BTreeMap<String, (u64, Vec<String>)>,
}

impl Issues {
    /// Notes one instance; keeps the first few details.
    pub fn note(&mut self, cat: &str, detail: impl FnOnce() -> String) {
        let e = self.by_cat.entry(cat.to_owned()).or_default();
        e.0 += 1;
        if e.1.len() < 4 {
            e.1.push(detail());
        }
    }
    pub fn total(&self) -> u64 {
        self.by_cat.values().map(|v| v.0).sum()
    }
    pub fn merge(&mut self, other: Issues) {
        for (k, (n, d)) in other.by_cat {
            let e = self.by_cat.entry(k).or_default();
            e.0 += n;
            for x in d {
                if e.1.len() < 4 {
                    e.1.push(x);
                }
            }
        }
    }
}
