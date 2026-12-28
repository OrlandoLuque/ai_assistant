//! Names that are unique within this process (V558).
//!
//! A temporary file or directory named after the clock is not unique: the clock
//! does not advance on every call, so two threads that ask in the same tick get
//! the same name. V545 found that in the stream spill file, where two buffers
//! wrote to one file and each read back the other's chunks. The same shape was
//! in the code sandbox (two runs sharing one source file), in the temporary
//! shared folder (two folders being one directory, removed by whichever was
//! dropped first) and in the CRDT snapshot's temporary file.
//!
//! The rule lives here so that it is written once: the process id, the instant
//! and a counter that never repeats within the process. It does not make a name
//! unique across machines that share a directory, and it is not unpredictable:
//! it is not a substitute for a random name where an attacker can write.

use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);

/// `<pid>_<nanos>_<seq>` for a name made at `nanos` since the epoch.
///
/// Two calls never return the same tag in one process, whatever `nanos` is.
pub(crate) fn tag_at(nanos: u128) -> String {
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{}_{}_{}", std::process::id(), nanos, seq)
}

/// Nanoseconds since the epoch, or zero if the clock is before it.
pub(crate) fn now_nanos() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn two_tags_made_at_the_same_instant_are_different() {
        // The same instant, on purpose: this is what two threads see.
        let tags: HashSet<String> = (0..100).map(|_| tag_at(1_700_000_000)).collect();
        assert_eq!(tags.len(), 100);
    }

    #[test]
    fn tags_made_from_eight_threads_at_once_never_repeat() {
        let gate = std::sync::Arc::new(std::sync::Barrier::new(8));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let gate = gate.clone();
                std::thread::spawn(move || {
                    gate.wait();
                    (0..500)
                        .map(|_| tag_at(now_nanos()))
                        .collect::<Vec<String>>()
                })
            })
            .collect();
        let mut all = HashSet::new();
        let mut made = 0;
        for t in threads {
            for tag in t.join().expect("thread") {
                made += 1;
                all.insert(tag);
            }
        }
        assert_eq!(made, 4000);
        assert_eq!(all.len(), 4000);
    }

    #[test]
    fn a_tag_carries_the_process_and_the_instant_it_was_given() {
        let tag = tag_at(42);
        let parts: Vec<&str> = tag.split('_').collect();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0], std::process::id().to_string());
        assert_eq!(parts[1], "42");
    }
}
