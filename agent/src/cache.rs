//! Bounded snapshot cache shared by `exprim serve` and `exprim mcp`.
//!
//! Opening a damaged file is the expensive step: a broken cross-reference
//! table is rebuilt by scanning every byte of the file, and a truncated one
//! also gathers its pages without a catalog. On a 200 MB scan that is a full
//! read, so the opened snapshot (with the structure it rebuilt) is kept and
//! every later tool call on the same file reuses it.
//!
//! * **Key.** The canonical path, plus a freshness stamp (length and
//!   modification time) and the password the document was opened with. A
//!   request whose stamp differs, or whose password is not the one the entry
//!   was opened with, drops the entry and opens again; a file edited on disk
//!   is never served stale. A password never appears in a debug string.
//! * **Bound.** At most `max_open` entries and at most [`DEFAULT_MAX_BYTES`]
//!   of file bytes held, least recently used first, plus an idle expiry. The
//!   byte budget matters because a cached source is the whole file in memory.
//!   The entry just opened is always kept, so one file over the budget still
//!   works; it is simply the only one cached.
//! * **Windows.** The source is read into memory, never memory-mapped (see
//!   `open::read_source`), so a cached document holds no handle on the file:
//!   the user can overwrite or delete it while the server runs. The price is
//!   the memory above, which the byte budget bounds.
//! * **Failures.** A file that was read but cannot be opened (a wrong or
//!   missing password after a rebuild scan, damage past repair) is remembered
//!   too, under the same key, so a retry does not repeat the scan. Read
//!   errors are not: they are about the moment, not the bytes.
//! * **Concurrency.** The stdio servers answer one request at a time on one
//!   thread, so the cache is owned by that loop (`&mut`) and needs no lock.
//!   Page work inside a request runs on worker threads over the shared
//!   `Arc<DocumentSnapshot>`. If requests ever run concurrently, wrap the
//!   cache in a `Mutex` and keep the lock off the open itself.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use exprim::document::DocumentSnapshot;

use crate::analysis::Derived;
use crate::open::{self, DocumentIdentity};

/// File bytes the cache may hold before it evicts the least recently used.
pub const DEFAULT_MAX_BYTES: u64 = 1 << 30;

/// A password held only to compare against later requests. Its `Debug` hides
/// the text so a debug-printed cache or entry cannot leak it.
#[derive(Clone, PartialEq, Eq)]
struct Secret(String);

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Secret(<redacted>)")
    }
}

#[derive(Debug)]
enum Opened {
    Snapshot(Arc<DocumentSnapshot>),
    /// The message of a failed parse, replayed without parsing again.
    Failed(String),
}

#[derive(Debug)]
struct Entry {
    identity: DocumentIdentity,
    opened: Opened,
    last_used: Instant,
    password: Option<Secret>,
    /// Analysis computed from this snapshot (furniture, inferred outline).
    /// Dropped with the entry, so it is as fresh as the bytes it read.
    derived: Arc<Derived>,
}

impl Entry {
    /// File bytes this entry keeps alive: none for a remembered failure.
    fn held_bytes(&self) -> u64 {
        match self.opened {
            Opened::Snapshot(_) => self.identity.len,
            Opened::Failed(_) => 0,
        }
    }
}

/// Whether a snapshot opened with `stored` may be reused to answer a later
/// request that supplied `requested`. Asymmetric by design: a password-less
/// request must never be handed a snapshot that required a password to
/// open — otherwise one client's password would silently unlock the
/// document for every subsequent password-less request against the same
/// path for the rest of the cache entry's `idle_timeout`.
fn password_matches(requested: Option<&str>, stored: Option<&str>) -> bool {
    match (requested, stored) {
        (None, None) => true,
        (Some(a), Some(b)) => a == b,
        (None, Some(_)) => false,
        (Some(_), None) => false,
    }
}

/// LRU cache of open document snapshots keyed by path identity.
#[derive(Debug)]
pub struct SnapshotCache {
    max_open: usize,
    max_bytes: u64,
    idle_timeout: Option<Duration>,
    entries: HashMap<String, Entry>,
    opens: u64,
}

impl SnapshotCache {
    pub fn new(max_open: usize, idle_timeout_secs: u64) -> Self {
        Self::with_byte_budget(max_open, idle_timeout_secs, DEFAULT_MAX_BYTES)
    }

    pub fn with_byte_budget(max_open: usize, idle_timeout_secs: u64, max_bytes: u64) -> Self {
        Self {
            max_open: max_open.max(1),
            max_bytes,
            idle_timeout: if idle_timeout_secs == 0 {
                None
            } else {
                Some(Duration::from_secs(idle_timeout_secs))
            },
            entries: HashMap::new(),
            opens: 0,
        }
    }

    /// The snapshot for `path`, from the cache when the file and password
    /// are the ones it was opened with, else opened now.
    pub fn get_or_open(
        &mut self,
        path: &Path,
        password: Option<&str>,
    ) -> Result<(DocumentIdentity, Arc<DocumentSnapshot>)> {
        self.evict_idle();
        let identity = DocumentIdentity::from_path(path)?;
        let key = identity.display_path();

        if let Some(entry) = self.entries.get_mut(&key) {
            let stored = entry.password.as_ref().map(|secret| secret.0.as_str());
            if entry.identity == identity && password_matches(password, stored) {
                entry.last_used = Instant::now();
                return match &entry.opened {
                    Opened::Snapshot(snapshot) => {
                        Ok((entry.identity.clone(), Arc::clone(snapshot)))
                    }
                    Opened::Failed(message) => Err(anyhow!("{message}")),
                };
            }
            // File changed or password mismatch — drop and reopen.
            self.entries.remove(&key);
        }

        // Read before evicting: a file that cannot be read changes nothing.
        let source = open::read_source(&identity)?;
        self.opens += 1;
        let (opened, result) = match open::open_from_source(&identity, source, password) {
            Ok(snapshot) => {
                let snapshot = Arc::new(snapshot);
                let kept = Opened::Snapshot(Arc::clone(&snapshot));
                (kept, Ok((identity.clone(), snapshot)))
            }
            Err(err) => (Opened::Failed(format!("{err:#}")), Err(err)),
        };
        let entry = Entry {
            identity,
            opened,
            last_used: Instant::now(),
            password: password.map(|text| Secret(text.to_owned())),
            derived: Arc::new(Derived::default()),
        };
        self.make_room(entry.held_bytes());
        self.entries.insert(key, entry);
        result
    }

    /// What was derived from the cached snapshot of `identity`, to be filled
    /// in on first use. A document that is not cached (it was evicted by its
    /// own size, or this is not a cached call) gets a fresh, unshared one.
    pub fn derived(&self, identity: &DocumentIdentity) -> Arc<Derived> {
        self.entries
            .get(&identity.display_path())
            .filter(|entry| entry.identity == *identity)
            .map_or_else(
                || Arc::new(Derived::default()),
                |entry| Arc::clone(&entry.derived),
            )
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// How many times a file was actually read and parsed, as opposed to
    /// answered from the cache.
    pub fn opens(&self) -> u64 {
        self.opens
    }

    /// File bytes the cached snapshots hold.
    pub fn held_bytes(&self) -> u64 {
        self.entries.values().map(Entry::held_bytes).sum()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    fn evict_idle(&mut self) {
        let Some(timeout) = self.idle_timeout else {
            return;
        };
        let now = Instant::now();
        self.entries
            .retain(|_, entry| now.duration_since(entry.last_used) <= timeout);
    }

    /// Evict least recently used entries until one more entry of `incoming`
    /// bytes fits both the count and the byte bound. An empty cache always
    /// admits it.
    fn make_room(&mut self, incoming: u64) {
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_open
                || self.held_bytes().saturating_add(incoming) > self.max_bytes)
        {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| key.clone());
            let Some(key) = oldest else {
                break;
            };
            self.entries.remove(&key);
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::unwrap_used)]

    use super::*;

    #[test]
    fn password_matches_never_serves_a_protected_snapshot_password_less() {
        assert!(password_matches(None, None));
        assert!(password_matches(Some("secret"), Some("secret")));
        assert!(!password_matches(Some("wrong"), Some("secret")));
        // The bug: a snapshot opened with a password must not be reused for
        // a later request that supplied none.
        assert!(!password_matches(None, Some("secret")));
        // Symmetric case, already correct before the fix: a request that
        // supplies a password must not reuse a password-less snapshot.
        assert!(!password_matches(Some("secret"), None));
    }

    #[test]
    fn debug_output_never_contains_the_password() {
        let entry = Secret("hunter2".to_owned());
        assert!(!format!("{entry:?}").contains("hunter2"));
    }
}
