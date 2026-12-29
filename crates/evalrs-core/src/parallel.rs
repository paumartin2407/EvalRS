use std::sync::OnceLock;
#[cfg(unix)]
use std::sync::atomic::{AtomicU32, Ordering};

use rayon::{ThreadPool, ThreadPoolBuilder};

/// Claim process ownership before accessing any cached parallel configuration.
pub(crate) fn is_owner_process() -> bool {
    #[cfg(unix)]
    {
        static OWNER: AtomicU32 = AtomicU32::new(0);

        // Claim before initialization so a fork during initialization skips the
        // inherited OnceLocks as well as an already initialized pool.
        let current = std::process::id();
        let owner = OWNER.load(Ordering::Acquire);
        if owner == 0 {
            return match OWNER.compare_exchange(0, current, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => true,
                Err(owner) => owner == current,
            };
        }
        owner == current
    }
    #[cfg(not(unix))]
    true
}

pub(crate) fn minimum(variable: &str) -> Option<usize> {
    std::env::var(variable)
        .ok()?
        .parse()
        .ok()
        .filter(|&value| value > 0)
}

/// Select a shared pool after the caller has checked process ownership.
pub(crate) fn execution(max_chunks: usize) -> Option<(&'static ThreadPool, usize)> {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    if max_chunks < 2 {
        return None;
    }
    let pool = POOL
        .get_or_init(|| ThreadPoolBuilder::new().build().ok())
        .as_ref()?;
    let chunks = max_chunks.min(pool.current_num_threads());
    (chunks > 1).then_some((pool, chunks))
}
