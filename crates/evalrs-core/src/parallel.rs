use std::sync::OnceLock;

use rayon::{ThreadPool, ThreadPoolBuilder};

pub(crate) fn minimum(variable: &str) -> Option<usize> {
    std::env::var(variable)
        .ok()?
        .parse()
        .ok()
        .filter(|&value| value > 0)
}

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
