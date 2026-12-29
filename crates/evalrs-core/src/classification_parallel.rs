use std::ops::Range;
use std::sync::OnceLock;

use rayon::ThreadPool;
use rayon::prelude::*;

use super::{ClassificationStats, ClassificationStatsError, LabelSlice};

const MAX_SCRATCH_BYTES: usize = 8 * 1024 * 1024;
const CLASS_BYTES_PER_CHUNK: usize = 3 * size_of::<u64>();

pub(super) fn execution(samples: usize, classes: usize) -> Option<(&'static ThreadPool, usize)> {
    static MIN_SAMPLES: OnceLock<Option<usize>> = OnceLock::new();

    if !crate::parallel::is_owner_process() {
        return None;
    }
    let minimum =
        *MIN_SAMPLES.get_or_init(|| crate::parallel::minimum("EVALRS_PARALLEL_MIN_SAMPLES"));
    if samples < minimum? {
        return None;
    }
    let max_chunks = samples.min(MAX_SCRATCH_BYTES / CLASS_BYTES_PER_CHUNK / classes);
    crate::parallel::execution(max_chunks)
}

impl LabelSlice<'_> {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Usize(labels) => labels.len(),
            Self::I32(labels) => labels.len(),
            Self::I64(labels) => labels.len(),
        }
    }

    fn slice(self, range: Range<usize>) -> Self {
        match self {
            Self::Usize(labels) => Self::Usize(&labels[range]),
            Self::I32(labels) => Self::I32(&labels[range]),
            Self::I64(labels) => Self::I64(&labels[range]),
        }
    }
}

impl ClassificationStats {
    pub(super) fn update_parallel(
        &mut self,
        predictions: LabelSlice<'_>,
        references: LabelSlice<'_>,
        pool: &ThreadPool,
        chunks: usize,
    ) -> Result<(), ClassificationStatsError> {
        let samples = predictions.len();
        self.checked_update_total(samples, references.len())?;
        let classes = self.num_classes();
        let chunk_size = samples.div_ceil(chunks);
        let mut results: Vec<_> = pool.install(|| {
            (0..samples.div_ceil(chunk_size))
                .into_par_iter()
                .map(|chunk| {
                    let start = chunk * chunk_size;
                    let range = start..start + chunk_size.min(samples - start);
                    let mut partial = Self::new(classes)?;
                    partial
                        .update_sequential(
                            predictions.slice(range.clone()),
                            references.slice(range),
                        )
                        .map_err(|error| match error {
                            ClassificationStatsError::InvalidLabel {
                                input,
                                index,
                                num_classes,
                            } => ClassificationStatsError::InvalidLabel {
                                input,
                                index: start + index,
                                num_classes,
                            },
                            other => other,
                        })?;
                    Ok(partial)
                })
                .collect()
        });

        // Rayon preserves indexed chunk order. Match sequential validation by
        // choosing the first bad prediction before considering bad references.
        let error_index = results
            .iter()
            .position(|result| {
                matches!(
                    result,
                    Err(ClassificationStatsError::InvalidLabel {
                        input: "predictions",
                        ..
                    })
                )
            })
            .or_else(|| results.iter().position(Result::is_err));
        if let Some(index) = error_index {
            return results.swap_remove(index).map(|_| ());
        }

        let mut partials = results.into_iter();
        let mut combined = partials.next().expect("nonempty batch")?;
        for partial in partials {
            combined.merge(&partial?)?;
        }
        self.merge(&combined)
    }
}
