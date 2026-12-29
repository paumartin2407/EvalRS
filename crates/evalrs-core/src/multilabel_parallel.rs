use std::sync::OnceLock;

use rayon::{ThreadPool, prelude::*};

use super::{LabelCounts, MultilabelError, MultilabelStats, RowMarkers, checked_add};

const SCRATCH_LIMIT: usize = 128 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reduction {
    Dense,
    Touched,
}

pub(super) struct Execution<'a> {
    pool: &'a ThreadPool,
    chunks: usize,
    reduction: Reduction,
    balance_active: bool,
    diagnostics: bool,
}

impl MultilabelStats {
    pub(super) fn parallel_execution(
        &self,
        rows: usize,
        references: usize,
    ) -> Option<Execution<'static>> {
        static CONFIG: OnceLock<(Option<usize>, Reduction, bool, bool)> = OnceLock::new();
        if rows != references || !crate::parallel::is_owner_process() {
            return None;
        }
        let &(minimum, reduction, balance_active, diagnostics) = CONFIG.get_or_init(|| {
            (
                crate::parallel::minimum("EVALRS_MULTILABEL_MIN_ROWS"),
                if std::env::var("EVALRS_MULTILABEL_REDUCTION").as_deref() == Ok("touched") {
                    Reduction::Touched
                } else {
                    Reduction::Dense
                },
                std::env::var("EVALRS_MULTILABEL_BALANCE").as_deref() == Ok("active"),
                std::env::var("EVALRS_MULTILABEL_DIAGNOSTICS").as_deref() == Ok("1"),
            )
        });
        if rows < minimum? {
            return None;
        }
        let per_class = size_of::<LabelCounts>()
            + size_of::<RowMarkers>()
            + usize::from(reduction == Reduction::Touched) * size_of::<usize>();
        let max_chunks = rows.min(SCRATCH_LIMIT / per_class / self.classes.len());
        let (pool, chunks) = crate::parallel::execution(max_chunks)?;
        Some(Execution {
            pool,
            chunks,
            reduction,
            balance_active,
            diagnostics,
        })
    }

    pub(super) fn update_parallel<'a, P, R>(
        &mut self,
        predictions: P,
        references: R,
        offsets: Option<(&[usize], &[usize])>,
        execution: Execution<'_>,
    ) -> Result<(), MultilabelError>
    where
        P: ExactSizeIterator<Item = &'a [usize]> + Clone + Sync,
        R: ExactSizeIterator<Item = &'a [usize]> + Clone + Sync,
    {
        let classes = self.classes.len();
        let rows = predictions.len();
        let mut cuts = Vec::with_capacity(execution.chunks + 1);
        cuts.push(0);
        let offsets = offsets.filter(|_| execution.balance_active);
        for chunk in 1..execution.chunks {
            let ideal = if let Some((predicted, reference)) = offsets {
                let work =
                    |row: usize| row as u128 + predicted[row] as u128 + reference[row] as u128;
                let target = work(rows) * chunk as u128 / execution.chunks as u128;
                let mut low = 0;
                let mut high = rows;
                while low < high {
                    let middle = low + (high - low) / 2;
                    if work(middle) < target {
                        low = middle + 1;
                    } else {
                        high = middle;
                    }
                }
                low
            } else {
                (rows as u128 * chunk as u128 / execution.chunks as u128) as usize
            };
            cuts.push(ideal.clamp(cuts[chunk - 1] + 1, rows - (execution.chunks - chunk)));
        }
        cuts.push(rows);
        let partials: Vec<_> = execution.pool.install(|| {
            cuts.par_windows(2)
                .map(|pair| {
                    let start = pair[0];
                    let count = pair[1] - start;
                    let p = predictions.clone().skip(start).take(count);
                    let r = references.clone().skip(start).take(count);
                    let mut touched = Vec::new();
                    let mut timing = (0, 0);
                    let reserve_start = execution.diagnostics.then(std::time::Instant::now);
                    if execution.reduction == Reduction::Touched {
                        touched
                            .try_reserve_exact(classes)
                            .map_err(MultilabelError::AllocationFailed)?;
                    }
                    let reserve_elapsed =
                        reserve_start.map_or(0, |start| start.elapsed().as_nanos());
                    let timers = execution.diagnostics.then_some(&mut timing);
                    let delta = if execution.reduction == Reduction::Touched {
                        Self::count_rows::<true>(classes, p, r, start, &mut touched, timers)?
                    } else {
                        Self::count_rows::<false>(classes, p, r, start, &mut touched, timers)?
                    };
                    Ok((delta, touched, (timing.0 + reserve_elapsed, timing.1)))
                })
                .collect()
        });

        let merge_start = execution.diagnostics.then(std::time::Instant::now);
        if let Some(index) = partials.iter().position(Result::is_err) {
            return partials
                .into_iter()
                .nth(index)
                .expect("worker error")
                .map(|_| ());
        }
        let mut samples = self.samples;
        let mut totals = self.totals;
        let mut difference = self.symmetric_difference;
        for partial in &partials {
            let (delta, _, _) = partial.as_ref().expect("checked worker result");
            samples = checked_add(samples, delta.samples)?;
            totals = totals.checked_add(delta.totals)?;
            difference = checked_add(difference, delta.symmetric_difference)?;
        }

        // Every class and exact-match count is bounded by the checked sample total.
        let mut setup_ns = 0;
        let mut row_ns = 0;
        for partial in partials {
            let (delta, touched, timing) = partial.expect("checked worker result");
            setup_ns += timing.0;
            row_ns += timing.1;
            if execution.reduction == Reduction::Touched {
                for label in touched {
                    add(&mut self.classes[label], delta.classes[label]);
                }
            } else {
                for (left, right) in self.classes.iter_mut().zip(delta.classes) {
                    add(left, right);
                }
            }
            self.exact_matches += delta.exact_matches;
            self.jaccard_sum += delta.jaccard_sum;
            self.sample_f1_sum += delta.sample_f1_sum;
        }
        self.samples = samples;
        self.totals = totals;
        self.symmetric_difference = difference;
        if let Some(start) = merge_start {
            eprintln!(
                "multilabel-stages {rows} {} {setup_ns} {row_ns} {}",
                execution.chunks,
                start.elapsed().as_nanos()
            );
        }
        Ok(())
    }
}

fn add(left: &mut LabelCounts, right: LabelCounts) {
    left.predictions += right.predictions;
    left.references += right.references;
    left.intersection += right.intersection;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multilabel::MultilabelPlan;
    use rayon::ThreadPoolBuilder;

    #[test]
    fn parallel_counts_match_and_worker_errors_leave_state_unchanged() {
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let metrics = MultilabelPlan::new(&[
            "hamming_loss",
            "jaccard_samples",
            "subset_accuracy",
            "f1_micro",
            "f1_macro",
            "f1_samples",
        ])
        .unwrap();
        let p: &[&[usize]] = &[&[1], &[], &[0, 3], &[1, 0, 2], &[0]];
        let r: &[&[usize]] = &[&[2], &[], &[3, 0], &[3, 0, 1], &[1]];
        let offsets = (&[0, 1, 1, 3, 6, 7][..], &[0, 1, 1, 3, 6, 7][..]);
        let mut sequential = MultilabelStats::new(4).unwrap();
        sequential
            .update_rows(p.iter().copied(), r.iter().copied())
            .unwrap();

        for reduction in [Reduction::Dense, Reduction::Touched] {
            for balance_active in [false, true] {
                let execution = || Execution {
                    pool: &pool,
                    chunks: 4,
                    reduction,
                    balance_active,
                    diagnostics: false,
                };
                let mut parallel = MultilabelStats::new(4).unwrap();
                parallel
                    .update_parallel(
                        p.iter().copied(),
                        r.iter().copied(),
                        Some(offsets),
                        execution(),
                    )
                    .unwrap();
                assert_eq!(parallel.classes, sequential.classes);
                assert_eq!(parallel.totals, sequential.totals);
                for ((_, actual), (_, expected)) in metrics
                    .compute(&parallel)
                    .into_iter()
                    .zip(metrics.compute(&sequential))
                {
                    assert!((actual - expected).abs() < 1e-12);
                }
                let before = parallel.clone();
                let invalid: &[&[usize]] = &[&[2], &[], &[3, 0], &[3, 0, 1], &[1, 1]];
                assert!(matches!(
                    parallel.update_parallel(
                        p.iter().copied(),
                        invalid.iter().copied(),
                        Some(offsets),
                        execution()
                    ),
                    Err(MultilabelError::DuplicateLabel {
                        row: 4,
                        input: "references",
                        label: 1
                    })
                ));
                assert_eq!(parallel, before);
                parallel
                    .update_parallel(
                        p.iter().copied(),
                        r.iter().copied(),
                        Some(offsets),
                        execution(),
                    )
                    .unwrap();
                let mut merged = sequential.clone();
                merged.merge(&sequential).unwrap();
                assert_eq!(parallel.classes, merged.classes);
                assert_eq!(parallel.samples, merged.samples);

                parallel.samples = u64::MAX;
                let before = parallel.clone();
                assert!(matches!(
                    parallel.update_parallel(
                        p.iter().copied(),
                        r.iter().copied(),
                        Some(offsets),
                        execution()
                    ),
                    Err(MultilabelError::CounterOverflow)
                ));
                assert_eq!(parallel, before);
            }
        }
    }
}
