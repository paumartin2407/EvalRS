//! Shared counts for single-label multiclass evaluation.

use std::collections::TryReserveError;
use std::error::Error;
use std::fmt;

#[path = "classification_parallel.rs"]
mod parallel;

/// Per-class margins, true positives, and cached totals for a fixed label space.
#[derive(Debug)]
pub struct ClassificationStats {
    reference_counts: Vec<u64>,
    prediction_counts: Vec<u64>,
    true_positives: Vec<u64>,
    total: u64,
    correct: u64,
}

/// A borrowed batch of labels in one of the supported integer representations.
#[derive(Clone, Copy, Debug)]
pub enum LabelSlice<'a> {
    Usize(&'a [usize]),
    I32(&'a [i32]),
    I64(&'a [i64]),
}

impl LabelSlice<'_> {
    fn validate(
        self,
        input: &'static str,
        num_classes: usize,
    ) -> Result<(), ClassificationStatsError> {
        // An unsigned cast puts negative labels above the signed range.
        match self {
            Self::Usize(labels) => {
                validate_batch(labels, input, num_classes, |label| label >= num_classes)
            }
            Self::I32(labels) => {
                let upper = num_classes.min(i32::MAX as usize + 1) as u32;
                validate_batch(labels, input, num_classes, |label| label as u32 >= upper)
            }
            Self::I64(labels) => {
                let upper = (num_classes as u64).min(i64::MAX as u64 + 1);
                validate_batch(labels, input, num_classes, |label| label as u64 >= upper)
            }
        }
    }
}

pub(crate) fn match_totals(
    num_classes: usize,
    predictions: LabelSlice<'_>,
    references: LabelSlice<'_>,
) -> Result<(u64, u64), ClassificationStatsError> {
    let total = batch_size(predictions.len(), references.len())?;
    predictions.validate("predictions", num_classes)?;
    references.validate("references", num_classes)?;
    use LabelSlice::{I32, I64, Usize};
    // Both sides were validated, so mixed types can be compared after widening.
    let correct = match (predictions, references) {
        (Usize(left), Usize(right)) => count_matches(left, right, |a, b| a == b),
        (I32(left), I32(right)) => count_matches(left, right, |a, b| a == b),
        (I64(left), I64(right)) => count_matches(left, right, |a, b| a == b),
        (I32(signed), Usize(unsigned)) | (Usize(unsigned), I32(signed)) => {
            count_matches(signed, unsigned, |a, b| a as u64 == b as u64)
        }
        (I64(signed), Usize(unsigned)) | (Usize(unsigned), I64(signed)) => {
            count_matches(signed, unsigned, |a, b| a as u64 == b as u64)
        }
        (I32(narrow), I64(wide)) | (I64(wide), I32(narrow)) => {
            count_matches(narrow, wide, |a, b| i64::from(a) == b)
        }
    };
    Ok((total, correct))
}

fn count_matches<L: Copy, R: Copy>(left: &[L], right: &[R], equal: impl Fn(L, R) -> bool) -> u64 {
    left.iter()
        .zip(right)
        .map(|(&left, &right)| u64::from(equal(left, right)))
        .sum()
}

fn validate_batch<T: Copy + TryInto<usize>>(
    labels: &[T],
    input: &'static str,
    num_classes: usize,
    out_of_range: impl Fn(T) -> bool,
) -> Result<(), ClassificationStatsError> {
    // A branchless reduction can vectorize. Locate the first invalid index on error.
    if labels
        .iter()
        .fold(false, |invalid, &label| invalid | out_of_range(label))
    {
        return validate_labels(labels, input, num_classes);
    }
    Ok(())
}

/// An error constructing, updating, or merging multiclass counts.
#[derive(Debug)]
pub enum ClassificationStatsError {
    ZeroClasses,
    LengthMismatch {
        predictions: usize,
        references: usize,
    },
    InvalidLabel {
        input: &'static str,
        index: usize,
        num_classes: usize,
    },
    IncompatibleClasses {
        expected: usize,
        actual: usize,
    },
    CountOverflow,
    Allocation(TryReserveError),
}

impl fmt::Display for ClassificationStatsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroClasses => write!(formatter, "num_classes must be positive"),
            Self::LengthMismatch {
                predictions,
                references,
            } => write!(
                formatter,
                "predictions and references must have equal lengths (got {predictions} and {references})"
            ),
            Self::InvalidLabel {
                input,
                index,
                num_classes,
            } => write!(
                formatter,
                "{input}[{index}] must be a class ID in 0..{num_classes}"
            ),
            Self::IncompatibleClasses { expected, actual } => write!(
                formatter,
                "cannot merge states with different class counts ({expected} and {actual})"
            ),
            Self::CountOverflow => {
                write!(formatter, "classification sample count exceeds u64::MAX")
            }
            Self::Allocation(error) => {
                write!(
                    formatter,
                    "could not allocate classification counts: {error}"
                )
            }
        }
    }
}

impl Error for ClassificationStatsError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            _ => None,
        }
    }
}

impl ClassificationStats {
    /// Create an empty accumulator for class IDs in `0..num_classes`.
    pub fn new(num_classes: usize) -> Result<Self, ClassificationStatsError> {
        if num_classes == 0 {
            return Err(ClassificationStatsError::ZeroClasses);
        }

        Ok(Self {
            reference_counts: zero_counts(num_classes)?,
            prediction_counts: zero_counts(num_classes)?,
            true_positives: zero_counts(num_classes)?,
            total: 0,
            correct: 0,
        })
    }

    /// Add paired predictions and references, leaving counts intact on error.
    pub fn update(
        &mut self,
        predictions: &[usize],
        references: &[usize],
    ) -> Result<(), ClassificationStatsError> {
        self.update_labels(
            LabelSlice::Usize(predictions),
            LabelSlice::Usize(references),
        )
    }

    /// Add paired labels directly from borrowed slices of the supported integer types.
    pub fn update_labels(
        &mut self,
        predictions: LabelSlice<'_>,
        references: LabelSlice<'_>,
    ) -> Result<(), ClassificationStatsError> {
        if let Some((pool, chunks)) = parallel::execution(predictions.len(), self.num_classes()) {
            return self.update_parallel(predictions, references, pool, chunks);
        }
        self.update_sequential(predictions, references)
    }

    fn update_sequential(
        &mut self,
        predictions: LabelSlice<'_>,
        references: LabelSlice<'_>,
    ) -> Result<(), ClassificationStatsError> {
        match predictions {
            LabelSlice::Usize(predictions) => self.update_with_references(predictions, references),
            LabelSlice::I32(predictions) => self.update_with_references(predictions, references),
            LabelSlice::I64(predictions) => self.update_with_references(predictions, references),
        }
    }

    fn update_with_references<P>(
        &mut self,
        predictions: &[P],
        references: LabelSlice<'_>,
    ) -> Result<(), ClassificationStatsError>
    where
        P: Copy + TryInto<usize>,
    {
        match references {
            LabelSlice::Usize(references) => self.update_typed(predictions, references),
            LabelSlice::I32(references) => self.update_typed(predictions, references),
            LabelSlice::I64(references) => self.update_typed(predictions, references),
        }
    }

    fn update_typed<P, R>(
        &mut self,
        predictions: &[P],
        references: &[R],
    ) -> Result<(), ClassificationStatsError>
    where
        P: Copy + TryInto<usize>,
        R: Copy + TryInto<usize>,
    {
        let total = self.checked_update_total(predictions.len(), references.len())?;
        let num_classes = self.num_classes();
        validate_labels(predictions, "predictions", num_classes)?;
        validate_labels(references, "references", num_classes)?;

        // The labels were checked against this class space and every count is
        // bounded by the checked new total.
        for (&prediction, &reference) in predictions.iter().zip(references) {
            let prediction = prediction.try_into().ok().expect("validated prediction");
            let reference = reference.try_into().ok().expect("validated reference");
            self.prediction_counts[prediction] += 1;
            self.reference_counts[reference] += 1;
            if prediction == reference {
                self.true_positives[reference] += 1;
                self.correct += 1;
            }
        }
        self.total = total;
        Ok(())
    }

    fn checked_update_total(
        &self,
        predictions: usize,
        references: usize,
    ) -> Result<u64, ClassificationStatsError> {
        self.checked_total(batch_size(predictions, references)?)
    }

    /// Add another state's counts, leaving the source available for reuse.
    ///
    /// Each merge adds all of the source observations. The caller must pass
    /// disjoint shards to count each observation once.
    pub fn merge(&mut self, other: &Self) -> Result<(), ClassificationStatsError> {
        if self.num_classes() != other.num_classes() {
            return Err(ClassificationStatsError::IncompatibleClasses {
                expected: self.num_classes(),
                actual: other.num_classes(),
            });
        }
        let total = self.checked_total(other.total)?;

        // Each stored count is bounded by the total of its source state.
        add_counts(&mut self.reference_counts, &other.reference_counts);
        add_counts(&mut self.prediction_counts, &other.prediction_counts);
        add_counts(&mut self.true_positives, &other.true_positives);
        self.correct += other.correct;
        self.total = total;
        Ok(())
    }

    fn checked_total(&self, added: u64) -> Result<u64, ClassificationStatsError> {
        self.total
            .checked_add(added)
            .ok_or(ClassificationStatsError::CountOverflow)
    }

    /// Return the size of the configured label space.
    pub fn num_classes(&self) -> usize {
        self.reference_counts.len()
    }

    /// Return the number of paired samples.
    pub fn total(&self) -> u64 {
        self.total
    }

    /// Return the number of samples whose prediction matched the reference.
    pub fn correct(&self) -> u64 {
        self.correct
    }

    /// Return reference support indexed by class ID.
    pub fn reference_counts(&self) -> &[u64] {
        &self.reference_counts
    }

    /// Return prediction support indexed by class ID.
    pub fn prediction_counts(&self) -> &[u64] {
        &self.prediction_counts
    }

    /// Return correctly predicted sample counts indexed by class ID.
    pub fn true_positives(&self) -> &[u64] {
        &self.true_positives
    }
}

fn batch_size(predictions: usize, references: usize) -> Result<u64, ClassificationStatsError> {
    if predictions != references {
        return Err(ClassificationStatsError::LengthMismatch {
            predictions,
            references,
        });
    }
    u64::try_from(predictions).map_err(|_| ClassificationStatsError::CountOverflow)
}

fn zero_counts(num_classes: usize) -> Result<Vec<u64>, ClassificationStatsError> {
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(num_classes)
        .map_err(ClassificationStatsError::Allocation)?;
    counts.resize(num_classes, 0);
    Ok(counts)
}

fn validate_labels<T: Copy + TryInto<usize>>(
    labels: &[T],
    input: &'static str,
    num_classes: usize,
) -> Result<(), ClassificationStatsError> {
    for (index, &label) in labels.iter().enumerate() {
        if !label.try_into().is_ok_and(|label| label < num_classes) {
            return Err(ClassificationStatsError::InvalidLabel {
                input,
                index,
                num_classes,
            });
        }
    }
    Ok(())
}

fn add_counts(counts: &mut [u64], added: &[u64]) {
    for (count, value) in counts.iter_mut().zip(added) {
        *count += value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PREDICTIONS: [usize; 4] = [0, 0, 2, 1];
    const REFERENCES: [usize; 4] = [0, 1, 2, 2];

    fn fixture() -> ClassificationStats {
        let mut stats = ClassificationStats::new(3).unwrap();
        stats.update(&PREDICTIONS, &REFERENCES).unwrap();
        stats
    }

    fn assert_same_counts(actual: &ClassificationStats, expected: &ClassificationStats) {
        assert_eq!(actual.num_classes(), expected.num_classes());
        assert_eq!(actual.total(), expected.total());
        assert_eq!(actual.correct(), expected.correct());
        assert_eq!(actual.reference_counts(), expected.reference_counts());
        assert_eq!(actual.prediction_counts(), expected.prediction_counts());
        assert_eq!(actual.true_positives(), expected.true_positives());
    }

    #[test]
    fn counts_equal_and_unequal_label_pairs() {
        let stats = fixture();
        assert_eq!(stats.num_classes(), 3);
        assert_eq!(stats.reference_counts(), &[1, 1, 2]);
        assert_eq!(stats.prediction_counts(), &[2, 1, 1]);
        assert_eq!(stats.true_positives(), &[1, 0, 1]);
        assert_eq!(stats.total(), 4);
        assert_eq!(stats.correct(), 2);
    }

    #[test]
    fn accepts_empty_updates_and_keeps_unused_classes() {
        let empty = ClassificationStats::new(4).unwrap();
        let mut stats = ClassificationStats::new(4).unwrap();
        stats.update(&[], &[]).unwrap();
        assert_same_counts(&stats, &empty);

        stats.update(&PREDICTIONS, &REFERENCES).unwrap();
        assert_eq!(stats.reference_counts(), &[1, 1, 2, 0]);
        assert_eq!(stats.prediction_counts(), &[2, 1, 1, 0]);
        assert_eq!(stats.true_positives(), &[1, 0, 1, 0]);
        assert_eq!(stats.total(), 4);
        assert_eq!(stats.correct(), 2);
    }

    #[test]
    fn rejects_invalid_class_counts_and_impossible_allocation() {
        assert!(matches!(
            ClassificationStats::new(0),
            Err(ClassificationStatsError::ZeroClasses)
        ));
        assert!(matches!(
            ClassificationStats::new(usize::MAX),
            Err(ClassificationStatsError::Allocation(_))
        ));
    }

    #[test]
    fn invalid_updates_and_merges_preserve_existing_counts() {
        let expected = fixture();
        let mut stats = fixture();
        assert!(matches!(
            stats.update(&[0, 1], &[0]),
            Err(ClassificationStatsError::LengthMismatch { .. })
        ));
        assert_same_counts(&stats, &expected);
        assert!(matches!(
            stats.update(&[0, 3], &[0, 1]),
            Err(ClassificationStatsError::InvalidLabel {
                input: "predictions",
                index: 1,
                num_classes: 3
            })
        ));
        assert_same_counts(&stats, &expected);
        assert!(matches!(
            stats.update_labels(LabelSlice::I32(&[0, 1]), LabelSlice::I64(&[0, -1])),
            Err(ClassificationStatsError::InvalidLabel {
                input: "references",
                index: 1,
                num_classes: 3
            })
        ));
        assert_same_counts(&stats, &expected);
        assert!(matches!(
            stats.merge(&ClassificationStats::new(4).unwrap()),
            Err(ClassificationStatsError::IncompatibleClasses { .. })
        ));
        assert_same_counts(&stats, &expected);

        stats.merge(&expected).unwrap();
        assert_eq!(stats.total(), 8);
        assert_eq!(stats.correct(), 4);
    }

    #[test]
    fn all_typed_slice_pairs_produce_the_same_counts() {
        let expected = fixture();
        let prediction_types = [
            LabelSlice::Usize(&PREDICTIONS),
            LabelSlice::I32(&[0, 0, 2, 1]),
            LabelSlice::I64(&[0, 0, 2, 1]),
        ];
        let reference_types = [
            LabelSlice::Usize(&REFERENCES),
            LabelSlice::I32(&[0, 1, 2, 2]),
            LabelSlice::I64(&[0, 1, 2, 2]),
        ];
        for predictions in prediction_types {
            for references in reference_types {
                let mut stats = ClassificationStats::new(3).unwrap();
                stats.update_labels(predictions, references).unwrap();
                assert_same_counts(&stats, &expected);
            }
        }
    }

    #[test]
    fn parallel_streaming_merges_match_sequential_counts_and_scores() {
        use crate::classification::ClassificationPlan;

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let predictions = [0i32, 1, 0, 2, 1, 2, 0, 0, 1];
        let references = [2i64, 1, 0, 2, 0, 1, 0, 2, 1];
        let mut expected = ClassificationStats::new(4).unwrap();
        expected
            .update_sequential(LabelSlice::I32(&predictions), LabelSlice::I64(&references))
            .unwrap();
        let mut streamed = ClassificationStats::new(4).unwrap();
        let mut merged = ClassificationStats::new(4).unwrap();
        for (predictions, references) in predictions.chunks(5).zip(references.chunks(5)) {
            let predictions = LabelSlice::I32(predictions);
            let references = LabelSlice::I64(references);
            streamed
                .update_parallel(predictions, references, &pool, 3)
                .unwrap();
            let mut shard = ClassificationStats::new(4).unwrap();
            shard
                .update_parallel(predictions, references, &pool, 3)
                .unwrap();
            merged.merge(&shard).unwrap();
        }
        let plan = ClassificationPlan::new(&["accuracy", "f1_macro", "mcc"]).unwrap();
        for stats in [&streamed, &merged] {
            assert_same_counts(stats, &expected);
            assert_eq!(plan.compute(stats), plan.compute(&expected));
        }
    }

    #[test]
    fn parallel_worker_errors_keep_batch_indices_validation_order_and_atomicity() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let mut stats = fixture();
        let predictions = LabelSlice::I32(&[0, 1, 2, 1, 2, -1, 3]);
        let references = LabelSlice::I64(&[-1, 1, 2, 1, 2, 0, 0]);
        assert!(matches!(
            stats.update_parallel(predictions, references, &pool, 3),
            Err(ClassificationStatsError::InvalidLabel {
                input: "predictions",
                index: 5,
                ..
            })
        ));
        let valid = LabelSlice::Usize(&[0, 1, 2, 1, 2, 0, 0]);
        let late_invalid = LabelSlice::I64(&[0, 1, 2, 1, 2, 0, 3]);
        assert!(matches!(
            stats.update_parallel(valid, LabelSlice::I32(&[0, 1]), &pool, 3),
            Err(ClassificationStatsError::LengthMismatch {
                predictions: 7,
                references: 2
            })
        ));
        assert!(matches!(
            stats.update_parallel(valid, late_invalid, &pool, 3),
            Err(ClassificationStatsError::InvalidLabel {
                input: "references",
                index: 6,
                ..
            })
        ));
        assert_same_counts(&stats, &fixture());
        stats.update_parallel(valid, valid, &pool, 3).unwrap();
        assert_eq!(stats.total(), 11);

        let mut at_limit = ClassificationStats::new(3).unwrap();
        at_limit.total = u64::MAX;
        at_limit.reference_counts[0] = u64::MAX;
        at_limit.prediction_counts[0] = u64::MAX;
        at_limit.true_positives[0] = u64::MAX;
        at_limit.correct = u64::MAX;
        assert!(matches!(
            at_limit.update_parallel(valid, valid, &pool, 3),
            Err(ClassificationStatsError::CountOverflow)
        ));
        assert_eq!(at_limit.total(), u64::MAX);
        assert_eq!(at_limit.correct(), u64::MAX);
        assert_eq!(at_limit.reference_counts(), &[u64::MAX, 0, 0]);
        assert_eq!(at_limit.prediction_counts(), &[u64::MAX, 0, 0]);
        assert_eq!(at_limit.true_positives(), &[u64::MAX, 0, 0]);
    }

    #[test]
    fn repeated_merges_add_every_observation_again() {
        let source = fixture();
        let mut merged = ClassificationStats::new(3).unwrap();
        let mut streamed = ClassificationStats::new(3).unwrap();
        for _ in 0..2 {
            merged.merge(&source).unwrap();
            streamed.update(&PREDICTIONS, &REFERENCES).unwrap();
            assert_same_counts(&merged, &streamed);
        }
        assert_same_counts(&source, &fixture());
    }

    #[test]
    fn overflow_rejection_preserves_counts_after_reaching_the_limit() {
        fn near_limit() -> ClassificationStats {
            ClassificationStats {
                reference_counts: vec![u64::MAX - 2, 1],
                prediction_counts: vec![u64::MAX - 1, 0],
                true_positives: vec![u64::MAX - 2, 0],
                total: u64::MAX - 1,
                correct: u64::MAX - 2,
            }
        }

        let mut source = ClassificationStats::new(2).unwrap();
        source.update(&[0], &[0]).unwrap();
        let mut streamed = near_limit();
        streamed.update(&[0], &[0]).unwrap();
        let mut merged = near_limit();
        merged.merge(&source).unwrap();
        assert_eq!(streamed.total(), u64::MAX);
        assert_same_counts(&merged, &streamed);

        assert!(matches!(
            merged.update(&[0], &[0]),
            Err(ClassificationStatsError::CountOverflow)
        ));
        assert_same_counts(&merged, &streamed);
        assert!(matches!(
            merged.merge(&source),
            Err(ClassificationStatsError::CountOverflow)
        ));
        assert_same_counts(&merged, &streamed);
        merged.update(&[], &[]).unwrap();
        merged.merge(&ClassificationStats::new(2).unwrap()).unwrap();
        assert_same_counts(&merged, &streamed);
    }

    #[test]
    fn seeded_partitions_preserve_count_invariants() {
        fn sample(seed: &mut u64, upper: usize) -> usize {
            *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (*seed >> 32) as usize % upper
        }

        for seed in 0..64 {
            let mut rng = seed;
            let num_classes = 1 + sample(&mut rng, 16);
            let num_samples = sample(&mut rng, 128);
            let predictions: Vec<_> = (0..num_samples)
                .map(|_| sample(&mut rng, num_classes))
                .collect();
            let references: Vec<_> = (0..num_samples)
                .map(|_| sample(&mut rng, num_classes))
                .collect();
            let first_split = sample(&mut rng, num_samples + 1);
            let second_split = first_split + sample(&mut rng, num_samples + 1 - first_split);

            let mut whole = ClassificationStats::new(num_classes).unwrap();
            whole.update(&predictions, &references).unwrap();
            assert_eq!(whole.total(), num_samples as u64);
            assert_eq!(whole.reference_counts().iter().sum::<u64>(), whole.total());
            assert_eq!(whole.prediction_counts().iter().sum::<u64>(), whole.total());
            assert_eq!(whole.true_positives().iter().sum::<u64>(), whole.correct());
            for class in 0..num_classes {
                assert!(whole.true_positives()[class] <= whole.reference_counts()[class]);
                assert!(whole.true_positives()[class] <= whole.prediction_counts()[class]);
            }

            let mut streamed = ClassificationStats::new(num_classes).unwrap();
            let mut merged = ClassificationStats::new(num_classes).unwrap();
            for [start, end] in [
                [0, first_split],
                [first_split, second_split],
                [second_split, num_samples],
            ] {
                let predictions = &predictions[start..end];
                let references = &references[start..end];
                streamed.update(predictions, references).unwrap();
                let mut shard = ClassificationStats::new(num_classes).unwrap();
                shard.update(predictions, references).unwrap();
                merged.merge(&shard).unwrap();
            }
            assert_same_counts(&streamed, &whole);
            assert_same_counts(&merged, &whole);
        }
    }
}
