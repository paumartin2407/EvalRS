//! Sparse multilabel accumulation and metric computation.

use std::collections::{HashMap, TryReserveError};
use std::error::Error;
use std::fmt;

#[path = "multilabel_parallel.rs"]
mod parallel;

// A batch cannot touch more classes than it has label entries. Keep direct
// indexing for small class spaces and when that upper bound is less selective.
const MIN_SPARSE_CLASSES: usize = 16_384;
const SPARSE_ENTRY_DIVISOR: usize = 32;

/// Validation, allocation, or counter failure for sparse multilabel evaluation.
#[derive(Debug)]
pub enum MultilabelError {
    InvalidClassCount,
    AllocationFailed(TryReserveError),
    MismatchedRows {
        predictions: usize,
        references: usize,
    },
    LabelOutOfRange {
        input: &'static str,
        row: usize,
        label: usize,
        num_classes: usize,
    },
    DuplicateLabel {
        input: &'static str,
        row: usize,
        label: usize,
    },
    IncompatibleClassCounts {
        expected: usize,
        actual: usize,
    },
    InvalidOffsets {
        input: &'static str,
    },
    CounterOverflow,
    EmptyMetrics,
    UnknownMetric(String),
    DuplicateMetric(&'static str),
}

impl fmt::Display for MultilabelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidClassCount => write!(formatter, "num_classes must be positive"),
            Self::AllocationFailed(error) => {
                write!(
                    formatter,
                    "could not allocate class counts or row markers: {error}"
                )
            }
            Self::MismatchedRows {
                predictions,
                references,
            } => write!(
                formatter,
                "received {predictions} prediction rows and {references} reference rows"
            ),
            Self::LabelOutOfRange {
                input,
                row,
                label,
                num_classes,
            } => write!(
                formatter,
                "{input} row {row} has label {label} outside 0..{num_classes}"
            ),
            Self::DuplicateLabel { input, row, label } => {
                write!(formatter, "{input} row {row} repeats label {label}")
            }
            Self::IncompatibleClassCounts { expected, actual } => write!(
                formatter,
                "cannot merge states with {expected} and {actual} classes"
            ),
            Self::InvalidOffsets { input } => write!(
                formatter,
                "{input} offsets must start at zero, be nondecreasing, and end at the indices length"
            ),
            Self::CounterOverflow => write!(formatter, "multilabel counter overflow"),
            Self::EmptyMetrics => write!(formatter, "at least one metric is required"),
            Self::UnknownMetric(name) => write!(formatter, "unknown multilabel metric {name:?}"),
            Self::DuplicateMetric(name) => {
                write!(formatter, "duplicate multilabel metric {name:?}")
            }
        }
    }
}

impl Error for MultilabelError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::AllocationFailed(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LabelCounts {
    predictions: u64,
    references: u64,
    intersection: u64,
}

impl LabelCounts {
    fn checked_add(self, other: Self) -> Result<Self, MultilabelError> {
        Ok(Self {
            predictions: checked_add(self.predictions, other.predictions)?,
            references: checked_add(self.references, other.references)?,
            intersection: checked_add(self.intersection, other.intersection)?,
        })
    }

    fn add(&mut self, other: Self) {
        self.predictions += other.predictions;
        self.references += other.references;
        self.intersection += other.intersection;
    }

    fn f1(self) -> f64 {
        ratio(
            2.0 * self.intersection as f64,
            self.predictions as f64 + self.references as f64,
        )
    }
}

struct RowMarkers {
    prediction: usize,
    reference: usize,
}

impl Default for RowMarkers {
    fn default() -> Self {
        Self {
            prediction: usize::MAX,
            reference: usize::MAX,
        }
    }
}

trait BatchClasses {
    fn lookup(
        &mut self,
        label: usize,
        input: &'static str,
        row: usize,
        num_classes: usize,
    ) -> Result<(&mut RowMarkers, &mut LabelCounts), MultilabelError>;
}

struct DenseBatch<'a, const TRACK_TOUCHED: bool> {
    counts: &'a mut [LabelCounts],
    markers: &'a mut [RowMarkers],
    touched: &'a mut Vec<usize>,
}

impl<const TRACK_TOUCHED: bool> BatchClasses for DenseBatch<'_, TRACK_TOUCHED> {
    #[inline]
    fn lookup(
        &mut self,
        label: usize,
        input: &'static str,
        row: usize,
        num_classes: usize,
    ) -> Result<(&mut RowMarkers, &mut LabelCounts), MultilabelError> {
        let marker = self
            .markers
            .get_mut(label)
            .ok_or(MultilabelError::LabelOutOfRange {
                input,
                row,
                label,
                num_classes,
            })?;
        let counts = &mut self.counts[label];
        if TRACK_TOUCHED && counts.predictions == 0 && counts.references == 0 {
            self.touched.push(label);
        }
        Ok((marker, counts))
    }
}

impl BatchClasses for HashMap<usize, (RowMarkers, LabelCounts)> {
    fn lookup(
        &mut self,
        label: usize,
        input: &'static str,
        row: usize,
        num_classes: usize,
    ) -> Result<(&mut RowMarkers, &mut LabelCounts), MultilabelError> {
        if label >= num_classes {
            return Err(MultilabelError::LabelOutOfRange {
                input,
                row,
                label,
                num_classes,
            });
        }
        if self.len() == self.capacity() {
            self.try_reserve(1)
                .map_err(MultilabelError::AllocationFailed)?;
        }
        let (markers, counts) = self.entry(label).or_default();
        Ok((markers, counts))
    }
}

/// Mergeable counts and sample score sums for sparse multilabel inputs.
#[derive(Debug)]
#[cfg_attr(test, derive(Clone, PartialEq))]
pub struct MultilabelStats {
    classes: Vec<LabelCounts>,
    totals: LabelCounts,
    samples: u64,
    exact_matches: u64,
    symmetric_difference: u64,
    jaccard_sum: f64,
    sample_f1_sum: f64,
}

impl MultilabelStats {
    /// Create an empty state for label IDs in `0..num_classes`.
    pub fn new(num_classes: usize) -> Result<Self, MultilabelError> {
        if num_classes == 0 {
            return Err(MultilabelError::InvalidClassCount);
        }
        Ok(Self::empty(class_vector(num_classes)?))
    }

    fn empty(classes: Vec<LabelCounts>) -> Self {
        Self {
            classes,
            totals: LabelCounts::default(),
            samples: 0,
            exact_matches: 0,
            symmetric_difference: 0,
            jaccard_sum: 0.0,
            sample_f1_sum: 0.0,
        }
    }

    /// Add paired sparse sets, leaving the state intact if any row is invalid.
    pub fn update(
        &mut self,
        predictions: &[Vec<usize>],
        references: &[Vec<usize>],
    ) -> Result<(), MultilabelError> {
        let active = || {
            predictions
                .iter()
                .chain(references)
                .map(Vec::len)
                .fold(0usize, usize::saturating_add)
        };
        let predictions = predictions.iter().map(Vec::as_slice);
        let references = references.iter().map(Vec::as_slice);
        if let Some(execution) = self.parallel_execution(predictions.len(), references.len()) {
            return self.update_parallel(predictions, references, None, execution);
        }
        self.update_rows(predictions, references, active)
    }

    /// Add flat sets with row offsets. An invalid batch leaves the state intact.
    ///
    /// Each offsets slice starts at zero, is nondecreasing, and ends at the
    /// corresponding indices length. Consecutive equal offsets encode empty rows.
    pub fn update_sparse(
        &mut self,
        prediction_indices: &[usize],
        prediction_offsets: &[usize],
        reference_indices: &[usize],
        reference_offsets: &[usize],
    ) -> Result<(), MultilabelError> {
        let predictions = sparse_rows(prediction_indices, prediction_offsets, "prediction")?;
        let references = sparse_rows(reference_indices, reference_offsets, "reference")?;
        if let Some(execution) = self.parallel_execution(predictions.len(), references.len()) {
            return self.update_parallel(
                predictions,
                references,
                Some((prediction_offsets, reference_offsets)),
                execution,
            );
        }
        self.update_rows(predictions, references, || {
            prediction_indices
                .len()
                .saturating_add(reference_indices.len())
        })
    }

    fn update_rows<'a>(
        &mut self,
        predictions: impl ExactSizeIterator<Item = &'a [usize]>,
        references: impl ExactSizeIterator<Item = &'a [usize]>,
        active: impl FnOnce() -> usize,
    ) -> Result<(), MultilabelError> {
        if predictions.len() != references.len() {
            return Err(MultilabelError::MismatchedRows {
                predictions: predictions.len(),
                references: references.len(),
            });
        }
        if predictions.len() == 0 {
            return Ok(());
        }

        let classes = self.classes.len();
        if classes >= MIN_SPARSE_CLASSES && active() <= classes / SPARSE_ENTRY_DIVISOR {
            let mut delta = Self::empty(Vec::new());
            delta.samples =
                u64::try_from(predictions.len()).map_err(|_| MultilabelError::CounterOverflow)?;
            let mut scratch = HashMap::new();
            for (row, (prediction, reference)) in predictions.zip(references).enumerate() {
                delta.count_row(prediction, reference, &mut scratch, row, classes)?;
            }
            // Validate every aggregate before applying any per-class delta.
            // Each class count is bounded by the checked sample total.
            self.merge_totals(&delta)?;
            for (label, (_, counts)) in scratch {
                self.classes[label].add(counts);
            }
            return Ok(());
        }

        let delta = Self::count_rows::<false>(
            self.classes.len(),
            predictions,
            references,
            0,
            &mut Vec::new(),
            None,
        )?;
        self.merge(&delta)
    }

    fn count_rows<'a, const TRACK_TOUCHED: bool>(
        num_classes: usize,
        predictions: impl ExactSizeIterator<Item = &'a [usize]>,
        references: impl ExactSizeIterator<Item = &'a [usize]>,
        first_row: usize,
        touched: &mut Vec<usize>,
        timings: Option<&mut (u128, u128)>,
    ) -> Result<Self, MultilabelError> {
        let start = timings.is_some().then(std::time::Instant::now);
        let samples =
            u64::try_from(predictions.len()).map_err(|_| MultilabelError::CounterOverflow)?;
        let mut delta = Self::new(num_classes)?;
        delta.samples = samples;
        let mut markers = class_vector::<RowMarkers>(num_classes)?;
        let ready = timings.is_some().then(std::time::Instant::now);
        let mut batch = DenseBatch::<TRACK_TOUCHED> {
            counts: &mut delta.classes,
            markers: &mut markers,
            touched,
        };
        let mut totals = Self::empty(Vec::new());
        for (row, (predictions, references)) in predictions.zip(references).enumerate() {
            totals.count_row(
                predictions,
                references,
                &mut batch,
                first_row + row,
                num_classes,
            )?;
        }
        delta.merge_totals(&totals)?;
        if let (Some(timings), Some(start), Some(ready)) = (timings, start, ready) {
            *timings = ((ready - start).as_nanos(), ready.elapsed().as_nanos());
        }
        Ok(delta)
    }

    #[inline]
    fn count_row(
        &mut self,
        predictions: &[usize],
        references: &[usize],
        batch: &mut impl BatchClasses,
        row: usize,
        num_classes: usize,
    ) -> Result<(), MultilabelError> {
        let prediction_count =
            u64::try_from(predictions.len()).map_err(|_| MultilabelError::CounterOverflow)?;
        let reference_count =
            u64::try_from(references.len()).map_err(|_| MultilabelError::CounterOverflow)?;
        // Duplicate checks limit each class to one increment per side per row.
        // The batch's checked sample count therefore bounds the class counters.
        for &label in predictions {
            let (marker, counts) = batch.lookup(label, "predictions", row, num_classes)?;
            if marker.prediction == row {
                return Err(MultilabelError::DuplicateLabel {
                    input: "predictions",
                    row,
                    label,
                });
            }
            marker.prediction = row;
            counts.predictions += 1;
        }

        let mut intersection = 0;
        for &label in references {
            let (marker, counts) = batch.lookup(label, "references", row, num_classes)?;
            if marker.reference == row {
                return Err(MultilabelError::DuplicateLabel {
                    input: "references",
                    row,
                    label,
                });
            }
            marker.reference = row;
            let shared = u64::from(marker.prediction == row);
            counts.references += 1;
            counts.intersection += shared;
            intersection += shared;
        }

        let row_counts = LabelCounts {
            predictions: prediction_count,
            references: reference_count,
            intersection,
        };
        let row_difference = checked_add(
            row_counts.predictions - intersection,
            row_counts.references - intersection,
        )?;
        let union = row_counts.predictions as f64 + (row_counts.references - intersection) as f64;
        self.totals = self.totals.checked_add(row_counts)?;
        self.symmetric_difference = checked_add(self.symmetric_difference, row_difference)?;
        self.exact_matches += u64::from(row_difference == 0);
        self.jaccard_sum += ratio(intersection as f64, union);
        self.sample_f1_sum += row_counts.f1();
        Ok(())
    }

    /// Add every observation from a state with the same configured class count.
    ///
    /// The caller is responsible for supplying disjoint shards. Per-sample score
    /// sums use floating-point addition, so merge grouping can affect rounding.
    pub fn merge(&mut self, other: &Self) -> Result<(), MultilabelError> {
        if self.classes.len() != other.classes.len() {
            return Err(MultilabelError::IncompatibleClassCounts {
                expected: self.classes.len(),
                actual: other.classes.len(),
            });
        }
        self.merge_totals(other)?;
        for (left, right) in self.classes.iter_mut().zip(&other.classes) {
            left.add(*right);
        }
        Ok(())
    }

    fn merge_totals(&mut self, other: &Self) -> Result<(), MultilabelError> {
        let samples = checked_add(self.samples, other.samples)?;
        let totals = self.totals.checked_add(other.totals)?;
        let symmetric_difference =
            checked_add(self.symmetric_difference, other.symmetric_difference)?;
        // Each class counter and the exact-match count are bounded by samples.
        self.samples = samples;
        self.totals = totals;
        self.symmetric_difference = symmetric_difference;
        self.exact_matches += other.exact_matches;
        self.jaccard_sum += other.jaccard_sum;
        self.sample_f1_sum += other.sample_f1_sum;
        Ok(())
    }
}

fn sparse_rows<'a>(
    indices: &'a [usize],
    offsets: &'a [usize],
    input: &'static str,
) -> Result<impl ExactSizeIterator<Item = &'a [usize]> + Clone + Send + Sync, MultilabelError> {
    if offsets.first() != Some(&0)
        || offsets.last() != Some(&indices.len())
        || offsets.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(MultilabelError::InvalidOffsets { input });
    }
    Ok(offsets
        .windows(2)
        .map(move |pair| &indices[pair[0]..pair[1]]))
}

fn class_vector<T: Default>(num_classes: usize) -> Result<Vec<T>, MultilabelError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(num_classes)
        .map_err(MultilabelError::AllocationFailed)?;
    values.resize_with(num_classes, T::default);
    Ok(values)
}

fn checked_add(left: u64, right: u64) -> Result<u64, MultilabelError> {
    left.checked_add(right)
        .ok_or(MultilabelError::CounterOverflow)
}

fn ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator == 0.0 {
        0.0
    } else {
        numerator / denominator
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Metric {
    HammingLoss,
    JaccardSamples,
    SubsetAccuracy,
    F1Micro,
    F1Macro,
    F1Samples,
}

impl Metric {
    fn parse(name: &str) -> Result<Self, MultilabelError> {
        match name {
            "hamming_loss" => Ok(Self::HammingLoss),
            "jaccard_samples" => Ok(Self::JaccardSamples),
            "subset_accuracy" => Ok(Self::SubsetAccuracy),
            "f1_micro" => Ok(Self::F1Micro),
            "f1_macro" => Ok(Self::F1Macro),
            "f1_samples" => Ok(Self::F1Samples),
            _ => Err(MultilabelError::UnknownMetric(name.to_owned())),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::HammingLoss => "hamming_loss",
            Self::JaccardSamples => "jaccard_samples",
            Self::SubsetAccuracy => "subset_accuracy",
            Self::F1Micro => "f1_micro",
            Self::F1Macro => "f1_macro",
            Self::F1Samples => "f1_samples",
        }
    }

    fn compute(self, stats: &MultilabelStats) -> f64 {
        let samples = stats.samples as f64;
        let num_classes = stats.classes.len() as f64;
        match self {
            Self::HammingLoss => ratio(stats.symmetric_difference as f64, samples * num_classes),
            Self::JaccardSamples => ratio(stats.jaccard_sum, samples),
            Self::SubsetAccuracy => ratio(stats.exact_matches as f64, samples),
            Self::F1Micro => stats.totals.f1(),
            Self::F1Macro => {
                stats.classes.iter().map(|counts| counts.f1()).sum::<f64>() / num_classes
            }
            Self::F1Samples => ratio(stats.sample_f1_sum, samples),
        }
    }
}

/// An ordered request for unique sparse multilabel metrics.
#[derive(Debug)]
pub struct MultilabelPlan {
    metrics: Vec<Metric>,
}

impl MultilabelPlan {
    /// Parse known, unique metric names in request order.
    pub fn new(metrics: &[&str]) -> Result<Self, MultilabelError> {
        if metrics.is_empty() {
            return Err(MultilabelError::EmptyMetrics);
        }
        let mut parsed = Vec::new();
        for name in metrics {
            let metric = Metric::parse(name)?;
            if parsed.contains(&metric) {
                return Err(MultilabelError::DuplicateMetric(metric.name()));
            }
            parsed.push(metric);
        }
        Ok(Self { metrics: parsed })
    }

    /// Evaluate the requested metrics in request order.
    pub fn compute(&self, stats: &MultilabelStats) -> Vec<(&'static str, f64)> {
        self.metrics
            .iter()
            .map(|&metric| (metric.name(), metric.compute(stats)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const METRICS: [&str; 6] = [
        "hamming_loss",
        "jaccard_samples",
        "subset_accuracy",
        "f1_micro",
        "f1_macro",
        "f1_samples",
    ];

    #[test]
    fn sparse_delta_matches_dense_counts_and_recovers_after_late_errors() {
        let classes = MIN_SPARSE_CLASSES;
        let last_class = classes - 1;
        let predictions: &[&[usize]] = &[&[last_class, 3], &[], &[2]];
        let references: &[&[usize]] = &[&[3, last_class], &[last_class], &[3, 2]];
        let mut sparse = MultilabelStats::new(classes).unwrap();
        let mut dense = MultilabelStats::new(classes).unwrap();
        let update = |stats: &mut MultilabelStats, references: &[&[usize]], active| {
            stats.update_rows(
                predictions.iter().copied(),
                references.iter().copied(),
                || active,
            )
        };
        update(&mut sparse, references, 9).unwrap();
        update(&mut dense, references, classes).unwrap();
        assert_eq!(sparse, dense);

        assert!(matches!(
            update(&mut sparse, &[references[0], references[1], &[2, 2]], 9),
            Err(MultilabelError::DuplicateLabel {
                input: "references",
                row: 2,
                label: 2,
            })
        ));
        assert!(matches!(
            update(&mut sparse, &[references[0], references[1], &[classes]], 8),
            Err(MultilabelError::LabelOutOfRange {
                input: "references",
                row: 2,
                label,
                ..
            }) if label == classes
        ));
        assert_eq!(sparse, dense);

        let mut merged = sparse.clone();
        merged.merge(&dense).unwrap();
        update(&mut sparse, references, 9).unwrap();
        assert_eq!(sparse, merged);

        sparse.samples = u64::MAX - 2;
        let before = sparse.clone();
        assert!(matches!(
            update(&mut sparse, references, 9),
            Err(MultilabelError::CounterOverflow)
        ));
        assert_eq!(sparse, before);
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "actual {actual}, expected {expected}"
        );
    }

    fn assert_scores(actual: &[(&str, f64)], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for ((_, actual), expected) in actual.iter().zip(expected) {
            assert_close(*actual, *expected);
        }
    }

    fn accumulated(
        num_classes: usize,
        predictions: &[Vec<usize>],
        references: &[Vec<usize>],
    ) -> MultilabelStats {
        let mut stats = MultilabelStats::new(num_classes).unwrap();
        stats.update(predictions, references).unwrap();
        stats
    }

    #[test]
    fn computes_fixture_and_preserves_metric_order() {
        let stats = accumulated(
            3,
            &[vec![2, 0], vec![1], vec![]],
            &[vec![1, 0], vec![1], vec![]],
        );
        let plan = MultilabelPlan::new(&METRICS).unwrap();
        let scores = plan.compute(&stats);
        assert_eq!(
            scores.iter().map(|&(name, _)| name).collect::<Vec<_>>(),
            METRICS
        );
        assert_scores(
            &scores,
            &[2.0 / 9.0, 4.0 / 9.0, 2.0 / 3.0, 2.0 / 3.0, 5.0 / 9.0, 0.5],
        );

        let reordered = MultilabelPlan::new(&["f1_samples", "hamming_loss"]).unwrap();
        assert_eq!(reordered.compute(&stats), vec![scores[5], scores[0]]);
    }

    #[test]
    fn distinguishes_empty_datasets_and_empty_rows() {
        let mut stats = accumulated(4, &[], &[]);
        let plan = MultilabelPlan::new(&METRICS).unwrap();
        assert_scores(&plan.compute(&stats), &[0.0; 6]);
        stats.update(&[vec![], vec![]], &[vec![], vec![]]).unwrap();
        let before_empty_update = stats.clone();
        stats.update(&[], &[]).unwrap();
        assert_eq!(stats, before_empty_update);
        assert_scores(&plan.compute(&stats), &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn rejects_invalid_plans_and_class_counts() {
        assert!(matches!(
            MultilabelPlan::new(&[]),
            Err(MultilabelError::EmptyMetrics)
        ));
        assert!(matches!(
            MultilabelPlan::new(&["f1_macro", "accuracy"]),
            Err(MultilabelError::UnknownMetric(name)) if name == "accuracy"
        ));
        assert!(matches!(
            MultilabelPlan::new(&["f1_macro", "f1_micro", "f1_macro"]),
            Err(MultilabelError::DuplicateMetric("f1_macro"))
        ));
        assert!(matches!(
            MultilabelStats::new(0),
            Err(MultilabelError::InvalidClassCount)
        ));
        assert!(matches!(
            MultilabelStats::new(usize::MAX),
            Err(MultilabelError::AllocationFailed(_))
        ));
    }

    #[test]
    fn rejects_invalid_rows_and_incompatible_merges_atomically() {
        let mut stats = accumulated(3, &[vec![0]], &[vec![1]]);
        let original = stats.clone();
        assert!(matches!(
            stats.update(&[vec![1]], &[]),
            Err(MultilabelError::MismatchedRows {
                predictions: 1,
                references: 0
            })
        ));
        assert_eq!(stats, original);

        let valid = [vec![2, 0], vec![1]];
        let duplicate = [vec![2, 0], vec![1, 2, 1]];
        let out_of_range = [vec![2, 0], vec![1, 3]];
        for (predictions, references, input) in [
            (&valid, &duplicate, "references"),
            (&duplicate, &valid, "predictions"),
        ] {
            assert!(matches!(
                stats.update(predictions, references),
                Err(MultilabelError::DuplicateLabel { input: side, row: 1, label: 1 })
                    if side == input
            ));
            assert_eq!(stats, original);
        }
        for (predictions, references, input) in [
            (&valid, &out_of_range, "references"),
            (&out_of_range, &valid, "predictions"),
        ] {
            assert!(matches!(
                stats.update(predictions, references),
                Err(MultilabelError::LabelOutOfRange {
                    input: side, row: 1, label: 3, num_classes: 3
                }) if side == input
            ));
            assert_eq!(stats, original);
        }

        let incompatible = accumulated(2, &[vec![0]], &[vec![0]]);
        assert!(matches!(
            stats.merge(&incompatible),
            Err(MultilabelError::IncompatibleClassCounts {
                expected: 3,
                actual: 2
            })
        ));
        assert_eq!(stats, original);
        stats.update(&valid, &valid).unwrap();
        assert_eq!(stats.samples, 3);
    }

    fn repeated_row(
        predictions: Vec<usize>,
        references: Vec<usize>,
        mut copies: u64,
    ) -> MultilabelStats {
        let mut result = MultilabelStats::new(2).unwrap();
        let mut block = accumulated(2, &[predictions], &[references]);
        while copies != 0 {
            if copies & 1 == 1 {
                result.merge(&block).unwrap();
            }
            copies >>= 1;
            if copies != 0 {
                block.merge(&block.clone()).unwrap();
            }
        }
        result
    }

    #[test]
    fn rejects_each_aggregate_overflow_before_committing_updates_or_merges() {
        for (predictions, references, copies) in [
            (vec![], vec![], u64::MAX),
            (vec![0, 1], vec![0], u64::MAX / 2),
            (vec![0], vec![0, 1], u64::MAX / 2),
            (vec![0], vec![1], u64::MAX / 2),
        ] {
            let mut stats = repeated_row(predictions.clone(), references.clone(), copies);
            let before = stats.clone();
            let predictions = [predictions];
            let references = [references];
            let shard = accumulated(2, &predictions, &references);
            assert!(matches!(
                stats.merge(&shard),
                Err(MultilabelError::CounterOverflow)
            ));
            assert_eq!(stats, before);
            assert!(matches!(
                stats.update(&predictions, &references),
                Err(MultilabelError::CounterOverflow)
            ));
            assert_eq!(stats, before);
        }
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, limit: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((self.0 >> 32) as usize) % limit
        }

        fn row(&mut self, labels: impl Iterator<Item = usize>) -> Vec<usize> {
            labels.filter(|_| self.below(4) == 0).collect()
        }

        fn shuffle_rows(&mut self, rows: &mut [Vec<usize>]) {
            for labels in rows {
                for end in (1..labels.len()).rev() {
                    let other = self.below(end + 1);
                    labels.swap(end, other);
                }
            }
        }
    }

    #[test]
    fn seeded_rows_match_independent_set_differences_and_partitioned_scores() {
        let plan = MultilabelPlan::new(&METRICS).unwrap();
        for seed in 0..48 {
            let mut rng = Random(seed);
            let num_classes = 2 + rng.below(31);
            let num_rows = rng.below(50);
            let predictions: Vec<_> = (0..num_rows).map(|_| rng.row(0..num_classes - 1)).collect();
            let references: Vec<_> = (0..num_rows).map(|_| rng.row(0..num_classes - 1)).collect();
            let one_shot = accumulated(num_classes, &predictions, &references);
            let expected: Vec<_> = plan
                .compute(&one_shot)
                .into_iter()
                .map(|(_, score)| score)
                .collect();

            let difference: usize = predictions
                .iter()
                .zip(&references)
                .map(|(predicted, reference)| {
                    let predicted: HashSet<_> = predicted.iter().copied().collect();
                    let reference: HashSet<_> = reference.iter().copied().collect();
                    let difference = predicted.symmetric_difference(&reference).count();
                    assert_eq!(
                        difference,
                        predicted.len() + reference.len()
                            - 2 * predicted.intersection(&reference).count()
                    );
                    difference
                })
                .sum();
            assert_eq!(one_shot.symmetric_difference, difference as u64);
            assert_close(
                expected[0],
                ratio(difference as f64, (num_rows * num_classes) as f64),
            );

            let mut shuffled_predictions = predictions.clone();
            let mut shuffled_references = references.clone();
            rng.shuffle_rows(&mut shuffled_predictions);
            rng.shuffle_rows(&mut shuffled_references);
            let shuffled = accumulated(num_classes, &shuffled_predictions, &shuffled_references);
            assert_scores(&plan.compute(&shuffled), &expected);

            let mut streamed = MultilabelStats::new(num_classes).unwrap();
            let mut shards = Vec::new();
            let mut start = 0;
            while start < num_rows {
                let end = start + 1 + rng.below(num_rows - start);
                let predictions = &shuffled_predictions[start..end];
                let references = &shuffled_references[start..end];
                streamed.update(predictions, references).unwrap();
                shards.push(accumulated(num_classes, predictions, references));
                start = end;
            }
            assert_scores(&plan.compute(&streamed), &expected);

            let mut merged = MultilabelStats::new(num_classes).unwrap();
            for shard in shards.iter().rev() {
                merged.merge(shard).unwrap();
            }
            assert_scores(&plan.compute(&merged), &expected);
        }
    }

    #[test]
    fn seeded_identical_and_disjoint_sets_have_expected_scores() {
        let plan = MultilabelPlan::new(&METRICS).unwrap();
        for seed in 0..32 {
            let mut rng = Random(seed);
            let num_classes = 3 + rng.below(30);
            let num_rows = 2 + rng.below(30);
            let mut identical: Vec<_> =
                (1..num_rows).map(|_| rng.row(0..num_classes - 1)).collect();
            identical.push(vec![]);
            let identical_stats = accumulated(num_classes, &identical, &identical);
            let nonempty = identical.iter().filter(|row| !row.is_empty()).count();
            let sample_score = nonempty as f64 / num_rows as f64;
            let observed = identical.iter().flatten().collect::<HashSet<_>>().len();
            assert_scores(
                &plan.compute(&identical_stats),
                &[
                    0.0,
                    sample_score,
                    1.0,
                    f64::from(nonempty > 0),
                    observed as f64 / num_classes as f64,
                    sample_score,
                ],
            );

            let mut predictions: Vec<_> = (1..num_rows)
                .map(|_| rng.row((0..num_classes - 1).step_by(2)))
                .collect();
            let mut references: Vec<_> = (1..num_rows)
                .map(|_| rng.row((1..num_classes - 1).step_by(2)))
                .collect();
            predictions.push(vec![]);
            references.push(vec![]);
            let disjoint = accumulated(num_classes, &predictions, &references);
            let matching = predictions
                .iter()
                .zip(&references)
                .filter(|(predictions, references)| predictions.is_empty() && references.is_empty())
                .count();
            let active: usize = predictions.iter().chain(&references).map(Vec::len).sum();
            assert_scores(
                &plan.compute(&disjoint),
                &[
                    active as f64 / (num_rows * num_classes) as f64,
                    0.0,
                    matching as f64 / num_rows as f64,
                    0.0,
                    0.0,
                    0.0,
                ],
            );
        }
    }
}
