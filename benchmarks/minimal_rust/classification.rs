//! Trusted single-label slices and canonical sparse multilabel rows.

use std::collections::HashMap;

use evalrs_core::classification_stats::LabelSlice;

type Scores = Vec<(&'static str, f64)>;

fn ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator == 0.0 {
        0.0
    } else {
        numerator / denominator
    }
}

struct Selection {
    ordered: Vec<(usize, &'static str)>,
    mask: u16,
}

impl Selection {
    fn new(names: &[&str], known: &[&'static str]) -> Self {
        let ordered: Vec<_> = names
            .iter()
            .map(|&name| {
                known
                    .iter()
                    .copied()
                    .enumerate()
                    .find(|&(_, metric)| metric == name)
                    .unwrap_or_else(|| panic!("unknown classification metric {name}"))
            })
            .collect();
        let mask = ordered
            .iter()
            .fold(0, |mask, (index, _)| mask | (1 << index));
        Self { ordered, mask }
    }

    fn scores(&self, score: impl Fn(usize) -> f64) -> Scores {
        self.ordered
            .iter()
            .map(|&(index, name)| (name, score(index)))
            .collect()
    }
}

const SINGLE_NAMES: &[&str] = &[
    "accuracy",
    "recall_weighted",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "balanced_accuracy",
    "precision_weighted",
    "f1_weighted",
    "mcc",
    "cohen_kappa",
];
const MATCH: u16 = (1 << 0) | (1 << 1);
const MACRO_PRECISION: u16 = 1 << 2;
const MACRO_RECALL: u16 = 1 << 3;
const MACRO_F1: u16 = 1 << 4;
const BALANCED_ACCURACY: u16 = 1 << 5;
const WEIGHTED_PRECISION: u16 = 1 << 6;
const WEIGHTED_F1: u16 = 1 << 7;
const MCC: u16 = 1 << 8;
const KAPPA: u16 = 1 << 9;

pub struct SingleLabelPlan(Selection);

trait Label: Copy {
    fn index(self) -> usize;
}

impl Label for i32 {
    fn index(self) -> usize {
        self as usize
    }
}

impl Label for i64 {
    fn index(self) -> usize {
        self as usize
    }
}

impl Label for usize {
    fn index(self) -> usize {
        self
    }
}

// The one-shot class pass uses the same three u64 arrays as the core.
struct ClassCounts {
    references: Vec<u64>,
    predictions: Vec<u64>,
    true_positives: Vec<u64>,
    correct: u64,
    total: u64,
}

impl ClassCounts {
    fn new(classes: usize, total: usize) -> Self {
        Self {
            references: vec![0; classes],
            predictions: vec![0; classes],
            true_positives: vec![0; classes],
            correct: 0,
            total: total as u64,
        }
    }

    fn count<P: Label, R: Label>(&mut self, predictions: &[P], references: &[R]) {
        for (&prediction, &reference) in predictions.iter().zip(references) {
            let prediction = prediction.index();
            let reference = reference.index();
            self.predictions[prediction] += 1;
            self.references[reference] += 1;
            if prediction == reference {
                self.true_positives[reference] += 1;
                self.correct += 1;
            }
        }
    }
}

impl SingleLabelPlan {
    pub fn new(names: &[&str]) -> Self {
        Self(Selection::new(names, SINGLE_NAMES))
    }

    pub fn evaluate(
        &self,
        classes: usize,
        predictions: LabelSlice<'_>,
        references: LabelSlice<'_>,
    ) -> Scores {
        let total = match predictions {
            LabelSlice::Usize(values) => values.len(),
            LabelSlice::I32(values) => values.len(),
            LabelSlice::I64(values) => values.len(),
        };
        if self.0.mask & !MATCH == 0 {
            let correct = match_totals(predictions, references);
            return self.scores(total as u64, correct, ClassSums::default());
        }

        let mut counts = ClassCounts::new(classes, total);
        fn count_references<P: Label>(
            counts: &mut ClassCounts,
            predictions: &[P],
            references: LabelSlice<'_>,
        ) {
            match references {
                LabelSlice::Usize(references) => counts.count(predictions, references),
                LabelSlice::I32(references) => counts.count(predictions, references),
                LabelSlice::I64(references) => counts.count(predictions, references),
            }
        }
        match predictions {
            LabelSlice::Usize(predictions) => {
                count_references(&mut counts, predictions, references)
            }
            LabelSlice::I32(predictions) => count_references(&mut counts, predictions, references),
            LabelSlice::I64(predictions) => count_references(&mut counts, predictions, references),
        }
        self.scores(
            counts.total,
            counts.correct,
            ClassSums::collect(&counts, self.0.mask),
        )
    }

    fn scores(&self, total: u64, correct: u64, sums: ClassSums) -> Scores {
        let total = total as f64;
        let accuracy = if self.0.mask & MATCH != 0 {
            ratio(correct as f64, total)
        } else {
            0.0
        };
        self.0.scores(|metric| match 1 << metric {
            bit if bit & MATCH != 0 => accuracy,
            MACRO_PRECISION => ratio(sums.precision, sums.observed as f64),
            MACRO_RECALL => ratio(sums.recall, sums.observed as f64),
            MACRO_F1 => ratio(sums.f1, sums.observed as f64),
            BALANCED_ACCURACY => ratio(sums.recall, sums.reference_supported as f64),
            WEIGHTED_PRECISION => ratio(sums.weighted_precision, total),
            WEIGHTED_F1 => ratio(sums.weighted_f1, total),
            MCC => ratio(
                sums.covariance,
                (sums.reference_variance * sums.prediction_variance).sqrt(),
            ),
            KAPPA => ratio(sums.covariance, sums.expected_disagreement),
            _ => unreachable!("trusted metric selection"),
        })
    }
}

fn match_totals(predictions: LabelSlice<'_>, references: LabelSlice<'_>) -> u64 {
    use LabelSlice::{I32, I64, Usize};
    match (predictions, references) {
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
    }
}

fn count_matches<L: Copy, R: Copy>(left: &[L], right: &[R], equal: impl Fn(L, R) -> bool) -> u64 {
    left.iter()
        .zip(right)
        .map(|(&left, &right)| u64::from(equal(left, right)))
        .sum()
}

#[derive(Default)]
struct ClassSums {
    observed: usize,
    reference_supported: usize,
    precision: f64,
    recall: f64,
    f1: f64,
    weighted_precision: f64,
    weighted_f1: f64,
    covariance: f64,
    reference_variance: f64,
    prediction_variance: f64,
    expected_disagreement: f64,
}

impl ClassSums {
    fn collect(stats: &ClassCounts, selected: u16) -> Self {
        let needs = |metric| selected & metric != 0;
        let macro_precision = needs(MACRO_PRECISION);
        let weighted_precision = needs(WEIGHTED_PRECISION);
        let macro_recall = needs(MACRO_RECALL);
        let balanced_accuracy = needs(BALANCED_ACCURACY);
        let macro_f1 = needs(MACRO_F1);
        let weighted_f1 = needs(WEIGHTED_F1);
        let mcc = needs(MCC);
        let kappa = needs(KAPPA);
        let agreement = mcc || kappa;
        let mut marginal_product = 0u128;
        let mut reference_squares = 0u128;
        let mut prediction_squares = 0u128;
        let mut sums = Self::default();

        for ((&reference, &prediction), &true_positive) in stats
            .references
            .iter()
            .zip(&stats.predictions)
            .zip(&stats.true_positives)
        {
            if reference == 0 && prediction == 0 {
                continue;
            }
            sums.observed += 1;
            sums.reference_supported += usize::from(reference > 0);

            let reference_count = reference as f64;
            let prediction_count = prediction as f64;
            let true_positive_count = true_positive as f64;
            if macro_precision || weighted_precision {
                let precision = ratio(true_positive_count, prediction_count);
                if macro_precision {
                    sums.precision += precision;
                }
                if weighted_precision {
                    sums.weighted_precision += reference_count * precision;
                }
            }
            if macro_recall || balanced_accuracy {
                sums.recall += ratio(true_positive_count, reference_count);
            }
            if macro_f1 || weighted_f1 {
                let f1 = ratio(
                    2.0 * true_positive_count,
                    prediction_count + reference_count,
                );
                if macro_f1 {
                    sums.f1 += f1;
                }
                if weighted_f1 {
                    sums.weighted_f1 += reference_count * f1;
                }
            }

            if agreement {
                marginal_product += u128::from(reference) * u128::from(prediction);
            }
            if mcc {
                reference_squares += u128::from(reference) * u128::from(reference);
                prediction_squares += u128::from(prediction) * u128::from(prediction);
            }
        }

        if agreement {
            // Both margins sum to n. Each marginal sum of squares and the
            // sum of cross-products are at most n², which fits in u128.
            let total = u128::from(stats.total);
            let total_squared = total * total;
            let observed_agreement = u128::from(stats.correct) * total;
            let magnitude = observed_agreement.abs_diff(marginal_product) as f64;
            sums.covariance = if observed_agreement < marginal_product {
                -magnitude
            } else {
                magnitude
            };
            if mcc {
                // Convert separately so their product need not fit in u128.
                sums.reference_variance = (total_squared - reference_squares) as f64;
                sums.prediction_variance = (total_squared - prediction_squares) as f64;
            }
            if kappa {
                sums.expected_disagreement = (total_squared - marginal_product) as f64;
            }
        }
        sums
    }
}

const SPARSE_NAMES: &[&str] = &[
    "hamming_loss",
    "jaccard_samples",
    "subset_accuracy",
    "f1_micro",
    "f1_macro",
    "f1_samples",
];
const HAMMING: u16 = 1 << 0;
const JACCARD: u16 = 1 << 1;
const SUBSET: u16 = 1 << 2;
const MICRO_F1: u16 = 1 << 3;
const SPARSE_MACRO_F1: u16 = 1 << 4;
const SAMPLE_F1: u16 = 1 << 5;

// Match the production dense/hash dispatch for a prepared one-shot batch.
const MIN_SPARSE_CLASSES: usize = 16_384;
const SPARSE_ENTRY_DIVISOR: usize = 32;

pub struct SparseMultilabelPlan(Selection);

#[derive(Clone, Copy, Default)]
struct LabelCounts {
    predictions: u64,
    references: u64,
    intersection: u64,
}

impl LabelCounts {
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

trait ClassCounter: Clone + Default {
    fn prediction(&mut self);
    fn reference(&mut self, shared: u64);
    fn f1(&self) -> f64;
}

impl ClassCounter for LabelCounts {
    fn prediction(&mut self) {
        self.predictions += 1;
    }

    fn reference(&mut self, shared: u64) {
        self.references += 1;
        self.intersection += shared;
    }

    fn f1(&self) -> f64 {
        (*self).f1()
    }
}

// Plans without macro F1 still need row markers, but no per-class counters.
impl ClassCounter for () {
    fn prediction(&mut self) {}
    fn reference(&mut self, _: u64) {}
    fn f1(&self) -> f64 {
        0.0
    }
}

#[derive(Clone, Copy)]
struct RowMarker(usize);

impl Default for RowMarker {
    fn default() -> Self {
        Self(usize::MAX)
    }
}

trait BatchClasses {
    type Counter: ClassCounter;

    fn lookup(&mut self, label: usize) -> (&mut RowMarker, &mut Self::Counter);
    fn macro_sum(&self) -> f64;
}

struct DenseBatch<C> {
    markers: Vec<RowMarker>,
    counts: Vec<C>,
}

impl<C: ClassCounter> DenseBatch<C> {
    fn new(classes: usize) -> Self {
        Self {
            markers: vec![RowMarker::default(); classes],
            counts: vec![C::default(); classes],
        }
    }
}

impl<C: ClassCounter> BatchClasses for DenseBatch<C> {
    type Counter = C;

    fn lookup(&mut self, label: usize) -> (&mut RowMarker, &mut C) {
        (&mut self.markers[label], &mut self.counts[label])
    }

    fn macro_sum(&self) -> f64 {
        self.counts.iter().map(C::f1).sum()
    }
}

impl<C: ClassCounter> BatchClasses for HashMap<usize, (RowMarker, C)> {
    type Counter = C;

    fn lookup(&mut self, label: usize) -> (&mut RowMarker, &mut C) {
        let (marker, counts) = self.entry(label).or_default();
        (marker, counts)
    }

    fn macro_sum(&self) -> f64 {
        // Unvisited classes contribute zero. A one-shot call does not need
        // production's dense destination for committing the sparse delta.
        self.values().map(|(_, counts)| counts.f1()).sum()
    }
}

#[derive(Default)]
struct RowTotals {
    counts: LabelCounts,
    exact_matches: u64,
    symmetric_difference: u64,
    jaccard_sum: f64,
    sample_f1_sum: f64,
}

impl SparseMultilabelPlan {
    pub fn new(names: &[&str]) -> Self {
        Self(Selection::new(names, SPARSE_NAMES))
    }

    /// The prepared benchmark rows have sorted, unique labels and valid class IDs.
    pub fn evaluate(
        &self,
        classes: usize,
        prediction_indices: &[usize],
        prediction_offsets: &[usize],
        reference_indices: &[usize],
        reference_offsets: &[usize],
    ) -> Scores {
        let rows = prediction_offsets
            .windows(2)
            .zip(reference_offsets.windows(2))
            .map(|(prediction, reference)| {
                (
                    &prediction_indices[prediction[0]..prediction[1]],
                    &reference_indices[reference[0]..reference[1]],
                )
            });
        let mask = self.0.mask;
        let samples = rows.len();
        if samples == 0 {
            return self.0.scores(|_| 0.0);
        }
        if mask == SUBSET {
            let matches = rows
                .filter(|(prediction, reference)| prediction == reference)
                .count();
            return self.0.scores(|_| ratio(matches as f64, samples as f64));
        }

        let entries = prediction_indices.len() + reference_indices.len();
        let sparse = classes >= MIN_SPARSE_CLASSES && entries <= classes / SPARSE_ENTRY_DIVISOR;
        match (sparse, mask & SPARSE_MACRO_F1 != 0) {
            (false, true) => {
                self.score_rows(classes, rows, DenseBatch::<LabelCounts>::new(classes))
            }
            (false, false) => self.score_rows(classes, rows, DenseBatch::<()>::new(classes)),
            (true, true) => self.score_rows(classes, rows, HashMap::<_, (_, LabelCounts)>::new()),
            (true, false) => self.score_rows(classes, rows, HashMap::<_, (_, ())>::new()),
        }
    }

    fn score_rows<'a>(
        &self,
        classes: usize,
        rows: impl ExactSizeIterator<Item = (&'a [usize], &'a [usize])>,
        mut batch: impl BatchClasses,
    ) -> Scores {
        let mask = self.0.mask;
        let samples = rows.len() as f64;
        let classes = classes as f64;
        let mut totals = RowTotals::default();
        for (row, (predictions, references)) in rows.enumerate() {
            for &label in predictions {
                let (marker, counts) = batch.lookup(label);
                marker.0 = row;
                counts.prediction();
            }
            let mut intersection = 0;
            for &label in references {
                let (marker, counts) = batch.lookup(label);
                let shared = u64::from(marker.0 == row);
                counts.reference(shared);
                intersection += shared;
            }

            let counts = LabelCounts {
                predictions: predictions.len() as u64,
                references: references.len() as u64,
                intersection,
            };
            if mask & MICRO_F1 != 0 {
                totals.counts.add(counts);
            }
            if mask & (HAMMING | SUBSET) != 0 {
                let difference =
                    (counts.predictions - intersection) + (counts.references - intersection);
                if mask & HAMMING != 0 {
                    totals.symmetric_difference += difference;
                }
                if mask & SUBSET != 0 {
                    totals.exact_matches += u64::from(difference == 0);
                }
            }
            if mask & JACCARD != 0 {
                let union = counts.predictions as f64 + (counts.references - intersection) as f64;
                totals.jaccard_sum += ratio(intersection as f64, union);
            }
            if mask & SAMPLE_F1 != 0 {
                totals.sample_f1_sum += counts.f1();
            }
        }
        self.0.scores(|metric| match 1 << metric {
            HAMMING => ratio(totals.symmetric_difference as f64, samples * classes),
            JACCARD => ratio(totals.jaccard_sum, samples),
            SUBSET => ratio(totals.exact_matches as f64, samples),
            MICRO_F1 => totals.counts.f1(),
            SPARSE_MACRO_F1 => batch.macro_sum() / classes,
            SAMPLE_F1 => ratio(totals.sample_f1_sum, samples),
            _ => unreachable!("trusted metric selection"),
        })
    }
}

#[cfg(test)]
mod tests {
    use evalrs_core::{
        classification::ClassificationPlan,
        multilabel::{MultilabelPlan, MultilabelStats},
    };

    use super::*;

    fn assert_scores(actual: Scores, expected: Scores) {
        assert_eq!(actual.len(), expected.len());
        for ((metric, value), (reference_metric, reference)) in actual.into_iter().zip(expected) {
            assert_eq!(metric, reference_metric);
            assert!(
                (value - reference).abs() <= 1e-12,
                "{metric}: {value} vs {reference}"
            );
        }
    }

    #[test]
    fn single_metrics_and_fusion_preserve_averages_and_undefined_scores() {
        for (pred, reference) in [
            (&[0i32, 1, 0, 3, 3][..], &[0i64, 0, 1, 1, 2][..]),
            (&[1, 1][..], &[1, 1][..]),
            (&[][..], &[][..]),
        ] {
            let pred = LabelSlice::I32(pred);
            let reference = LabelSlice::I64(reference);
            for requested in
                std::iter::once(SINGLE_NAMES).chain(SINGLE_NAMES.iter().map(std::slice::from_ref))
            {
                let expected = ClassificationPlan::new(requested)
                    .unwrap()
                    .evaluate_labels(6, pred, reference)
                    .unwrap();
                assert_scores(
                    SingleLabelPlan::new(requested).evaluate(6, pred, reference),
                    expected,
                );
            }
        }
    }

    #[test]
    fn match_only_agrees_across_all_width_pairs_and_request_orders() {
        let predictions = [0, 3, 5, 1, 0, 6, 3];
        let references = [6, 3, 3, 1, 0, 2, 0];
        let p32 = predictions.map(|value| value as i32);
        let y32 = references.map(|value| value as i32);
        let p64 = predictions.map(|value| value as i64);
        let y64 = references.map(|value| value as i64);
        for p in [
            LabelSlice::Usize(&predictions),
            LabelSlice::I32(&p32),
            LabelSlice::I64(&p64),
        ] {
            for y in [
                LabelSlice::Usize(&references),
                LabelSlice::I32(&y32),
                LabelSlice::I64(&y64),
            ] {
                for request in [
                    &["accuracy"][..],
                    &["recall_weighted"][..],
                    &["recall_weighted", "accuracy"][..],
                ] {
                    let expected = ClassificationPlan::new(request)
                        .unwrap()
                        .evaluate_labels(7, p, y)
                        .unwrap();
                    assert_scores(SingleLabelPlan::new(request).evaluate(7, p, y), expected);
                }
            }
        }
    }

    #[test]
    fn sparse_metrics_cover_empty_rows_and_untouched_classes_in_both_paths() {
        let pred = [1, 4, 1, 2, 4];
        let reference = [1, 3, 2, 4];
        let pred_offsets = [0, 0, 2, 4, 5];
        let reference_offsets = [0, 0, 2, 3, 4];
        for classes in [8, 200_000] {
            let mut stats = MultilabelStats::new(classes).unwrap();
            stats
                .update_sparse(&pred, &pred_offsets, &reference, &reference_offsets)
                .unwrap();
            for requested in
                std::iter::once(SPARSE_NAMES).chain(SPARSE_NAMES.iter().map(std::slice::from_ref))
            {
                let expected = MultilabelPlan::new(requested).unwrap().compute(&stats);
                assert_scores(
                    SparseMultilabelPlan::new(requested).evaluate(
                        classes,
                        &pred,
                        &pred_offsets,
                        &reference,
                        &reference_offsets,
                    ),
                    expected,
                );
            }
        }
    }
}
