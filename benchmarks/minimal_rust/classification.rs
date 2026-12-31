//! Trusted single-label slices and canonical sparse multilabel rows.

use std::{cmp::Ordering, collections::HashMap};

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

    fn scores(&self, values: &[f64]) -> Scores {
        self.ordered
            .iter()
            .map(|&(index, name)| (name, values[index]))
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

#[derive(Clone, Copy, Default)]
struct ClassCounts {
    prediction: usize,
    reference: usize,
    true_positive: usize,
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
        macro_rules! with_predictions {
            ($predictions:expr) => {
                match references {
                    LabelSlice::I32(references) => self.score(classes, $predictions, references),
                    LabelSlice::I64(references) => self.score(classes, $predictions, references),
                    LabelSlice::Usize(references) => self.score(classes, $predictions, references),
                }
            };
        }
        match predictions {
            LabelSlice::I32(predictions) => with_predictions!(predictions),
            LabelSlice::I64(predictions) => with_predictions!(predictions),
            LabelSlice::Usize(predictions) => with_predictions!(predictions),
        }
    }

    fn score<P: Label, R: Label>(
        &self,
        classes: usize,
        predictions: &[P],
        references: &[R],
    ) -> Scores {
        let selected = self.0.mask;
        let need = |metrics| selected & metrics != 0;
        let mut scores = [0.0; SINGLE_NAMES.len()];
        let samples = references.len();
        if samples == 0 {
            return self.0.scores(&scores);
        }

        let pairs = predictions.iter().zip(references);
        if selected & !MATCH == 0 {
            let correct: usize = pairs
                .map(|(&prediction, &reference)| {
                    usize::from(prediction.index() == reference.index())
                })
                .sum();
            scores[0] = ratio(correct as f64, samples as f64);
            scores[1] = scores[0];
            return self.0.scores(&scores);
        }

        let precision = need(MACRO_PRECISION | WEIGHTED_PRECISION);
        let recall = need(MACRO_RECALL | BALANCED_ACCURACY);
        let f1 = need(MACRO_F1 | WEIGHTED_F1);
        let macro_average = need(MACRO_PRECISION | MACRO_RECALL | MACRO_F1);
        let agreement = need(MCC | KAPPA);
        let mut correct = 0usize;
        let mut counts = vec![ClassCounts::default(); classes];
        for (&prediction, &reference) in pairs {
            let (prediction, reference) = (prediction.index(), reference.index());
            counts[reference].reference += 1;
            if selected & !(BALANCED_ACCURACY | MATCH) != 0 {
                counts[prediction].prediction += 1;
            }
            if prediction == reference {
                if precision || recall || f1 {
                    counts[reference].true_positive += 1;
                }
                if agreement || need(MATCH) {
                    correct += 1;
                }
            }
        }

        let mut observed = 0;
        let mut supported = 0;
        let mut dot = 0u128;
        let mut prediction_squares = 0u128;
        let mut reference_squares = 0u128;
        for ClassCounts {
            prediction,
            reference,
            true_positive,
        } in counts
        {
            if prediction == 0 && reference == 0 {
                continue;
            }
            if macro_average {
                observed += 1;
            }
            if need(BALANCED_ACCURACY) {
                supported += usize::from(reference != 0);
            }
            if precision {
                let value = ratio(true_positive as f64, prediction as f64);
                if need(MACRO_PRECISION) {
                    scores[2] += value;
                }
                if need(WEIGHTED_PRECISION) {
                    scores[6] += value * reference as f64;
                }
            }
            if recall {
                // Both recall averages have the same numerator.
                scores[3] += ratio(true_positive as f64, reference as f64);
            }
            if f1 {
                let value = ratio(2.0 * true_positive as f64, (prediction + reference) as f64);
                if need(MACRO_F1) {
                    scores[4] += value;
                }
                if need(WEIGHTED_F1) {
                    scores[7] += value * reference as f64;
                }
            }
            if agreement {
                dot += (prediction as u128) * (reference as u128);
            }
            if need(MCC) {
                prediction_squares += (prediction as u128) * (prediction as u128);
                reference_squares += (reference as u128) * (reference as u128);
            }
        }

        if need(MATCH) {
            scores[0] = ratio(correct as f64, samples as f64);
            scores[1] = scores[0];
        }
        if need(BALANCED_ACCURACY) {
            scores[5] = ratio(scores[3], supported as f64);
        }
        if need(MACRO_PRECISION) {
            scores[2] = ratio(scores[2], observed as f64);
        }
        if need(MACRO_RECALL) {
            scores[3] = ratio(scores[3], observed as f64);
        }
        if need(MACRO_F1) {
            scores[4] = ratio(scores[4], observed as f64);
        }
        if need(WEIGHTED_PRECISION) {
            scores[6] /= samples as f64;
        }
        if need(WEIGHTED_F1) {
            scores[7] /= samples as f64;
        }
        if agreement {
            let squared = (samples as u128) * (samples as u128);
            let observed_agreement = (correct as u128) * (samples as u128);
            let magnitude = observed_agreement.abs_diff(dot) as f64;
            let numerator = if observed_agreement >= dot {
                magnitude
            } else {
                -magnitude
            };
            if need(MCC) {
                let variance_product = ((squared - prediction_squares) as f64)
                    * ((squared - reference_squares) as f64);
                scores[8] = ratio(numerator, variance_product.sqrt());
            }
            if need(KAPPA) {
                scores[9] = ratio(numerator, (squared - dot) as f64);
            }
        }
        self.0.scores(&scores)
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

pub struct SparseMultilabelPlan(Selection);

#[derive(Clone, Copy, Default)]
struct SparseCounts {
    support: usize,
    intersection: usize,
}

impl SparseCounts {
    fn add(&mut self, shared: bool) {
        self.support += 1 + usize::from(shared);
        self.intersection += usize::from(shared);
    }

    fn f1(self) -> f64 {
        ratio(2.0 * self.intersection as f64, self.support as f64)
    }
}

impl SparseMultilabelPlan {
    pub fn new(names: &[&str]) -> Self {
        Self(Selection::new(names, SPARSE_NAMES))
    }

    /// Each row must have sorted, unique labels and valid class IDs.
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
        let samples = rows.len();
        let mask = self.0.mask;
        let mut scores = [0.0; SPARSE_NAMES.len()];

        if samples == 0 {
            return self.0.scores(&scores);
        }
        if mask == SUBSET {
            let matches = rows
                .filter(|(prediction, reference)| prediction == reference)
                .count();
            scores[2] = ratio(matches as f64, samples as f64);
        } else if mask & SPARSE_MACRO_F1 == 0 {
            scores = row_scores(rows, classes, mask, |_, _| {});
        } else if prediction_indices.len() + reference_indices.len() < classes / 8 {
            let mut counts = HashMap::<usize, SparseCounts>::new();
            scores = row_scores(rows, classes, mask, |label, shared| {
                counts.entry(label).or_default().add(shared);
            });
            scores[4] = counts.into_values().map(SparseCounts::f1).sum::<f64>() / classes as f64;
        } else {
            let mut counts = vec![SparseCounts::default(); classes];
            scores = row_scores(rows, classes, mask, |label, shared| {
                counts[label].add(shared)
            });
            scores[4] = counts.into_iter().map(SparseCounts::f1).sum::<f64>() / classes as f64;
        }

        self.0.scores(&scores)
    }
}

fn row_scores<'a>(
    rows: impl ExactSizeIterator<Item = (&'a [usize], &'a [usize])>,
    classes: usize,
    mask: u16,
    mut count: impl FnMut(usize, bool),
) -> [f64; SPARSE_NAMES.len()] {
    let samples = rows.len() as f64;
    let global_overlap = mask & (HAMMING | MICRO_F1) != 0;
    let mut total_support = 0;
    let mut total_shared = 0;
    let mut exact_matches = 0;
    let mut jaccard_sum = 0.0;
    let mut sample_f1_sum = 0.0;
    for (prediction, reference) in rows {
        let shared = intersect(prediction, reference, &mut count);
        let support = prediction.len() + reference.len();
        if global_overlap {
            total_shared += shared;
            total_support += support;
        }
        if mask & SUBSET != 0 {
            exact_matches += usize::from(support == 2 * shared);
        }
        if mask & JACCARD != 0 {
            jaccard_sum += ratio(shared as f64, (support - shared) as f64);
        }
        if mask & SAMPLE_F1 != 0 {
            sample_f1_sum += ratio(2.0 * shared as f64, support as f64);
        }
    }
    let mut result = [0.0; SPARSE_NAMES.len()];
    if mask & HAMMING != 0 {
        result[0] = ratio(
            (total_support - 2 * total_shared) as f64,
            samples * classes as f64,
        );
    }
    if mask & JACCARD != 0 {
        result[1] = ratio(jaccard_sum, samples);
    }
    if mask & SUBSET != 0 {
        result[2] = ratio(exact_matches as f64, samples);
    }
    if mask & MICRO_F1 != 0 {
        result[3] = ratio(2.0 * total_shared as f64, total_support as f64);
    }
    if mask & SAMPLE_F1 != 0 {
        result[5] = ratio(sample_f1_sum, samples);
    }
    result
}

fn intersect(
    mut predictions: &[usize],
    mut references: &[usize],
    count: &mut impl FnMut(usize, bool),
) -> usize {
    let mut shared = 0;
    while let ([prediction, next_predictions @ ..], [reference, next_references @ ..]) =
        (predictions, references)
    {
        match prediction.cmp(reference) {
            Ordering::Less => {
                count(*prediction, false);
                predictions = next_predictions;
            }
            Ordering::Greater => {
                count(*reference, false);
                references = next_references;
            }
            Ordering::Equal => {
                count(*prediction, true);
                shared += 1;
                predictions = next_predictions;
                references = next_references;
            }
        }
    }
    for &label in predictions.iter().chain(references) {
        count(label, false);
    }
    shared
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
