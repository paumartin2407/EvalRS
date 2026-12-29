//! Metric planning and computation for single-label multiclass evaluation.

use std::{error::Error, fmt};

use crate::classification_stats::{
    ClassificationStats, ClassificationStatsError, LabelSlice, match_totals,
};

#[derive(Debug)]
pub struct ClassificationPlan {
    metrics: Vec<(Metric, &'static str)>,
    selected: u16,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ClassificationPlanError {
    EmptyMetrics,
    UnknownMetric(String),
    DuplicateMetric(&'static str),
}

impl fmt::Display for ClassificationPlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMetrics => {
                formatter.write_str("at least one classification metric is required")
            }
            Self::UnknownMetric(name) => {
                write!(formatter, "unknown classification metric {name:?}")
            }
            Self::DuplicateMetric(name) => {
                write!(formatter, "duplicate classification metric {name:?}")
            }
        }
    }
}

impl Error for ClassificationPlanError {}

#[derive(Clone, Copy, Debug)]
#[repr(u8)]
enum Metric {
    Accuracy,
    PrecisionMacro,
    RecallMacro,
    F1Macro,
    BalancedAccuracy,
    Mcc,
    CohenKappa,
    PrecisionWeighted,
    RecallWeighted,
    F1Weighted,
}

impl Metric {
    const fn bit(self) -> u16 {
        1 << (self as u8)
    }
}

const METRICS: [(Metric, &str); 10] = [
    (Metric::Accuracy, "accuracy"),
    (Metric::PrecisionMacro, "precision_macro"),
    (Metric::RecallMacro, "recall_macro"),
    (Metric::F1Macro, "f1_macro"),
    (Metric::BalancedAccuracy, "balanced_accuracy"),
    (Metric::Mcc, "mcc"),
    (Metric::CohenKappa, "cohen_kappa"),
    (Metric::PrecisionWeighted, "precision_weighted"),
    (Metric::RecallWeighted, "recall_weighted"),
    (Metric::F1Weighted, "f1_weighted"),
];

const ACCURACY_METRICS: u16 = Metric::Accuracy.bit() | Metric::RecallWeighted.bit();

impl ClassificationPlan {
    /// Validate metric names and preserve their requested order.
    pub fn new(metrics: &[&str]) -> Result<Self, ClassificationPlanError> {
        if metrics.is_empty() {
            return Err(ClassificationPlanError::EmptyMetrics);
        }

        let mut plan = Self {
            metrics: Vec::with_capacity(metrics.len().min(METRICS.len())),
            selected: 0,
        };
        for &name in metrics {
            let (metric, canonical_name) = METRICS
                .iter()
                .copied()
                .find(|&(_, known_name)| name == known_name)
                .ok_or_else(|| ClassificationPlanError::UnknownMetric(name.to_owned()))?;
            if plan.selected & metric.bit() != 0 {
                return Err(ClassificationPlanError::DuplicateMetric(canonical_name));
            }
            plan.selected |= metric.bit();
            plan.metrics.push((metric, canonical_name));
        }
        Ok(plan)
    }

    /// Validate and score one batch, collecting only totals for accuracy and weighted recall.
    pub fn evaluate_labels(
        &self,
        num_classes: usize,
        predictions: LabelSlice<'_>,
        references: LabelSlice<'_>,
    ) -> Result<Vec<(&'static str, f64)>, ClassificationStatsError> {
        if self.needs_class_pass() {
            let mut stats = ClassificationStats::new(num_classes)?;
            stats.update_labels(predictions, references)?;
            return Ok(self.compute(&stats));
        }
        if num_classes == 0 {
            return Err(ClassificationStatsError::ZeroClasses);
        }
        let (total, correct) = match_totals(num_classes, predictions, references)?;
        Ok(self.scores(total, correct, ClassSums::default()))
    }

    /// Compute scores from the current counts in request order.
    pub fn compute(&self, stats: &ClassificationStats) -> Vec<(&'static str, f64)> {
        let sums = if stats.total() > 0 && self.needs_class_pass() {
            ClassSums::collect(stats, self.selected)
        } else {
            ClassSums::default()
        };
        self.scores(stats.total(), stats.correct(), sums)
    }

    fn scores(&self, total: u64, correct: u64, sums: ClassSums) -> Vec<(&'static str, f64)> {
        let total = total as f64;
        let accuracy = if self.selected & ACCURACY_METRICS != 0 {
            ratio(correct as f64, total)
        } else {
            0.0
        };

        self.metrics
            .iter()
            .map(|&(metric, name)| {
                let score = match metric {
                    Metric::Accuracy | Metric::RecallWeighted => accuracy,
                    Metric::PrecisionMacro => ratio(sums.precision, sums.observed as f64),
                    Metric::RecallMacro => ratio(sums.recall, sums.observed as f64),
                    Metric::F1Macro => ratio(sums.f1, sums.observed as f64),
                    Metric::BalancedAccuracy => ratio(sums.recall, sums.reference_supported as f64),
                    Metric::Mcc => ratio(
                        sums.covariance,
                        (sums.reference_variance * sums.prediction_variance).sqrt(),
                    ),
                    Metric::CohenKappa => ratio(sums.covariance, sums.expected_disagreement),
                    Metric::PrecisionWeighted => ratio(sums.weighted_precision, total),
                    Metric::F1Weighted => ratio(sums.weighted_f1, total),
                };
                (name, score)
            })
            .collect()
    }

    fn needs_class_pass(&self) -> bool {
        self.selected & !ACCURACY_METRICS != 0
    }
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
    fn collect(stats: &ClassificationStats, selected: u16) -> Self {
        let needs = |metric: Metric| selected & metric.bit() != 0;
        let macro_precision = needs(Metric::PrecisionMacro);
        let weighted_precision = needs(Metric::PrecisionWeighted);
        let macro_recall = needs(Metric::RecallMacro);
        let balanced_accuracy = needs(Metric::BalancedAccuracy);
        let macro_f1 = needs(Metric::F1Macro);
        let weighted_f1 = needs(Metric::F1Weighted);
        let mcc = needs(Metric::Mcc);
        let kappa = needs(Metric::CohenKappa);
        let agreement = mcc || kappa;
        let mut marginal_product = 0u128;
        let mut reference_squares = 0u128;
        let mut prediction_squares = 0u128;
        let mut sums = Self::default();

        for ((&reference, &prediction), &true_positive) in stats
            .reference_counts()
            .iter()
            .zip(stats.prediction_counts())
            .zip(stats.true_positives())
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
            let total = u128::from(stats.total());
            let total_squared = total * total;
            let observed_agreement = u128::from(stats.correct()) * total;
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

fn ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator == 0.0 {
        return 0.0;
    }
    numerator / denominator
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> ClassificationStats {
        let mut stats = ClassificationStats::new(3).unwrap();
        stats.update(&[0, 0, 2, 1], &[0, 1, 2, 2]).unwrap();
        stats
    }

    fn split_fixture() -> ClassificationStats {
        let mut first = ClassificationStats::new(3).unwrap();
        first.update(&[0, 0], &[0, 1]).unwrap();
        let mut second = ClassificationStats::new(3).unwrap();
        second.update(&[2, 1], &[2, 2]).unwrap();
        first.merge(&second).unwrap();
        first
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "expected {expected}, got {actual}",
        );
    }

    #[test]
    fn near_chance_agreement_keeps_both_signs_after_large_merges() {
        let plans = [
            ClassificationPlan::new(&["mcc"]).unwrap(),
            ClassificationPlan::new(&["cohen_kappa"]).unwrap(),
            ClassificationPlan::new(&["mcc", "cohen_kappa"]).unwrap(),
        ];
        let mut balanced = ClassificationStats::new(2).unwrap();
        balanced.update(&[0, 0, 1, 1], &[0, 1, 0, 1]).unwrap();
        for exponent in [30, 61] {
            // Make q - 1 copies of each cell, then perturb the four counts.
            let q = 1u128 << exponent;
            let mut base = ClassificationStats::new(2).unwrap();
            for _ in 0..exponent {
                let mut next = ClassificationStats::new(2).unwrap();
                next.merge(&base).unwrap();
                next.merge(&base).unwrap();
                next.merge(&balanced).unwrap();
                base = next;
            }
            for (predictions, references, expected) in [
                ([0, 0, 0, 1], [0, 1, 1, 1], 2.0 / (8 * q * q + 2) as f64),
                ([0, 1, 1, 1], [1, 0, 1, 1], -2.0 / (8 * q * q - 2) as f64),
            ] {
                let mut stats = ClassificationStats::new(2).unwrap();
                stats.merge(&base).unwrap();
                stats.update(&predictions, &references).unwrap();
                for plan in &plans {
                    for (_, actual) in plan.compute(&stats) {
                        assert_close(actual / expected, 1.0);
                    }
                }
            }
        }
    }

    #[test]
    fn computes_all_metrics_from_one_batch_and_merged_shards() {
        let names = [
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "balanced_accuracy",
            "mcc",
            "cohen_kappa",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
        ];
        let expected = [
            0.5,
            0.5,
            0.5,
            4.0 / 9.0,
            0.5,
            0.3,
            3.0 / 11.0,
            5.0 / 8.0,
            0.5,
            0.5,
        ];
        let plan = ClassificationPlan::new(&names).unwrap();
        let stats = fixture();
        let results = plan.compute(&stats);
        assert_eq!(results, plan.compute(&split_fixture()));
        for ((metric, score), (name, expected_score)) in
            results.into_iter().zip(names.into_iter().zip(expected))
        {
            assert_eq!(metric, name);
            assert_close(score, expected_score);
            assert_eq!(
                ClassificationPlan::new(&[name]).unwrap().compute(&stats),
                vec![(metric, score)]
            );
        }
    }

    #[test]
    fn preserves_reordered_subset_and_rejects_invalid_plans() {
        let plan =
            ClassificationPlan::new(&["f1_weighted", "accuracy", "precision_macro"]).unwrap();
        assert_eq!(
            plan.compute(&fixture()),
            vec![
                ("f1_weighted", 0.5),
                ("accuracy", 0.5),
                ("precision_macro", 0.5),
            ]
        );
        assert_eq!(
            ClassificationPlan::new(&[]).unwrap_err(),
            ClassificationPlanError::EmptyMetrics
        );
        assert_eq!(
            ClassificationPlan::new(&["accuracy", "not_a_metric"]).unwrap_err(),
            ClassificationPlanError::UnknownMetric("not_a_metric".to_owned())
        );
        assert_eq!(
            ClassificationPlan::new(&["recall_weighted", "accuracy", "accuracy"]).unwrap_err(),
            ClassificationPlanError::DuplicateMetric("accuracy")
        );
    }

    #[test]
    fn accuracy_and_weighted_recall_share_one_cached_ratio_without_a_class_pass() {
        let accuracy = ClassificationPlan::new(&["accuracy"]).unwrap();
        let weighted_recall = ClassificationPlan::new(&["recall_weighted"]).unwrap();
        let both = ClassificationPlan::new(&["recall_weighted", "accuracy"]).unwrap();
        assert!(!accuracy.needs_class_pass());
        assert!(!weighted_recall.needs_class_pass());
        assert!(!both.needs_class_pass());
        assert!(
            ClassificationPlan::new(&["accuracy", "recall_macro"])
                .unwrap()
                .needs_class_pass()
        );

        for (stats, expected) in [
            (ClassificationStats::new(3).unwrap(), 0.0),
            (fixture(), 0.5),
            (split_fixture(), 0.5),
        ] {
            let accuracy_result = accuracy.compute(&stats);
            let recall_result = weighted_recall.compute(&stats);
            assert_eq!(accuracy_result[0].1.to_bits(), recall_result[0].1.to_bits());
            assert_eq!(
                both.compute(&stats),
                vec![("recall_weighted", expected), ("accuracy", expected)]
            );
        }
    }

    #[test]
    fn balanced_accuracy_ignores_prediction_only_classes() {
        let mut stats = ClassificationStats::new(5).unwrap();
        stats.update(&[0, 3, 1, 0, 3], &[0, 0, 1, 1, 2]).unwrap();
        let scores = ClassificationPlan::new(&["recall_macro", "balanced_accuracy"])
            .unwrap()
            .compute(&stats);
        assert_close(scores[0].1, 1.0 / 4.0);
        assert_close(scores[1].1, 1.0 / 3.0);
    }

    #[test]
    fn returns_zero_for_empty_input_and_undefined_scores() {
        let names = METRICS.map(|(_, name)| name);
        let mut stats = ClassificationStats::new(3).unwrap();
        assert_eq!(
            ClassificationPlan::new(&names).unwrap().compute(&stats),
            names.map(|name| (name, 0.0))
        );

        let agreement = ClassificationPlan::new(&["mcc", "cohen_kappa"]).unwrap();
        for (predictions, references) in [
            ([1, 1, 1], [1, 1, 1]),
            ([1, 1, 1], [0, 0, 0]),
            ([1, 1, 1], [0, 1, 2]),
            ([0, 1, 2], [1, 1, 1]),
        ] {
            stats = ClassificationStats::new(3).unwrap();
            stats.update(&predictions, &references).unwrap();
            assert_eq!(
                agreement.compute(&stats),
                vec![("mcc", 0.0), ("cohen_kappa", 0.0)]
            );
        }
    }

    #[test]
    fn preserves_defined_agreement_for_a_rare_class_at_large_totals() {
        let agreement = ClassificationPlan::new(&["mcc", "cohen_kappa"]).unwrap();
        let mut majority = ClassificationStats::new(2).unwrap();
        majority.update(&[0], &[0]).unwrap();
        for _ in 0..63 {
            let mut doubled = ClassificationStats::new(2).unwrap();
            doubled.merge(&majority).unwrap();
            doubled.merge(&majority).unwrap();
            majority = doubled;
        }

        let mut perfect = ClassificationStats::new(2).unwrap();
        perfect.merge(&majority).unwrap();
        perfect.update(&[1], &[1]).unwrap();
        assert_eq!(
            agreement.compute(&perfect),
            vec![("mcc", 1.0), ("cohen_kappa", 1.0)]
        );

        majority.update(&[0, 1], &[1, 0]).unwrap();
        let expected = -1.0 / (majority.total() - 1) as f64;
        for (_, score) in agreement.compute(&majority) {
            assert_close(score / expected, 1.0);
        }
    }
}
