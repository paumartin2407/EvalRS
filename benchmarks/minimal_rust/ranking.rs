//! Trusted exact binary ranking over prepared typed slices.

use std::cmp::Reverse;

use evalrs_core::{classification_stats::LabelSlice, float_input::FloatSlice};

#[derive(Clone, Copy)]
enum Metric {
    RocAuc,
    AveragePrecision,
}

impl Metric {
    fn name(self) -> &'static str {
        match self {
            Self::RocAuc => "roc_auc",
            Self::AveragePrecision => "average_precision",
        }
    }
}

pub struct Plan {
    metrics: Vec<Metric>,
    roc_auc: bool,
    average_precision: bool,
}

impl Plan {
    pub fn new(names: &[&str]) -> Self {
        let mut plan = Self {
            metrics: Vec::with_capacity(names.len().min(2)),
            roc_auc: false,
            average_precision: false,
        };
        for &name in names {
            let (metric, selected) = match name {
                "roc_auc" => (Metric::RocAuc, &mut plan.roc_auc),
                "average_precision" => (Metric::AveragePrecision, &mut plan.average_precision),
                _ => panic!("unrecognized ranking metric {name}"),
            };
            *selected = true;
            plan.metrics.push(metric);
        }
        plan
    }

    pub fn evaluate(
        &self,
        scores: FloatSlice<'_>,
        references: LabelSlice<'_>,
    ) -> Vec<(&'static str, f64)> {
        let (mut records, positives) = match scores {
            FloatSlice::F32(scores) => pack(scores, references),
            FloatSlice::F64(scores) => pack(scores, references),
        };
        let length = scores.len() as u64;
        let (auc, ap) = if length == 0 {
            (f64::NAN, f64::NAN)
        } else if positives == 0 || positives == length {
            (f64::NAN, f64::from(positives != 0))
        } else {
            reduce(
                &mut records,
                positives,
                self.roc_auc,
                self.average_precision,
            )
        };
        self.metrics
            .iter()
            .map(|&metric| {
                let score = match metric {
                    Metric::RocAuc => auc,
                    Metric::AveragePrecision => ap,
                };
                (metric.name(), score)
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct Observation {
    key: u64,
    positive: bool,
}

fn pack<S: Copy + Into<f64>>(scores: &[S], references: LabelSlice<'_>) -> (Vec<Observation>, u64) {
    match references {
        LabelSlice::Usize(labels) => observations(scores, labels),
        LabelSlice::I32(labels) => observations(scores, labels),
        LabelSlice::I64(labels) => observations(scores, labels),
    }
}

fn observations<S, L>(scores: &[S], labels: &[L]) -> (Vec<Observation>, u64)
where
    S: Copy + Into<f64>,
    L: Copy + From<u8> + PartialEq,
{
    // A single class needs only its positive fraction. For mixed input this
    // probe stops at the first differing label and packing runs once.
    match labels {
        [first, rest @ ..] if rest.iter().all(|label| label == first) => {
            let positives = u64::from(*first == L::from(1u8)) * labels.len() as u64;
            return (Vec::new(), positives);
        }
        _ => {}
    }

    let mut records = Vec::with_capacity(scores.len());
    let mut positives = 0;
    for (&score, &label) in scores.iter().zip(labels) {
        let positive = label == L::from(1u8);
        records.push(Observation {
            key: ascending_key(score.into()),
            positive,
        });
        positives += u64::from(positive);
    }
    (records, positives)
}

fn ascending_key(score: f64) -> u64 {
    const SIGN: u64 = 1 << 63;
    // Signed zeros compare equal and must enter the same threshold.
    let bits = if score == 0.0 { 0 } else { score.to_bits() };
    if bits & SIGN == 0 { bits ^ SIGN } else { !bits }
}

fn reduce(
    records: &mut [Observation],
    positives: u64,
    roc_auc: bool,
    average_precision: bool,
) -> (f64, f64) {
    let negatives = records.len() as u64 - positives;
    records.sort_unstable_by_key(|row| Reverse(row.key));
    let mut positives_seen = 0u64;
    let mut negatives_seen = 0u64;
    let mut doubled_pairs = 0u128;
    let mut precision_sum = 0.0;
    for group in records.chunk_by(|left, right| left.key == right.key) {
        let group_positives = group.iter().map(|row| u64::from(row.positive)).sum::<u64>();
        let group_negatives = group.len() as u64 - group_positives;
        positives_seen += group_positives;
        negatives_seen += group_negatives;
        if roc_auc {
            let lower_negatives = u128::from(negatives - negatives_seen);
            doubled_pairs +=
                u128::from(group_positives) * (2 * lower_negatives + u128::from(group_negatives));
        }
        if average_precision && group_positives != 0 {
            let precision = positives_seen as f64 / (positives_seen + negatives_seen) as f64;
            precision_sum += group_positives as f64 * precision;
        }
    }

    let denominator = 2 * u128::from(positives) * u128::from(negatives);
    (
        doubled_pairs as f64 / denominator as f64,
        precision_sum / positives as f64,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use evalrs_core::binary_ranking::BinaryRankingPlan;

    const ROC: &str = "roc_auc";
    const AP: &str = "average_precision";

    #[test]
    fn exact_ties_and_metric_order() {
        let scores = [0.8, 0.8, 0.3, -1.0, -0.0, 0.0];
        let labels = [1, 0, 1, 0, 0, 1];
        // Wins with half credit for ties: 2.5, 2, and 1.5.
        // Precision at the three positive thresholds: 1/2, 2/3, and 3/5.
        let expected = [(ROC, 6.0 / 9.0), (AP, (0.5 + 2.0 / 3.0 + 0.6) / 3.0)];
        let scores = FloatSlice::F32(&scores);
        let labels = LabelSlice::I64(&labels);
        for names in [&[ROC][..], &[AP], &[AP, ROC]] {
            let minimal = Plan::new(names).evaluate(scores, labels);
            let production = BinaryRankingPlan::new(names)
                .unwrap()
                .evaluate(scores, labels)
                .unwrap();
            assert_eq!(minimal.len(), names.len());
            for ((name, value), (&requested, (control_name, control_value))) in
                minimal.into_iter().zip(names.iter().zip(production))
            {
                assert_eq!(name, requested);
                assert_eq!(name, control_name);
                assert!((value - control_value).abs() <= 1e-14);
                let (_, expected) = expected.iter().find(|(metric, _)| *metric == name).unwrap();
                assert!((value - expected).abs() <= 1e-14);
            }
        }
    }

    #[test]
    fn empty_single_class_and_constant_score_conventions() {
        let plan = Plan::new(&[ROC, AP]);
        for (scores, labels, expected) in [
            (&[][..], &[][..], [f64::NAN, f64::NAN]),
            (&[0.0][..], &[0][..], [f64::NAN, 0.0]),
            (&[-1.0, 1.0][..], &[1, 1][..], [f64::NAN, 1.0]),
            (&[-0.0, 0.0, -0.0, 0.0][..], &[0, 0, 0, 1][..], [0.5, 0.25]),
        ] {
            let result = plan.evaluate(FloatSlice::F64(scores), LabelSlice::I32(labels));
            for ((_, actual), expected) in result.into_iter().zip(expected) {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}
