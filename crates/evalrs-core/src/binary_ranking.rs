//! Shared exact sorting and tie-group reduction for binary ranking scores.

use std::{collections::TryReserveError, error::Error, fmt};

use crate::{classification_stats::LabelSlice, float_input::FloatSlice};

#[derive(Debug)]
pub enum BinaryRankingError {
    EmptyMetrics,
    UnknownMetric(String),
    DuplicateMetric(&'static str),
    LengthMismatch { scores: usize, references: usize },
    NonFiniteScore { index: usize },
    InvalidReference { index: usize, value: String },
    CountOverflow,
    Allocation(TryReserveError),
}

impl fmt::Display for BinaryRankingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMetrics => {
                formatter.write_str("at least one binary ranking metric is required")
            }
            Self::UnknownMetric(name) => {
                write!(formatter, "unknown binary ranking metric {name:?}")
            }
            Self::DuplicateMetric(name) => {
                write!(formatter, "duplicate binary ranking metric {name:?}")
            }
            Self::LengthMismatch { scores, references } => write!(
                formatter,
                "scores and references must have equal lengths, got {scores} and {references}"
            ),
            Self::NonFiniteScore { index } => write!(formatter, "scores[{index}] must be finite"),
            Self::InvalidReference { index, value } => write!(
                formatter,
                "references[{index}] is {value}, expected a binary class ID (0 or 1)"
            ),
            Self::CountOverflow => formatter.write_str("binary ranking observation count overflow"),
            Self::Allocation(error) => {
                write!(
                    formatter,
                    "unable to allocate binary ranking observations: {error}"
                )
            }
        }
    }
}

impl Error for BinaryRankingError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// A metric selection and result order for exact binary ranking.
#[derive(Debug)]
pub struct BinaryRankingPlan {
    metrics: Vec<Metric>,
    roc_auc: bool,
    average_precision: bool,
}

impl BinaryRankingPlan {
    pub fn new(metrics: &[&str]) -> Result<Self, BinaryRankingError> {
        if metrics.is_empty() {
            return Err(BinaryRankingError::EmptyMetrics);
        }
        let mut plan = Self {
            metrics: Vec::with_capacity(metrics.len().min(2)),
            roc_auc: false,
            average_precision: false,
        };
        for &name in metrics {
            let (metric, selected) = match name {
                "roc_auc" => (Metric::RocAuc, &mut plan.roc_auc),
                "average_precision" => (Metric::AveragePrecision, &mut plan.average_precision),
                _ => return Err(BinaryRankingError::UnknownMetric(name.to_owned())),
            };
            if *selected {
                return Err(BinaryRankingError::DuplicateMetric(metric.name()));
            }
            *selected = true;
            plan.metrics.push(metric);
        }
        Ok(plan)
    }

    /// Validate and score one batch using its owned records as sorting scratch.
    pub fn evaluate(
        &self,
        scores: FloatSlice<'_>,
        references: LabelSlice<'_>,
    ) -> Result<Vec<(&'static str, f64)>, BinaryRankingError> {
        let mut state = BinaryRankingStats::collect(scores, references)?;
        Ok(self.calculate(&mut state.records, state.positives))
    }

    /// Score a retained state while leaving its observations unchanged.
    pub fn compute(
        &self,
        state: &BinaryRankingStats,
    ) -> Result<Vec<(&'static str, f64)>, BinaryRankingError> {
        if let Some(scores) = self.degenerate_scores(state.len() as u64, state.positives) {
            return Ok(scores);
        }
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(state.len())
            .map_err(BinaryRankingError::Allocation)?;
        scratch.extend_from_slice(&state.records);
        Ok(self.calculate(&mut scratch, state.positives))
    }

    fn scores(&self, roc_auc: f64, average_precision: f64) -> Vec<(&'static str, f64)> {
        self.metrics
            .iter()
            .map(|&metric| {
                let score = match metric {
                    Metric::RocAuc => roc_auc,
                    Metric::AveragePrecision => average_precision,
                };
                (metric.name(), score)
            })
            .collect()
    }

    fn degenerate_scores(&self, total: u64, positives: u64) -> Option<Vec<(&'static str, f64)>> {
        if total == 0 {
            Some(self.scores(f64::NAN, f64::NAN))
        } else if positives == 0 {
            Some(self.scores(f64::NAN, 0.0))
        } else if positives == total {
            Some(self.scores(f64::NAN, 1.0))
        } else {
            None
        }
    }

    fn calculate(&self, records: &mut [Observation], positives: u64) -> Vec<(&'static str, f64)> {
        let total = records.len() as u64;
        if let Some(scores) = self.degenerate_scores(total, positives) {
            return scores;
        }
        let negatives = total - positives;

        // Equal keys need no stable order, since each group contributes once.
        records.sort_unstable_by_key(|record| std::cmp::Reverse(record.key));
        let mut positives_seen = 0u64;
        let mut negatives_seen = 0u64;
        let mut doubled_pairs = 0u128;
        let mut precision_sum = 0.0;
        let mut precision_correction = 0.0;
        for group in records.chunk_by(|left, right| left.key == right.key) {
            let group_positives = group
                .iter()
                .map(|record| u64::from(record.positive))
                .sum::<u64>();
            let group_negatives = group.len() as u64 - group_positives;
            positives_seen += group_positives;
            negatives_seen += group_negatives;
            if self.roc_auc {
                let lower_negatives = u128::from(negatives - negatives_seen);
                doubled_pairs += u128::from(group_positives)
                    * (2 * lower_negatives + u128::from(group_negatives));
            }
            if self.average_precision && group_positives != 0 {
                let precision = positives_seen as f64 / (positives_seen + negatives_seen) as f64;
                let weighted = group_positives as f64 * precision;
                let adjusted = weighted - precision_correction;
                let next = precision_sum + adjusted;
                precision_correction = (next - precision_sum) - adjusted;
                precision_sum = next;
            }
        }

        // With P + N <= u64::MAX, 2 * P * N <= (P + N)^2 / 2 < 2^127.
        let denominator = 2 * u128::from(positives) * u128::from(negatives);
        self.scores(
            doubled_pairs as f64 / denominator as f64,
            precision_sum / positives as f64,
        )
    }
}

#[derive(Clone, Copy, Debug)]
struct Observation {
    key: u64,
    positive: bool,
}

fn score_key(score: f64) -> u64 {
    const SIGN: u64 = 1 << 63;
    let bits = if score == 0.0 { 0 } else { score.to_bits() };
    // Negative IEEE magnitudes run in the opposite order to the score.
    if bits & SIGN != 0 { !bits } else { bits ^ SIGN }
}

/// Stored unsorted observations for exact ranking across batches and shards.
#[derive(Debug, Default)]
pub struct BinaryRankingStats {
    records: Vec<Observation>,
    positives: u64,
}

impl BinaryRankingStats {
    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Append a validated batch. On error, the observations and counts are unchanged.
    pub fn update(
        &mut self,
        scores: FloatSlice<'_>,
        references: LabelSlice<'_>,
    ) -> Result<(), BinaryRankingError> {
        let batch = Self::collect(scores, references)?;
        if self.is_empty() {
            *self = batch;
            Ok(())
        } else {
            self.merge(&batch)
        }
    }

    fn collect(
        scores: FloatSlice<'_>,
        references: LabelSlice<'_>,
    ) -> Result<Self, BinaryRankingError> {
        let reference_len = match references {
            LabelSlice::Usize(labels) => labels.len(),
            LabelSlice::I32(labels) => labels.len(),
            LabelSlice::I64(labels) => labels.len(),
        };
        if scores.len() != reference_len {
            return Err(BinaryRankingError::LengthMismatch {
                scores: scores.len(),
                references: reference_len,
            });
        }

        let mut batch = Self::default();
        batch.reserve(reference_len)?;
        batch.positives = match scores {
            FloatSlice::F32(scores) => batch.append(scores, references),
            FloatSlice::F64(scores) => batch.append(scores, references),
        }?;
        Ok(batch)
    }

    /// Append every source observation and preserve the source state.
    pub fn merge(&mut self, source: &Self) -> Result<(), BinaryRankingError> {
        self.reserve(source.len())?;
        self.records.extend_from_slice(&source.records);
        self.positives += source.positives;
        Ok(())
    }

    fn reserve(&mut self, additional: usize) -> Result<(), BinaryRankingError> {
        self.len()
            .checked_add(additional)
            .and_then(|total| u64::try_from(total).ok())
            .ok_or(BinaryRankingError::CountOverflow)?;
        self.records
            .try_reserve(additional)
            .map_err(BinaryRankingError::Allocation)
    }

    fn append<S: Copy + Into<f64>>(
        &mut self,
        scores: &[S],
        references: LabelSlice<'_>,
    ) -> Result<u64, BinaryRankingError> {
        match references {
            LabelSlice::Usize(labels) => self.append_pairs(scores, labels),
            LabelSlice::I32(labels) => self.append_pairs(scores, labels),
            LabelSlice::I64(labels) => self.append_pairs(scores, labels),
        }
    }

    fn append_pairs<S, L>(&mut self, scores: &[S], labels: &[L]) -> Result<u64, BinaryRankingError>
    where
        S: Copy + Into<f64>,
        L: Copy + TryInto<u8> + fmt::Display,
    {
        let mut positives = 0;
        for (index, (&score, &label)) in scores.iter().zip(labels).enumerate() {
            let score = score.into();
            if !score.is_finite() {
                return Err(BinaryRankingError::NonFiniteScore { index });
            }
            let positive = match label.try_into() {
                Ok(0) => false,
                Ok(1) => true,
                _ => {
                    return Err(BinaryRankingError::InvalidReference {
                        index,
                        value: label.to_string(),
                    });
                }
            };
            self.records.push(Observation {
                key: score_key(score),
                positive,
            });
            positives += u64::from(positive);
        }
        Ok(positives)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const METRICS: &[&str] = &["roc_auc", "average_precision"];

    fn plan() -> BinaryRankingPlan {
        BinaryRankingPlan::new(METRICS).unwrap()
    }

    fn evaluate(scores: &[f64], labels: &[i32]) -> Vec<(&'static str, f64)> {
        plan()
            .evaluate(FloatSlice::F64(scores), LabelSlice::I32(labels))
            .unwrap()
    }

    fn assert_scores(actual: &[(&str, f64)], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for ((metric, score), &reference) in actual.iter().zip(expected) {
            assert!(
                (score.is_nan() && reference.is_nan()) || (score - reference).abs() <= 1e-14,
                "{metric} was {score}, expected {reference}"
            );
        }
    }

    #[test]
    fn hand_calculated_thresholds_ties_and_metric_order() {
        let scores = [0.8, 0.8, 0.3, -1.0];
        let labels = [1, 0, 1, 0];
        let result = evaluate(&scores, &labels);
        assert_scores(&result, &[0.625, 7.0 / 12.0]);
        let reordered = BinaryRankingPlan::new(&["average_precision", "roc_auc"])
            .unwrap()
            .evaluate(FloatSlice::F64(&scores), LabelSlice::I32(&labels))
            .unwrap();
        assert_eq!(reordered, [result[1], result[0]]);
        assert_scores(&evaluate(&[4.0, 3.0, 2.0, 1.0], &[1, 1, 0, 0]), &[1.0, 1.0]);
        assert_scores(
            &evaluate(&[4.0, 3.0, 2.0, 1.0], &[0, 0, 1, 1]),
            &[0.0, 5.0 / 12.0],
        );
    }

    #[test]
    fn empty_single_class_and_constant_score_conventions() {
        assert_scores(&evaluate(&[], &[]), &[f64::NAN, f64::NAN]);
        assert_scores(&evaluate(&[0.0], &[0]), &[f64::NAN, 0.0]);
        assert_scores(&evaluate(&[0.0, 1.0], &[1, 1]), &[f64::NAN, 1.0]);
        assert_scores(
            &evaluate(&[-0.0, 0.0, -0.0, 0.0], &[0, 0, 0, 1]),
            &[0.5, 0.25],
        );
    }

    #[test]
    fn ordered_keys_preserve_finite_values_and_signed_zero_ties() {
        let ordered = [
            f64::MIN,
            -3.0,
            -1.0,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0,
            3.0,
            f64::MAX,
        ];
        for pair in ordered.windows(2) {
            let comparison = pair[0].partial_cmp(&pair[1]).unwrap();
            assert_eq!(score_key(pair[0]).cmp(&score_key(pair[1])), comparison);
        }
        let result = evaluate(&ordered, &[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
        assert_scores(&result, &[35.5 / 36.0, (5.0 + 6.0 / 7.0) / 6.0]);
    }

    #[test]
    fn supports_float32_and_all_integer_widths() {
        let scores = [-1.25, 0.125, 0.125, 9.0];
        let expected = evaluate(&scores.map(f64::from), &[0, 1, 0, 1]);
        for references in [
            LabelSlice::Usize(&[0, 1, 0, 1]),
            LabelSlice::I32(&[0, 1, 0, 1]),
            LabelSlice::I64(&[0, 1, 0, 1]),
        ] {
            let result = plan()
                .evaluate(FloatSlice::F32(&scores), references)
                .unwrap();
            assert_eq!(result, expected);
        }
    }

    #[test]
    fn validates_metric_requests_and_batches_atomically() {
        assert!(matches!(
            BinaryRankingPlan::new(&[]),
            Err(BinaryRankingError::EmptyMetrics)
        ));
        assert!(matches!(
            BinaryRankingPlan::new(&["roc_auc", "roc_auc"]),
            Err(BinaryRankingError::DuplicateMetric("roc_auc"))
        ));
        assert!(matches!(
            BinaryRankingPlan::new(&["pr_auc"]),
            Err(BinaryRankingError::UnknownMetric(_))
        ));
        let mut state = BinaryRankingStats::default();
        assert!(state.is_empty());
        state
            .update(FloatSlice::F64(&[0.0, 1.0]), LabelSlice::I32(&[1, 0]))
            .unwrap();
        let before = plan().compute(&state).unwrap();
        for (scores, labels) in [
            ([0.0, f64::NAN], [1, 0]),
            ([0.0, f64::INFINITY], [1, 0]),
            ([0.0, f64::NEG_INFINITY], [1, 0]),
            ([0.0, 0.0], [1, 2]),
            ([0.0, 0.0], [1, -1]),
        ] {
            assert!(
                state
                    .update(FloatSlice::F64(&scores), LabelSlice::I64(&labels))
                    .is_err()
            );
            assert_eq!(state.len(), 2);
            assert_eq!(plan().compute(&state).unwrap(), before);
        }
        assert!(matches!(
            state.update(FloatSlice::F64(&[0.0, 1.0]), LabelSlice::Usize(&[1])),
            Err(BinaryRankingError::LengthMismatch { .. })
        ));
        assert_eq!(plan().compute(&state).unwrap(), before);
    }

    fn direct_oracle(scores: &[f64], labels: &[i32]) -> [f64; 2] {
        let mut wins = 0.0;
        let mut precision_sum = 0.0;
        let mut positives = 0;
        for (&positive, &label) in scores.iter().zip(labels) {
            if label != 1 {
                continue;
            }
            positives += 1;
            let mut positives_above_or_tied = 0;
            let mut above_or_tied = 0;
            for (&other, &other_label) in scores.iter().zip(labels) {
                if other_label == 0 {
                    if positive > other {
                        wins += 1.0;
                    } else if positive == other {
                        wins += 0.5;
                    }
                }
                if other >= positive {
                    above_or_tied += 1;
                    positives_above_or_tied += other_label;
                }
            }
            precision_sum += f64::from(positives_above_or_tied) / f64::from(above_or_tied);
        }
        [
            wins / (positives * (scores.len() - positives)) as f64,
            precision_sum / positives as f64,
        ]
    }

    #[test]
    fn seeded_oracle_partitioning_and_merge_order() {
        let mut seed = 1987u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 32
        };
        for trial in 0..24 {
            let scores: Vec<_> = (0..91).map(|_| (draw() % 9) as f64 - 4.0).collect();
            let labels: Vec<_> = (0..91)
                .map(|_| i32::from(draw() % 11 < trial % 8 + 1))
                .collect();
            if !labels.contains(&1) || !labels.contains(&0) {
                continue;
            }
            let expected = direct_oracle(&scores, &labels);
            assert_scores(&evaluate(&scores, &labels), &expected);
            let translated: Vec<_> = scores.iter().map(|score| score * 3.5 + 2.0).collect();
            assert_scores(&evaluate(&translated, &labels), &expected);
            let mut streamed = BinaryRankingStats::default();
            let mut shards = Vec::new();
            for (p, r) in scores.chunks(7).zip(labels.chunks(7)) {
                let mut shard = BinaryRankingStats::default();
                shard
                    .update(FloatSlice::F64(p), LabelSlice::I32(r))
                    .unwrap();
                streamed
                    .update(FloatSlice::F64(p), LabelSlice::I32(r))
                    .unwrap();
                shards.push(shard);
            }
            let mut merged = BinaryRankingStats::default();
            for shard in shards.iter().rev() {
                merged.merge(shard).unwrap();
                assert_eq!(shard.len(), 7);
            }
            assert_scores(&plan().compute(&streamed).unwrap(), &expected);
            assert_eq!(
                plan().compute(&streamed).unwrap(),
                plan().compute(&merged).unwrap()
            );
            assert_eq!(
                plan().compute(&merged).unwrap(),
                plan().compute(&merged).unwrap()
            );
        }
    }

    #[test]
    fn rare_positive_recall_contribution() {
        let scores = vec![3.0; 23_731];
        let mut labels = vec![0; scores.len()];
        labels[7] = 1;
        assert_scores(
            &evaluate(&scores, &labels),
            &[0.5, 1.0 / scores.len() as f64],
        );
    }
}
