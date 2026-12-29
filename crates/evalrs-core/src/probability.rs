//! Dense categorical probability evaluation with mergeable, plan-specific statistics.

use std::{
    collections::{HashSet, TryReserveError},
    error::Error,
    fmt,
};

use crate::{classification_stats::LabelSlice, float_input::FloatSlice};

const TOP_K_PREFIX: &str = "top_k_accuracy_";

/// Default absolute row-mass tolerance, equal to eight binary32 epsilons.
pub const DEFAULT_NORMALIZATION_ATOL: f64 = 8.0 * f32::EPSILON as f64;

#[derive(Debug)]
pub enum ProbabilityError {
    EmptyMetrics,
    UnknownMetric(String),
    DuplicateMetric(String),
    InvalidTopK {
        name: String,
        num_classes: usize,
    },
    ZeroClasses,
    ZeroCalibrationBins,
    InvalidNormalizationAtol(f64),
    ShapeOverflow,
    WrongProbabilityCount {
        expected: usize,
        actual: usize,
    },
    InvalidReference {
        row: usize,
        label: i128,
        num_classes: usize,
    },
    InvalidProbability {
        row: usize,
        column: usize,
        value: f64,
    },
    InvalidRowSum {
        row: usize,
        sum: f64,
        tolerance: f64,
    },
    IncompatibleClasses,
    IncompatibleMetrics,
    IncompatibleCalibrationBins,
    IncompatibleNormalizationAtol,
    CountOverflow,
    Allocation(TryReserveError),
}

impl fmt::Display for ProbabilityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMetrics => {
                formatter.write_str("at least one probability metric is required")
            }
            Self::UnknownMetric(name) => write!(formatter, "unknown probability metric {name:?}"),
            Self::DuplicateMetric(name) => {
                write!(formatter, "duplicate probability metric {name:?}")
            }
            Self::InvalidTopK { name, num_classes } => write!(
                formatter,
                "invalid top-k metric {name:?}, expected {TOP_K_PREFIX}<k> with k in 1..={num_classes}"
            ),
            Self::ZeroClasses => formatter.write_str("num_classes must be positive"),
            Self::ZeroCalibrationBins => formatter.write_str("calibration_bins must be positive"),
            Self::InvalidNormalizationAtol(value) => write!(
                formatter,
                "normalization_atol must be finite and in [0, 1), got {value}"
            ),
            Self::ShapeOverflow => formatter.write_str("probability matrix dimensions overflow"),
            Self::WrongProbabilityCount { expected, actual } => write!(
                formatter,
                "expected {expected} probability values for the references and class count, got {actual}"
            ),
            Self::InvalidReference {
                row,
                label,
                num_classes,
            } => write!(
                formatter,
                "references[{row}] is {label}, outside the class space 0..{num_classes}"
            ),
            Self::InvalidProbability { row, column, value } => write!(
                formatter,
                "probabilities[{row}, {column}] is {value}, expected a finite probability in [0, 1]"
            ),
            Self::InvalidRowSum {
                row,
                sum,
                tolerance,
            } => write!(
                formatter,
                "probability row {row} sums to {sum}, expected 1 within {tolerance}"
            ),
            Self::IncompatibleClasses => formatter.write_str("cannot merge different class counts"),
            Self::IncompatibleMetrics => {
                formatter.write_str("cannot merge different probability metric sets")
            }
            Self::IncompatibleCalibrationBins => {
                formatter.write_str("cannot merge different ECE bin counts")
            }
            Self::IncompatibleNormalizationAtol => {
                formatter.write_str("cannot merge different normalization_atol values")
            }
            Self::CountOverflow => formatter.write_str("probability observation count overflow"),
            Self::Allocation(error) => write!(
                formatter,
                "unable to allocate probability statistics: {error}"
            ),
        }
    }
}

impl Error for ProbabilityError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Metric {
    LogLoss,
    Brier,
    Ece,
    TopK(usize),
}

/// A categorical probability metric request and its fixed class space.
#[derive(Clone, Debug)]
pub struct ProbabilityPlan {
    metrics: Vec<(String, Metric)>,
    num_classes: usize,
    log_loss: bool,
    brier: bool,
    calibration_bins: usize,
    normalization_atol: f64,
    top_k: Vec<usize>,
}

impl ProbabilityPlan {
    /// Validate metric names and configuration with the default row-mass tolerance.
    pub fn new(
        metrics: &[&str],
        num_classes: usize,
        calibration_bins: usize,
    ) -> Result<Self, ProbabilityError> {
        Self::new_with_normalization_atol(
            metrics,
            num_classes,
            calibration_bins,
            DEFAULT_NORMALIZATION_ATOL,
        )
    }

    /// Validate metric names and configuration with an explicit row-mass tolerance.
    ///
    /// A finite tolerance in `[0, 1)` applies to every input representation.
    pub fn new_with_normalization_atol(
        metrics: &[&str],
        num_classes: usize,
        calibration_bins: usize,
        normalization_atol: f64,
    ) -> Result<Self, ProbabilityError> {
        if num_classes == 0 {
            return Err(ProbabilityError::ZeroClasses);
        }
        if calibration_bins == 0 {
            return Err(ProbabilityError::ZeroCalibrationBins);
        }
        if metrics.is_empty() {
            return Err(ProbabilityError::EmptyMetrics);
        }
        if !(0.0..1.0).contains(&normalization_atol) {
            return Err(ProbabilityError::InvalidNormalizationAtol(
                normalization_atol,
            ));
        }

        let mut plan = Self {
            metrics: Vec::with_capacity(metrics.len()),
            num_classes,
            log_loss: false,
            brier: false,
            calibration_bins: 0,
            normalization_atol,
            top_k: Vec::new(),
        };
        let mut seen = HashSet::with_capacity(metrics.len());
        for &name in metrics {
            if !seen.insert(name) {
                return Err(ProbabilityError::DuplicateMetric(name.to_owned()));
            }
            let metric = match name {
                "log_loss" => {
                    plan.log_loss = true;
                    Metric::LogLoss
                }
                "brier_score" => {
                    plan.brier = true;
                    Metric::Brier
                }
                "ece" => {
                    plan.calibration_bins = calibration_bins;
                    Metric::Ece
                }
                _ => {
                    let suffix = name
                        .strip_prefix(TOP_K_PREFIX)
                        .ok_or_else(|| ProbabilityError::UnknownMetric(name.to_owned()))?;
                    let k = parse_top_k(suffix, num_classes).ok_or_else(|| {
                        ProbabilityError::InvalidTopK {
                            name: name.to_owned(),
                            num_classes,
                        }
                    })?;
                    plan.top_k.push(k);
                    Metric::TopK(k)
                }
            };
            plan.metrics.push((name.to_owned(), metric));
        }

        plan.top_k.sort_unstable();
        // Keep the public request order and index the sorted threshold counts directly.
        for (_, metric) in &mut plan.metrics {
            if let Metric::TopK(k) = metric {
                *k = plan.top_k.partition_point(|threshold| threshold < k);
            }
        }
        Ok(plan)
    }

    /// Validate and score one batch of paired row-major probabilities and class IDs.
    pub fn evaluate(
        &self,
        probabilities: FloatSlice<'_>,
        references: LabelSlice<'_>,
    ) -> Result<Vec<(String, f64)>, ProbabilityError> {
        let batch = self.collect(probabilities, references)?;
        Ok(self.scores(&batch))
    }

    /// Create empty streaming state for this plan.
    pub fn new_stats(&self) -> Result<ProbabilityStats, ProbabilityError> {
        Ok(ProbabilityStats {
            plan: self.clone(),
            data: BatchStats::new(self)?,
        })
    }

    fn collect(
        &self,
        probabilities: FloatSlice<'_>,
        references: LabelSlice<'_>,
    ) -> Result<BatchStats, ProbabilityError> {
        let rows = label_len(references);
        let expected = rows
            .checked_mul(self.num_classes)
            .ok_or(ProbabilityError::ShapeOverflow)?;
        if probabilities.len() != expected {
            return Err(ProbabilityError::WrongProbabilityCount {
                expected,
                actual: probabilities.len(),
            });
        }

        let mut batch = BatchStats::new(self)?;
        batch.count = u64::try_from(rows).map_err(|_| ProbabilityError::CountOverflow)?;
        // Select the reduction once per batch. Short rows skip the dispatch
        // overhead of the approximation, and strict tolerances go directly to
        // compensation when the error bound cannot certify a row.
        let fast = (16..=1 << 24).contains(&self.num_classes)
            && 32.0 * self.num_classes as f64 * f64::EPSILON <= self.normalization_atol * 0.5;
        match (probabilities, fast) {
            (FloatSlice::F32(values), true) => {
                self.collect_rows::<_, true>(values, references, &mut batch)?
            }
            (FloatSlice::F64(values), true) => {
                self.collect_rows::<_, true>(values, references, &mut batch)?
            }
            (FloatSlice::F32(values), false) => {
                self.collect_rows::<_, false>(values, references, &mut batch)?
            }
            (FloatSlice::F64(values), false) => {
                self.collect_rows::<_, false>(values, references, &mut batch)?
            }
        }
        Ok(batch)
    }

    fn collect_rows<T: Copy + Into<f64>, const FAST: bool>(
        &self,
        values: &[T],
        references: LabelSlice<'_>,
        batch: &mut BatchStats,
    ) -> Result<(), ProbabilityError> {
        let measure_rank = self.top_k.first().is_some_and(|&k| k < self.num_classes);
        let measure_calibration = self.calibration_bins != 0;
        for (row_index, row) in values.chunks_exact(self.num_classes).enumerate() {
            let reference = reference_index(references, row_index, self.num_classes)?;
            let true_probability = row[reference].into();
            let mut row_mass = RowMass::default();
            let mut brier = 0.0;
            let mut confidence = 0.0;
            let mut predicted = 0;
            let mut preceding = 0;

            for (column, &probability) in row.iter().enumerate() {
                let probability = probability.into();
                if !(0.0..=1.0).contains(&probability) {
                    return Err(ProbabilityError::InvalidProbability {
                        row: row_index,
                        column,
                        value: probability,
                    });
                }
                if FAST {
                    row_mass.total += probability;
                } else {
                    row_mass.add(probability);
                }
                if self.brier {
                    let residual = probability - f64::from(column == reference);
                    brier += residual * residual;
                }
                if measure_calibration && probability >= confidence {
                    confidence = probability;
                    predicted = column;
                }
                if measure_rank {
                    preceding += usize::from(
                        probability > true_probability
                            || (probability == true_probability && column > reference),
                    );
                }
            }

            // Within 1/4 of one, the exact nonnegative sum is below two.
            // A 32K*EPSILON bound covers the difference between the simple
            // and compensated deviations. Half the tolerance was reserved
            // for that bound, so an early acceptance agrees with compensation.
            if !FAST || row_mass.deviation().abs() > (self.normalization_atol * 0.5).min(0.25) {
                if FAST {
                    row_mass = RowMass::default();
                    for &value in row {
                        row_mass.add(value.into());
                    }
                }
                if row_mass.deviation().abs() > self.normalization_atol {
                    return Err(ProbabilityError::InvalidRowSum {
                        row: row_index,
                        sum: row_mass.total - row_mass.correction,
                        tolerance: self.normalization_atol,
                    });
                }
            }

            if self.log_loss {
                batch.log_loss.add(-true_probability.max(f64::EPSILON).ln());
            }
            if self.brier {
                batch.brier.add(brier);
            }
            if measure_calibration {
                let index = calibration_bin(confidence, self.calibration_bins);
                let bin = &mut batch.bins[index];
                bin.count += 1;
                bin.confidence.add(confidence);
                bin.correct += u64::from(predicted == reference);
            }
            let first_hit = self.top_k.partition_point(|&k| k <= preceding);
            if let Some(count) = batch.top_hits.get_mut(first_hit) {
                *count += 1;
            }
        }
        Ok(())
    }

    fn scores(&self, data: &BatchStats) -> Vec<(String, f64)> {
        let count = data.count as f64;
        let mut prefix = 0;
        let top_hits: Vec<u64> = data
            .top_hits
            .iter()
            .map(|&hits| {
                prefix += hits;
                prefix
            })
            .collect();

        let mut calibration_error = Sum::default();
        for bin in data.bins.iter().filter(|bin| bin.count != 0) {
            // Sum abs(correct - confidence) before dividing by the overall count.
            // Splitting the integer preserves the subtraction for counts above 2^53.
            calibration_error.add(bin.confidence.difference_from_count(bin.correct).abs());
        }
        self.metrics
            .iter()
            .map(|(name, metric)| {
                let total = match metric {
                    Metric::LogLoss => data.log_loss.value(),
                    Metric::Brier => data.brier.value(),
                    Metric::Ece => calibration_error.value(),
                    Metric::TopK(index) => top_hits[*index] as f64,
                };
                // The empty state has a zero numerator for every requested metric.
                (name.clone(), total / count)
            })
            .collect()
    }
}

fn parse_top_k(suffix: &str, num_classes: usize) -> Option<usize> {
    if suffix.starts_with('0') || !suffix.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    suffix
        .parse()
        .ok()
        .filter(|k| (1..=num_classes).contains(k))
}

fn calibration_bin(confidence: f64, bins: usize) -> usize {
    // Identify the nearest edge, then compare to that edge in float64. Multiplying
    // confidence by bins and flooring alone can put a rounded edge in the lower bin.
    let nearest_edge = (confidence * bins as f64).round() as usize;
    if nearest_edge == 0 {
        0
    } else if nearest_edge >= bins || confidence < nearest_edge as f64 / bins as f64 {
        nearest_edge.min(bins) - 1
    } else {
        nearest_edge
    }
}

fn label_len(references: LabelSlice<'_>) -> usize {
    match references {
        LabelSlice::Usize(values) => values.len(),
        LabelSlice::I32(values) => values.len(),
        LabelSlice::I64(values) => values.len(),
    }
}

fn reference_index(
    references: LabelSlice<'_>,
    row: usize,
    num_classes: usize,
) -> Result<usize, ProbabilityError> {
    let label = match references {
        LabelSlice::Usize(values) => values[row] as i128,
        LabelSlice::I32(values) => i128::from(values[row]),
        LabelSlice::I64(values) => i128::from(values[row]),
    };
    usize::try_from(label)
        .ok()
        .filter(|&label| label < num_classes)
        .ok_or(ProbabilityError::InvalidReference {
            row,
            label,
            num_classes,
        })
}

/// A probability plan and its accumulated, mergeable sufficient statistics.
#[derive(Debug)]
pub struct ProbabilityStats {
    plan: ProbabilityPlan,
    data: BatchStats,
}

impl ProbabilityStats {
    /// Number of probability columns required for each observation.
    pub fn num_classes(&self) -> usize {
        self.plan.num_classes
    }

    /// Add a batch atomically. Failed validation or overflow leaves the state intact.
    pub fn update(
        &mut self,
        probabilities: FloatSlice<'_>,
        references: LabelSlice<'_>,
    ) -> Result<(), ProbabilityError> {
        if probabilities.is_empty() && label_len(references) == 0 {
            return Ok(());
        }
        let batch = self.plan.collect(probabilities, references)?;
        self.data.merge(&batch)
    }

    /// Add the source state. The receiving state retains its request order.
    pub fn merge(&mut self, source: &Self) -> Result<(), ProbabilityError> {
        if self.plan.num_classes != source.plan.num_classes {
            return Err(ProbabilityError::IncompatibleClasses);
        }
        if self.plan.log_loss != source.plan.log_loss
            || self.plan.brier != source.plan.brier
            || self.plan.top_k != source.plan.top_k
            || (self.plan.calibration_bins == 0) != (source.plan.calibration_bins == 0)
        {
            return Err(ProbabilityError::IncompatibleMetrics);
        }
        if self.plan.calibration_bins != source.plan.calibration_bins {
            return Err(ProbabilityError::IncompatibleCalibrationBins);
        }
        if self.plan.normalization_atol != source.plan.normalization_atol {
            return Err(ProbabilityError::IncompatibleNormalizationAtol);
        }

        self.data.merge(&source.data)
    }

    /// Return scores without changing the state.
    pub fn compute(&self) -> Vec<(String, f64)> {
        self.plan.scores(&self.data)
    }
}

#[derive(Debug)]
struct BatchStats {
    count: u64,
    log_loss: Sum,
    brier: Sum,
    bins: Vec<Bin>,
    top_hits: Vec<u64>,
}

impl BatchStats {
    fn new(plan: &ProbabilityPlan) -> Result<Self, ProbabilityError> {
        Ok(Self {
            count: 0,
            log_loss: Sum::default(),
            brier: Sum::default(),
            bins: zeroed(plan.calibration_bins)?,
            top_hits: zeroed(plan.top_k.len())?,
        })
    }

    fn merge(&mut self, other: &Self) -> Result<(), ProbabilityError> {
        self.count = self
            .count
            .checked_add(other.count)
            .ok_or(ProbabilityError::CountOverflow)?;
        self.log_loss.merge(other.log_loss);
        self.brier.merge(other.brier);
        // Each component count is bounded by the combined observation count.
        for (bin, delta) in self.bins.iter_mut().zip(&other.bins) {
            bin.count += delta.count;
            bin.confidence.merge(delta.confidence);
            bin.correct += delta.correct;
        }
        for (hits, delta) in self.top_hits.iter_mut().zip(&other.top_hits) {
            *hits += delta;
        }
        Ok(())
    }
}

fn zeroed<T: Default>(count: usize) -> Result<Vec<T>, ProbabilityError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(ProbabilityError::Allocation)?;
    values.resize_with(count, T::default);
    Ok(values)
}

#[derive(Debug, Default)]
struct Bin {
    count: u64,
    confidence: Sum,
    correct: u64,
}

// Kahan summation keeps the mass check accurate even with many classes.
#[derive(Default)]
struct RowMass {
    total: f64,
    correction: f64,
}

impl RowMass {
    fn add(&mut self, probability: f64) {
        let adjusted = probability - self.correction;
        let next = self.total + adjusted;
        self.correction = (next - self.total) - adjusted;
        self.total = next;
    }

    fn deviation(&self) -> f64 {
        (self.total - 1.0) - self.correction
    }
}

// Neumaier summation preserves corrections when merging states of unequal size.
#[derive(Clone, Copy, Debug, Default)]
struct Sum {
    total: f64,
    correction: f64,
}

impl Sum {
    fn add(&mut self, value: f64) {
        let next = self.total + value;
        let rounding_error = if self.total.abs() >= value.abs() {
            (self.total - next) + value
        } else {
            (value - next) + self.total
        };
        self.correction += rounding_error;
        self.total = next;
    }

    fn merge(&mut self, other: Self) {
        self.add(other.total);
        self.add(other.correction);
    }

    fn difference_from_count(self, count: u64) -> f64 {
        let high = (count & 0xFFFF_FFFF_0000_0000) as f64;
        let low = f64::from(count as u32);
        ((self.total - high) - low) + self.correction
    }

    fn value(self) -> f64 {
        self.total + self.correction
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const METRICS: [&str; 6] = [
        "top_k_accuracy_3",
        "ece",
        "log_loss",
        "top_k_accuracy_1",
        "brier_score",
        "top_k_accuracy_2",
    ];

    #[test]
    fn hand_calculated_binary_scores_and_aggregate_calibration() {
        let metrics = [
            "log_loss",
            "brier_score",
            "ece",
            "top_k_accuracy_1",
            "top_k_accuracy_2",
        ];
        let probabilities = FloatSlice::F64(&[0.8, 0.2, 0.4, 0.6]);
        let references = LabelSlice::I32(&[0, 0]);
        let scores = ProbabilityPlan::new(&metrics, 2, 4)
            .unwrap()
            .evaluate(probabilities, references)
            .unwrap();
        assert_scores(
            &scores,
            &[(-0.8_f64.ln() - 0.4_f64.ln()) / 2.0, 0.4, 0.4, 0.5, 1.0],
        );
        let merged_bin = ProbabilityPlan::new(&["ece"], 2, 1)
            .unwrap()
            .evaluate(probabilities, references)
            .unwrap();
        assert_scores(&merged_bin, &[0.2]);
    }

    #[test]
    fn tied_uniform_multiclass_scores_and_multiple_k_in_request_order() {
        let metrics = [
            "top_k_accuracy_3",
            "top_k_accuracy_1",
            "ece",
            "top_k_accuracy_2",
            "brier_score",
            "log_loss",
        ];
        let plan = ProbabilityPlan::new(&metrics, 4, 4).unwrap();
        let scores = plan
            .evaluate(FloatSlice::F64(&[0.25; 12]), LabelSlice::I64(&[1, 2, 3]))
            .unwrap();
        assert_eq!(
            scores
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            metrics
        );
        assert_scores(
            &scores,
            &[1.0, 1.0 / 3.0, 1.0 / 12.0, 2.0 / 3.0, 0.75, 4.0_f64.ln()],
        );
    }

    #[test]
    fn perfectly_confident_predictions_and_clipping_endpoints() {
        let metrics = ["log_loss", "brier_score", "ece", "top_k_accuracy_1"];
        let plan = ProbabilityPlan::new(&metrics, 3, 5).unwrap();
        let probabilities = FloatSlice::F32(&[0.0, 1.0, 0.0]);
        let perfect = plan
            .evaluate(probabilities, LabelSlice::Usize(&[1]))
            .unwrap();
        assert_scores(&perfect, &[0.0, 0.0, 0.0, 1.0]);
        let incorrect = plan
            .evaluate(probabilities, LabelSlice::Usize(&[0]))
            .unwrap();
        assert_scores(&incorrect, &[52.0 * std::f64::consts::LN_2, 2.0, 1.0, 0.0]);

        let p = f64::EPSILON / 2.0;
        let tiny = plan
            .evaluate(FloatSlice::F64(&[p, 1.0 - p, 0.0]), LabelSlice::Usize(&[0]))
            .unwrap();
        assert_eq!(tiny[0].1, incorrect[0].1);
        let above_floor = plan
            .evaluate(
                FloatSlice::F64(&[4.0 * p, 1.0 - 4.0 * p, 0.0]),
                LabelSlice::Usize(&[0]),
            )
            .unwrap();
        assert!(above_floor[0].1 < incorrect[0].1);
    }

    #[test]
    fn near_perfect_brier_keeps_small_residuals() {
        let plan = ProbabilityPlan::new(&["brier_score"], 2, 1).unwrap();
        let residual = 2.0_f64.powi(-30);
        let scores = plan
            .evaluate(
                FloatSlice::F64(&[1.0 - residual, residual]),
                LabelSlice::Usize(&[0]),
            )
            .unwrap();
        assert_eq!(scores[0].1, 2.0 * residual * residual);
    }

    #[test]
    fn calibration_edge_goes_into_upper_bin() {
        let bins = 22;
        let edge = 15.0_f64 / bins as f64;
        let lower = f64::from_bits(edge.to_bits() - 1);
        let upper = f64::from_bits(edge.to_bits() + 1);
        assert_eq!(calibration_bin(0.0, bins), 0);
        assert_eq!(calibration_bin(1.0, bins), bins - 1);
        assert_eq!(calibration_bin(lower, bins), 14);
        assert_eq!(calibration_bin(edge, bins), 15);
        assert_eq!(calibration_bin(upper, bins), 15);

        let scores = ProbabilityPlan::new(&["ece"], 2, bins)
            .unwrap()
            .evaluate(
                FloatSlice::F64(&[lower, 1.0 - lower, edge, 1.0 - edge]),
                LabelSlice::Usize(&[1, 0]),
            )
            .unwrap();
        assert_scores(&scores, &[0.5]);
    }

    #[test]
    fn empty_states_and_single_class() {
        let plan = ProbabilityPlan::new(
            &["brier_score", "ece", "top_k_accuracy_1", "log_loss"],
            1,
            12,
        )
        .unwrap();
        let labels = LabelSlice::Usize(&[]);
        let values = FloatSlice::F32(&[]);
        let mut stats = plan.new_stats().unwrap();
        assert!(stats.compute().iter().all(|entry| entry.1.is_nan()));
        assert!(
            plan.evaluate(values, labels)
                .unwrap()
                .iter()
                .all(|entry| entry.1.is_nan())
        );
        stats
            .update(FloatSlice::F64(&[1.0]), LabelSlice::Usize(&[0]))
            .unwrap();
        stats.update(values, labels).unwrap();
        assert_scores(&stats.compute(), &[0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn normalization_tolerance_agrees_across_float_widths() {
        let plan = ProbabilityPlan::new(&["top_k_accuracy_2"], 2, 15).unwrap();
        let labels = LabelSlice::Usize(&[0]);
        let values = [0.2_f32, 0.8_f32];
        let widened = values.map(f64::from);
        for probabilities in [FloatSlice::F32(&values), FloatSlice::F64(&widened)] {
            assert!(plan.evaluate(probabilities, labels).is_ok());
        }
        let tolerance = 8.0 * f64::EPSILON;
        let strict =
            ProbabilityPlan::new_with_normalization_atol(&["top_k_accuracy_2"], 2, 15, tolerance)
                .unwrap();
        for probabilities in [FloatSlice::F32(&values), FloatSlice::F64(&widened)] {
            assert!(strict.evaluate(probabilities, labels).is_err());
        }
        assert!(
            plan.evaluate(FloatSlice::F32(&[0.2, 0.800_002]), labels)
                .is_err()
        );
    }

    #[test]
    fn normalization_tolerance_has_inclusive_mass_boundaries() {
        let tolerance = DEFAULT_NORMALIZATION_ATOL;
        let plan = ProbabilityPlan::new(&["top_k_accuracy_2"], 2, 15).unwrap();
        let labels = LabelSlice::Usize(&[0]);
        let too_much = f64::from_bits(tolerance.to_bits() + 1);
        let minimum = 1.0 - tolerance;
        let too_little = f64::from_bits(minimum.to_bits() - 1);
        assert!(
            plan.evaluate(FloatSlice::F64(&[1.0, tolerance]), labels)
                .is_ok()
        );
        assert!(matches!(
            plan.evaluate(FloatSlice::F64(&[1.0, too_much]), labels),
            Err(ProbabilityError::InvalidRowSum { .. })
        ));
        assert!(
            plan.evaluate(FloatSlice::F64(&[minimum, 0.0]), labels)
                .is_ok()
        );
        assert!(matches!(
            plan.evaluate(FloatSlice::F64(&[too_little, 0.0]), labels),
            Err(ProbabilityError::InvalidRowSum { .. })
        ));
    }

    #[test]
    fn strict_normalization_compensates_wide_rows() {
        let classes = 50_001;
        let uniform = vec![1.0 / classes as f64; classes];
        let wide = ProbabilityPlan::new_with_normalization_atol(
            &["top_k_accuracy_1"],
            classes,
            1,
            8.0 * f64::EPSILON,
        )
        .unwrap()
        .evaluate(FloatSlice::F64(&uniform), LabelSlice::Usize(&[classes - 1]))
        .unwrap();
        assert_eq!(wide[0].1, 1.0);
    }

    #[test]
    fn wide_row_validation_agrees_with_compensation_across_boundaries_and_orders() {
        let tolerance = DEFAULT_NORMALIZATION_ATOL;
        for classes in [16, 257, 4096] {
            for atol in [0.0, 8.0 * f64::EPSILON, tolerance, 0.125] {
                let plan =
                    ProbabilityPlan::new_with_normalization_atol(&["log_loss"], classes, 1, atol)
                        .unwrap();
                let check = |values: FloatSlice<'_>, widened: &[f64]| {
                    let mut reference = RowMass::default();
                    for &value in widened {
                        reference.add(value);
                    }
                    let result = plan.evaluate(values, LabelSlice::Usize(&[0]));
                    if reference.deviation().abs() <= atol {
                        assert!(result.is_ok());
                    } else {
                        match result {
                            Err(ProbabilityError::InvalidRowSum { sum, .. }) => {
                                assert_eq!(sum, reference.total - reference.correction);
                            }
                            _ => panic!("expected normalization rejection"),
                        }
                    }
                };
                let tiny = 2.0_f64.powi(-55);
                for multiplier in [-1.01, -1.0, -0.75, 0.0, 0.49, 0.5, 0.75, 1.0, 1.01] {
                    let mut row = vec![tiny; classes];
                    row[0] = 0.75;
                    row[1] = 0.25 + multiplier * atol - (classes - 2) as f64 * tiny;
                    for _ in 0..2 {
                        check(FloatSlice::F64(&row), &row);
                        let narrow: Vec<_> = row.iter().map(|&value| value as f32).collect();
                        let widened: Vec<_> = narrow.iter().copied().map(f64::from).collect();
                        check(FloatSlice::F32(&narrow), &widened);
                        row.reverse();
                    }
                }
            }
        }
    }

    #[test]
    fn validates_normalization_atol_and_merge_compatibility() {
        let plan = |tolerance| {
            ProbabilityPlan::new_with_normalization_atol(&["log_loss"], 2, 15, tolerance)
        };
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01, 1.0, 2.0] {
            assert!(matches!(
                plan(invalid),
                Err(ProbabilityError::InvalidNormalizationAtol(_))
            ));
        }
        let mut strict = plan(0.0).unwrap().new_stats().unwrap();
        let mut negative_zero = plan(-0.0).unwrap().new_stats().unwrap();
        let mut different = plan(0.02).unwrap().new_stats().unwrap();
        let labels = LabelSlice::Usize(&[0]);
        strict
            .update(FloatSlice::F64(&[0.75, 0.25]), labels)
            .unwrap();
        negative_zero
            .update(FloatSlice::F64(&[0.25, 0.75]), labels)
            .unwrap();
        different
            .update(FloatSlice::F64(&[0.75, 0.26]), labels)
            .unwrap();
        strict.merge(&negative_zero).unwrap();
        let expected = strict.compute();
        assert!(matches!(
            strict.merge(&different),
            Err(ProbabilityError::IncompatibleNormalizationAtol)
        ));
        assert_eq!(strict.compute(), expected);
    }

    #[test]
    fn invalid_inputs_leave_all_metrics_unchanged() {
        let plan = ProbabilityPlan::new(&METRICS, 3, 15).unwrap();
        let good = [0.1, 0.2, 0.7];
        let labels = LabelSlice::I64(&[2]);
        let mut stats = plan.new_stats().unwrap();
        stats.update(FloatSlice::F64(&good), labels).unwrap();
        let expected = stats.compute();

        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01, 1.01] {
            let values = [good, [0.3, invalid, 0.7]].concat();
            assert!(matches!(
                stats.update(FloatSlice::F64(&values), LabelSlice::Usize(&[2, 0])),
                Err(ProbabilityError::InvalidProbability {
                    row: 1,
                    column: 1,
                    ..
                })
            ));
            assert_eq!(stats.compute(), expected);
        }

        for label in [-1, 3, i64::MAX] {
            assert!(matches!(
                stats.update(
                    FloatSlice::F64(&[good, good].concat()),
                    LabelSlice::I64(&[2, label])
                ),
                Err(ProbabilityError::InvalidReference { row: 1, .. })
            ));
            assert_eq!(stats.compute(), expected);
        }

        assert!(matches!(
            stats.update(
                FloatSlice::F64(&[good, [0.1, 0.2, 0.6]].concat()),
                LabelSlice::I32(&[2, 1])
            ),
            Err(ProbabilityError::InvalidRowSum { row: 1, .. })
        ));
        assert!(matches!(
            stats.update(FloatSlice::F64(&good[..2]), labels),
            Err(ProbabilityError::WrongProbabilityCount { .. })
        ));
        assert_eq!(stats.compute(), expected);
        stats.update(FloatSlice::F64(&good), labels).unwrap();
        assert_scores(
            &stats.compute(),
            &expected.iter().map(|entry| entry.1).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn validates_plans_shape_overflow_and_bin_allocation_limits() {
        assert!(matches!(
            ProbabilityPlan::new(&[], 3, 15),
            Err(ProbabilityError::EmptyMetrics)
        ));
        assert!(matches!(
            ProbabilityPlan::new(&["ece"], 3, 0),
            Err(ProbabilityError::ZeroCalibrationBins)
        ));
        assert!(matches!(
            ProbabilityPlan::new(&["log_loss"], 0, 15),
            Err(ProbabilityError::ZeroClasses)
        ));
        assert!(matches!(
            ProbabilityPlan::new(&["ece", "ece"], 2, 15),
            Err(ProbabilityError::DuplicateMetric(_))
        ));
        assert!(matches!(
            ProbabilityPlan::new(&["roc_auc"], 2, 15),
            Err(ProbabilityError::UnknownMetric(_))
        ));
        for name in [
            "top_k_accuracy_0",
            "top_k_accuracy_3",
            "top_k_accuracy_01",
            "top_k_accuracy_+1",
            "top_k_accuracy_",
        ] {
            assert!(matches!(
                ProbabilityPlan::new(&[name], 2, 15),
                Err(ProbabilityError::InvalidTopK { .. })
            ));
        }
        let huge_classes = ProbabilityPlan::new(&["log_loss"], usize::MAX, 15).unwrap();
        assert!(matches!(
            huge_classes.evaluate(FloatSlice::F64(&[]), LabelSlice::Usize(&[0, 0])),
            Err(ProbabilityError::ShapeOverflow)
        ));
        let huge_bins = ProbabilityPlan::new(&["ece"], 2, usize::MAX).unwrap();
        assert!(matches!(
            huge_bins.new_stats(),
            Err(ProbabilityError::Allocation(_))
        ));
    }

    #[test]
    fn merge_compatibility_and_order() {
        let receiver_plan =
            ProbabilityPlan::new(&["brier_score", "ece", "top_k_accuracy_2"], 3, 15).unwrap();
        let mut receiver = receiver_plan.new_stats().unwrap();
        let probabilities = FloatSlice::F64(&[0.1, 0.2, 0.7]);
        let labels = LabelSlice::Usize(&[2]);
        receiver.update(probabilities, labels).unwrap();
        let expected = receiver.compute();

        let reverse_plan =
            ProbabilityPlan::new(&["ece", "top_k_accuracy_2", "brier_score"], 3, 15).unwrap();
        let mut reverse = reverse_plan.new_stats().unwrap();
        reverse.update(probabilities, labels).unwrap();
        let source_scores = reverse.compute();
        receiver.merge(&reverse).unwrap();
        assert_eq!(reverse.compute(), source_scores);
        assert_eq!(receiver.compute(), expected);

        let different_classes =
            ProbabilityPlan::new(&["brier_score", "ece", "top_k_accuracy_2"], 4, 15).unwrap();
        let different_bins =
            ProbabilityPlan::new(&["brier_score", "ece", "top_k_accuracy_2"], 3, 10).unwrap();
        let different_k =
            ProbabilityPlan::new(&["brier_score", "ece", "top_k_accuracy_1"], 3, 15).unwrap();
        let different_metrics =
            ProbabilityPlan::new(&["brier_score", "top_k_accuracy_2", "log_loss"], 3, 15).unwrap();
        assert!(matches!(
            receiver.merge(&different_classes.new_stats().unwrap()),
            Err(ProbabilityError::IncompatibleClasses)
        ));
        assert!(matches!(
            receiver.merge(&different_bins.new_stats().unwrap()),
            Err(ProbabilityError::IncompatibleCalibrationBins)
        ));
        for plan in [different_k, different_metrics] {
            assert!(matches!(
                receiver.merge(&plan.new_stats().unwrap()),
                Err(ProbabilityError::IncompatibleMetrics)
            ));
        }
        assert_eq!(receiver.compute(), expected);

        let mut no_calibration = ProbabilityPlan::new(&["log_loss"], 3, 15)
            .unwrap()
            .new_stats()
            .unwrap();
        let other_bins_unused = ProbabilityPlan::new(&["log_loss"], 3, 100)
            .unwrap()
            .new_stats()
            .unwrap();
        no_calibration.merge(&other_bins_unused).unwrap();
    }

    #[test]
    fn count_overflow_leaves_large_merged_state_intact() {
        let plan = ProbabilityPlan::new(&["ece", "top_k_accuracy_1"], 2, 4).unwrap();
        let labels = LabelSlice::Usize(&[0]);
        let probabilities = FloatSlice::F64(&[1.0, 0.0]);
        let mut power = plan.new_stats().unwrap();
        power.update(probabilities, labels).unwrap();
        let mut combined = plan.new_stats().unwrap();
        for bit in 0..64 {
            combined.merge(&power).unwrap();
            if bit < 63 {
                let mut next = plan.new_stats().unwrap();
                next.merge(&power).unwrap();
                next.merge(&power).unwrap();
                power = next;
            }
        }

        assert_eq!(combined.data.count, u64::MAX);
        assert_eq!(combined.compute()[0].1, 0.0);
        assert_eq!(combined.compute()[1].1, 1.0);
        assert!(matches!(
            combined.merge(&power),
            Err(ProbabilityError::CountOverflow)
        ));
        assert!(matches!(
            combined.update(probabilities, labels),
            Err(ProbabilityError::CountOverflow)
        ));
        assert_eq!(combined.data.count, u64::MAX);
        assert_scores(&combined.compute(), &[0.0, 1.0]);
    }

    #[test]
    fn seeded_rows_agree_with_independent_sorted_oracle_across_batch_and_merge_orders() {
        let (rows, classes, bins) = (1009, 13, 17);
        let plan = ProbabilityPlan::new(&METRICS, classes, bins).unwrap();
        let (matrix, labels) = random_rows(rows, classes);
        let expected = reference_scores(&matrix, &labels, classes, bins);
        let one_shot = plan
            .evaluate(FloatSlice::F64(&matrix), LabelSlice::Usize(&labels))
            .unwrap();
        assert_scores(&one_shot, &expected);

        let mut parts = Vec::new();
        let mut stream = plan.new_stats().unwrap();
        let mut start = 0;
        for batch_len in [1, 31, 127, 2, 298, 550] {
            let end = start + batch_len;
            let batch = FloatSlice::F64(&matrix[start * classes..end * classes]);
            let labels = LabelSlice::Usize(&labels[start..end]);
            let mut part = plan.new_stats().unwrap();
            part.update(batch, labels).unwrap();
            parts.push(part);
            stream.update(batch, labels).unwrap();
            start = end;
        }
        assert_eq!(start, rows);
        assert_scores(&stream.compute(), &expected);
        let mut reverse = plan.new_stats().unwrap();
        let mut forward = plan.new_stats().unwrap();
        for part in &parts {
            forward.merge(part).unwrap();
        }
        for part in parts.iter().rev() {
            reverse.merge(part).unwrap();
        }
        assert_scores(&reverse.compute(), &expected);
        assert_scores(&forward.compute(), &expected);
        assert_eq!(reverse.compute(), reverse.compute());

        let f32_matrix: Vec<f32> = matrix.iter().map(|&value| value as f32).collect();
        let converted: Vec<f64> = f32_matrix.iter().copied().map(f64::from).collect();
        let f32_expected = reference_scores(&converted, &labels, classes, bins);
        let scores = plan
            .evaluate(FloatSlice::F32(&f32_matrix), LabelSlice::Usize(&labels))
            .unwrap();
        assert_scores(&scores, &f32_expected);
        for ((metric, score), (_, baseline)) in scores.iter().zip(&one_shot) {
            assert!(
                (score - baseline).abs() <= 2e-8,
                "{metric}: {score} vs {baseline}"
            );
        }
    }

    fn assert_scores(actual: &[(String, f64)], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for ((metric, actual), expected) in actual.iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 1e-14 + 1e-12 * expected.abs(),
                "{metric}: {actual} vs {expected}",
            );
        }
    }

    fn random_rows(rows: usize, classes: usize) -> (Vec<f64>, Vec<usize>) {
        let mut seed = 0xD6E8_FEB8_6659_FD93_u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            seed >> 32
        };
        let mut weights = vec![0; classes];
        let mut matrix = Vec::with_capacity(rows * classes);
        let mut labels = Vec::with_capacity(rows);
        for _ in 0..rows {
            weights.fill_with(&mut draw);
            let denominator = weights.iter().sum::<u64>() as f64;
            matrix.extend(weights.iter().map(|&weight| weight as f64 / denominator));
            labels.push(draw() as usize % classes);
        }
        (matrix, labels)
    }

    fn reference_scores(matrix: &[f64], labels: &[usize], classes: usize, bins: usize) -> [f64; 6] {
        let mut log_loss = 0.0;
        let mut brier = 0.0;
        let mut calibration = vec![Vec::new(); bins];
        let mut top_k = [0; 3];
        let edges: Vec<f64> = (1..bins).map(|bin| bin as f64 / bins as f64).collect();
        for (row, &reference) in matrix.chunks_exact(classes).zip(labels) {
            log_loss -= row[reference].max(2.0_f64.powi(-52)).ln();
            let mut one_hot = vec![0.0; classes];
            one_hot[reference] = 1.0;
            brier += row
                .iter()
                .zip(one_hot)
                .map(|(p, y)| (p - y).powi(2))
                .sum::<f64>();
            let mut order: Vec<_> = (0..classes).collect();
            order.sort_by(|&left, &right| row[right].total_cmp(&row[left]).then(right.cmp(&left)));
            let confidence = row[order[0]];
            let bin = edges
                .iter()
                .position(|edge| confidence < *edge)
                .unwrap_or(bins - 1);
            calibration[bin].push((confidence, order[0] == reference));
            for (index, hits) in top_k.iter_mut().enumerate() {
                *hits += u32::from(order[..=index].contains(&reference));
            }
        }
        let count = labels.len() as f64;
        let ece = calibration
            .iter()
            .filter(|bin| !bin.is_empty())
            .map(|bin| {
                let size = bin.len() as f64;
                let confidence = bin.iter().map(|(probability, _)| probability).sum::<f64>() / size;
                let accuracy = bin.iter().filter(|(_, correct)| *correct).count() as f64 / size;
                size / count * (accuracy - confidence).abs()
            })
            .sum::<f64>();
        [
            f64::from(top_k[2]) / count,
            ece,
            log_loss / count,
            f64::from(top_k[0]) / count,
            brier / count,
            f64::from(top_k[1]) / count,
        ]
    }
}
