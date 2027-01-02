//! Shared sufficient statistics for scalar regression.

use std::{error::Error, fmt};

use crate::float_input::FloatSlice;

mod expanded;
mod pearson;
mod percentage;
mod unweighted;

use expanded::ExpandedStats;
use percentage::ExpansionNeeds;

#[derive(Debug, PartialEq, Eq)]
pub enum RegressionError {
    EmptyMetrics,
    UnknownMetric(String),
    DuplicateMetric(&'static str),
    LengthMismatch {
        predictions: usize,
        references: usize,
    },
    WeightLengthMismatch {
        weights: usize,
        observations: usize,
    },
    InvalidWeight(usize),
    IncompatibleState,
    NonFiniteInput {
        input: &'static str,
        index: usize,
    },
    ResidualOverflow(usize),
    StatisticOverflow(&'static str),
    CountOverflow,
}

impl fmt::Display for RegressionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMetrics => formatter.write_str("at least one regression metric is required"),
            Self::UnknownMetric(name) => write!(formatter, "unknown regression metric {name:?}"),
            Self::DuplicateMetric(name) => {
                write!(formatter, "duplicate regression metric {name:?}")
            }
            Self::LengthMismatch {
                predictions,
                references,
            } => write!(
                formatter,
                "predictions and references must have the same length ({predictions} != {references})"
            ),
            Self::WeightLengthMismatch {
                weights,
                observations,
            } => write!(
                formatter,
                "sample_weight must have the same length as the observations ({weights} != {observations})"
            ),
            Self::InvalidWeight(index) => {
                write!(formatter, "sample_weight[{index}] must be finite and nonnegative")
            }
            Self::IncompatibleState => formatter.write_str(
                "incompatible regression states: match weight modes and retain the receiver's required statistics",
            ),
            Self::NonFiniteInput { input, index } => {
                write!(formatter, "{input}[{index}] must be finite")
            }
            Self::ResidualOverflow(index) => {
                write!(formatter, "residual overflow at index {index}")
            }
            Self::StatisticOverflow(name) => {
                write!(formatter, "{name} overflow in regression statistics")
            }
            Self::CountOverflow => formatter.write_str("regression observation count overflow"),
        }
    }
}

impl Error for RegressionError {}

#[derive(Clone, Copy, Debug)]
#[repr(u8)]
enum Metric {
    Mae,
    Mse,
    Rmse,
    R2,
    ExplainedVariance,
    MeanError,
    MaxError,
    Mape,
    Pearson,
}

impl Metric {
    const fn bit(self) -> u16 {
        1 << (self as u8)
    }
}

const METRICS: [(Metric, &str); 9] = [
    (Metric::Mae, "mae"),
    (Metric::Mse, "mse"),
    (Metric::Rmse, "rmse"),
    (Metric::R2, "r2"),
    (Metric::ExplainedVariance, "explained_variance"),
    (Metric::MeanError, "mean_error"),
    (Metric::MaxError, "max_error"),
    (Metric::Mape, "mape"),
    (Metric::Pearson, "pearson"),
];

const EXTENDED_METRICS: u16 = Metric::MaxError.bit() | Metric::Mape.bit() | Metric::Pearson.bit();

#[derive(Clone, Copy, PartialEq, Eq)]
struct Needs {
    absolute: bool,
    squared: bool,
    signed: bool,
    reference_moment: bool,
    residual_moment: bool,
}

impl Needs {
    const ALL: Self = Self {
        absolute: true,
        squared: true,
        signed: true,
        reference_moment: true,
        residual_moment: true,
    };

    const fn from_metrics(selected: u16) -> Self {
        Self {
            absolute: selected & Metric::Mae.bit() != 0,
            squared: selected & (Metric::Mse.bit() | Metric::Rmse.bit() | Metric::R2.bit()) != 0,
            signed: selected & Metric::MeanError.bit() != 0,
            reference_moment: selected & (Metric::R2.bit() | Metric::ExplainedVariance.bit()) != 0,
            residual_moment: selected & Metric::ExplainedVariance.bit() != 0,
        }
    }
}

/// A metric selection in result order. It collects only needed statistics for one-shot evaluation.
#[derive(Debug)]
pub struct RegressionPlan {
    metrics: Vec<(Metric, &'static str)>,
    selected: u16,
}

impl RegressionPlan {
    pub fn new(metrics: &[&str]) -> Result<Self, RegressionError> {
        if metrics.is_empty() {
            return Err(RegressionError::EmptyMetrics);
        }
        let mut plan = Self {
            metrics: Vec::with_capacity(metrics.len().min(METRICS.len())),
            selected: 0,
        };
        for &name in metrics {
            let (metric, name) = METRICS
                .iter()
                .copied()
                .find(|&(_, known)| known == name)
                .ok_or_else(|| RegressionError::UnknownMetric(name.to_owned()))?;
            if plan.selected & metric.bit() != 0 {
                return Err(RegressionError::DuplicateMetric(name));
            }
            plan.selected |= metric.bit();
            plan.metrics.push((metric, name));
        }
        Ok(plan)
    }

    pub fn evaluate(
        &self,
        predictions: FloatSlice<'_>,
        references: FloatSlice<'_>,
    ) -> Result<Vec<(&'static str, f64)>, RegressionError> {
        if let Some(kernel) = unweighted::ErrorKernel::for_metrics(self.selected) {
            return kernel.evaluate(self, predictions, references);
        }
        if self.selected & EXTENDED_METRICS != 0 {
            return self.evaluate_expanded(predictions, references, None);
        }
        let stats =
            RegressionStats::batch(predictions, references, Needs::from_metrics(self.selected))?;
        Ok(self.compute(&stats))
    }

    pub fn evaluate_weighted(
        &self,
        predictions: FloatSlice<'_>,
        references: FloatSlice<'_>,
        sample_weight: FloatSlice<'_>,
    ) -> Result<Vec<(&'static str, f64)>, RegressionError> {
        self.evaluate_expanded(predictions, references, Some(sample_weight))
    }

    fn evaluate_expanded(
        &self,
        predictions: FloatSlice<'_>,
        references: FloatSlice<'_>,
        sample_weight: Option<FloatSlice<'_>>,
    ) -> Result<Vec<(&'static str, f64)>, RegressionError> {
        let stats = ExpandedStats::batch(
            predictions,
            references,
            sample_weight,
            ExpansionNeeds::from_metrics(self.selected),
        )?;
        Ok(self.compute_expanded(&stats))
    }

    fn compute_expanded(&self, stats: &ExpandedStats) -> Vec<(&'static str, f64)> {
        self.metrics
            .iter()
            .map(|&(metric, name)| (name, stats.score(metric)))
            .collect()
    }

    /// Score legacy statistics. Extended statistics are unavailable in this state
    /// and yield NaN. Use a `RegressionAccumulator` for the extended metrics.
    pub fn compute(&self, stats: &RegressionStats) -> Vec<(&'static str, f64)> {
        let count = stats.count as f64;
        let squared = stats.squared.total();
        let mse = squared / count;
        self.metrics
            .iter()
            .map(|&(metric, name)| {
                let score = if stats.count == 0 {
                    f64::NAN
                } else {
                    match metric {
                        Metric::Mae => stats.absolute.total() / count,
                        Metric::Mse => mse,
                        Metric::Rmse => mse.sqrt(),
                        Metric::R2 if stats.count < 2 => f64::NAN,
                        Metric::R2 => {
                            variance_score(squared, !stats.nonzero_residual, stats.reference)
                        }
                        Metric::ExplainedVariance => variance_score(
                            stats.residual.squared.total(),
                            !stats.residual.varied,
                            stats.reference,
                        ),
                        Metric::MeanError => stats.signed.total() / count,
                        Metric::MaxError | Metric::Mape | Metric::Pearson => f64::NAN,
                    }
                };
                (name, score)
            })
            .collect()
    }
}

/// Streaming regression scores with transactional updates and merges.
///
/// Unweighted states can retain the legacy statistics or all nine metrics.
/// Weighted states retain all nine metrics. The first update with positive
/// support establishes the weight mode.
#[derive(Debug)]
pub struct RegressionAccumulator {
    state: AccumulatorState,
}

#[derive(Debug)]
enum AccumulatorState {
    Legacy(RegressionStats),
    Extended(Box<ExpandedStats>),
    Weighted(Box<ExpandedStats>),
}

impl RegressionAccumulator {
    pub fn new(plan: &RegressionPlan, extended: bool) -> Self {
        let state = if extended || plan.selected & EXTENDED_METRICS != 0 {
            AccumulatorState::Extended(Box::default())
        } else {
            AccumulatorState::Legacy(RegressionStats::default())
        };
        Self { state }
    }

    pub fn update(
        &mut self,
        predictions: FloatSlice<'_>,
        references: FloatSlice<'_>,
        sample_weight: Option<FloatSlice<'_>>,
    ) -> Result<(), RegressionError> {
        use AccumulatorState::{Extended, Legacy, Weighted};
        if sample_weight.is_none() {
            return match &mut self.state {
                Legacy(stats) => stats.update(predictions, references),
                Extended(stats) => stats.merge(&ExpandedStats::batch(
                    predictions,
                    references,
                    None,
                    ExpansionNeeds::ALL,
                )?),
                Weighted(_) if predictions.is_empty() && references.is_empty() => Ok(()),
                Weighted(_) => Err(RegressionError::IncompatibleState),
            };
        }

        let batch =
            ExpandedStats::batch(predictions, references, sample_weight, ExpansionNeeds::ALL)?;
        if batch.is_empty() {
            return Ok(());
        }
        let empty = self.is_empty();
        match &mut self.state {
            Weighted(stats) => stats.merge(&batch),
            _ if empty => {
                self.state = Weighted(Box::new(batch));
                Ok(())
            }
            _ => Err(RegressionError::IncompatibleState),
        }
    }

    pub fn merge(&mut self, other: &Self) -> Result<(), RegressionError> {
        use AccumulatorState::{Extended, Legacy, Weighted};
        if other.is_empty() {
            return Ok(());
        }
        let empty = self.is_empty();
        match (&mut self.state, &other.state) {
            (Legacy(receiver), Legacy(source)) => receiver.merge(source),
            (Legacy(receiver), Extended(source)) => receiver.merge(&source.core),
            (Extended(receiver), Extended(source)) | (Weighted(receiver), Weighted(source)) => {
                receiver.merge(source)
            }
            (_, Weighted(source)) if empty => {
                self.state = Weighted(source.clone());
                Ok(())
            }
            _ => Err(RegressionError::IncompatibleState),
        }
    }

    pub fn compute(
        &self,
        plan: &RegressionPlan,
    ) -> Result<Vec<(&'static str, f64)>, RegressionError> {
        match &self.state {
            AccumulatorState::Legacy(stats)
                if stats.count == 0 || plan.selected & EXTENDED_METRICS == 0 =>
            {
                Ok(plan.compute(stats))
            }
            AccumulatorState::Legacy(_) => Err(RegressionError::IncompatibleState),
            AccumulatorState::Extended(stats) | AccumulatorState::Weighted(stats) => {
                Ok(plan.compute_expanded(stats))
            }
        }
    }

    fn is_empty(&self) -> bool {
        match &self.state {
            AccumulatorState::Legacy(stats) => stats.count == 0,
            AccumulatorState::Extended(stats) | AccumulatorState::Weighted(stats) => {
                stats.is_empty()
            }
        }
    }
}

fn variance_score(numerator: f64, zero_numerator: bool, reference: CentralMoment) -> f64 {
    if zero_numerator {
        return 1.0;
    }
    if !reference.varied {
        return 0.0;
    }
    let denominator = reference.squared.total();
    if denominator == 0.0 {
        return f64::NAN;
    }
    1.0 - numerator / denominator
}

const MOMENT_BLOCK_SIZE: usize = 256;

/// All statistics needed by any regression plan, with no retained observations.
#[derive(Clone, Copy, Debug, Default)]
pub struct RegressionStats {
    count: u64,
    absolute: Sum,
    squared: Sum,
    signed: Sum,
    reference: CentralMoment,
    residual: CentralMoment,
    nonzero_residual: bool,
}

impl RegressionStats {
    /// Add a batch atomically. A failed operation leaves the receiver unchanged.
    pub fn update(
        &mut self,
        predictions: FloatSlice<'_>,
        references: FloatSlice<'_>,
    ) -> Result<(), RegressionError> {
        let batch = Self::batch(predictions, references, Needs::ALL)?;
        self.merge(&batch)
    }

    /// Add all source observations without changing the source.
    pub fn merge(&mut self, other: &Self) -> Result<(), RegressionError> {
        if other.count == 0 {
            return Ok(());
        }
        if self.count == 0 {
            *self = *other;
            return Ok(());
        }
        let count = self
            .count
            .checked_add(other.count)
            .ok_or(RegressionError::CountOverflow)?;
        let other_share = other.count as f64 / count as f64;
        let pair_weight = self.count as f64 * other_share;
        let mut merged = *self;
        merged.count = count;
        merged.absolute.merge(other.absolute);
        merged.squared.merge(other.squared);
        merged.signed.merge(other.signed);
        merged
            .reference
            .merge(other.reference, other_share, pair_weight);
        merged
            .residual
            .merge(other.residual, other_share, pair_weight);
        merged.nonzero_residual |= other.nonzero_residual;
        merged.check()?;
        *self = merged;
        Ok(())
    }

    fn batch(
        predictions: FloatSlice<'_>,
        references: FloatSlice<'_>,
        needs: Needs,
    ) -> Result<Self, RegressionError> {
        let size = predictions.len();
        if size != references.len() {
            return Err(RegressionError::LengthMismatch {
                predictions: size,
                references: references.len(),
            });
        }
        let count = u64::try_from(size).map_err(|_| RegressionError::CountOverflow)?;
        use FloatSlice::{F32, F64};
        let mut batch = match (predictions, references) {
            (F32(p), F32(r)) => Self::collect_dispatch(p, r, needs)?,
            (F32(p), F64(r)) => Self::collect_dispatch(p, r, needs)?,
            (F64(p), F32(r)) => Self::collect_dispatch(p, r, needs)?,
            (F64(p), F64(r)) => Self::collect_dispatch(p, r, needs)?,
        };
        batch.count = count;
        batch.check()?;
        Ok(batch)
    }

    fn collect<P: Copy + Into<f64>, R: Copy + Into<f64>>(
        predictions: &[P],
        references: &[R],
        needs: Needs,
    ) -> Result<Self, RegressionError> {
        let mut batch = Self::default();
        for (index, (&prediction, &reference)) in predictions.iter().zip(references).enumerate() {
            let prediction = prediction.into();
            let reference = reference.into();
            let residual = Self::checked_residual(prediction, reference, index)?;
            if needs.absolute {
                batch.absolute.add(residual.abs());
            }
            if needs.signed {
                batch.signed.add(residual);
            }
            if needs.squared {
                batch.squared.add(residual * residual);
                batch.nonzero_residual |= residual != 0.0;
            }
            if needs.reference_moment || needs.residual_moment {
                let share = 1.0 / (index + 1) as f64;
                let old_share = index as f64 * share;
                if needs.reference_moment {
                    batch.reference.add(reference, index, share, old_share);
                }
                if needs.residual_moment {
                    batch.residual.add(residual, index, share, old_share);
                }
            }
        }
        Ok(batch)
    }

    fn collect_dispatch<P: Copy + Into<f64>, R: Copy + Into<f64>>(
        predictions: &[P],
        references: &[R],
        needs: Needs,
    ) -> Result<Self, RegressionError> {
        if predictions.len() >= MOMENT_BLOCK_SIZE {
            if needs == Needs::ALL {
                return Self::collect_blocked::<true, true, true, _, _>(
                    predictions,
                    references,
                    needs,
                );
            }
            if needs.reference_moment && !needs.absolute && !needs.signed {
                return match (needs.squared, needs.residual_moment) {
                    (true, false) => Self::collect_blocked::<false, true, false, _, _>(
                        predictions,
                        references,
                        needs,
                    ),
                    (false, true) => Self::collect_blocked::<false, false, true, _, _>(
                        predictions,
                        references,
                        needs,
                    ),
                    (true, true) => Self::collect_blocked::<false, true, true, _, _>(
                        predictions,
                        references,
                        needs,
                    ),
                    (false, false) => {
                        unreachable!("a legacy reference moment needs R² or explained variance")
                    }
                };
            }
        }
        Self::collect(predictions, references, needs)
    }

    #[inline]
    fn checked_residual(
        prediction: f64,
        reference: f64,
        index: usize,
    ) -> Result<f64, RegressionError> {
        if !prediction.is_finite() {
            return Err(RegressionError::NonFiniteInput {
                input: "predictions",
                index,
            });
        }
        if !reference.is_finite() {
            return Err(RegressionError::NonFiniteInput {
                input: "references",
                index,
            });
        }
        let residual = prediction - reference;
        if !residual.is_finite() {
            return Err(RegressionError::ResidualOverflow(index));
        }
        Ok(residual)
    }

    fn moments_within_blocked_range(&self) -> bool {
        // Near the limits, regrouping can change IEEE underflow and overflow.
        // Use the original observation order when a nonzero square sum is
        // near those limits, including variation whose squares rounded to zero.
        fn safe(squares: f64, varied: bool) -> bool {
            !varied || (1e-250..=1e250).contains(&squares)
        }
        safe(self.squared.total(), self.nonzero_residual)
            && safe(self.reference.squared.total(), self.reference.varied)
            && safe(self.residual.squared.total(), self.residual.varied)
    }

    // Keep block scratch storage off the scalar paths.
    #[inline(never)]
    fn collect_blocked<
        const ALL: bool,
        const SQUARED: bool,
        const RESIDUAL: bool,
        P: Copy + Into<f64>,
        R: Copy + Into<f64>,
    >(
        predictions: &[P],
        references: &[R],
        needs: Needs,
    ) -> Result<Self, RegressionError> {
        let mut batch = Self::default();
        for (block, (p, r)) in predictions
            .chunks(MOMENT_BLOCK_SIZE)
            .zip(references.chunks(MOMENT_BLOCK_SIZE))
            .enumerate()
        {
            let (reference, residual) = batch.block_moments::<ALL, SQUARED, RESIDUAL, _, _>(
                p,
                r,
                block * MOMENT_BLOCK_SIZE,
            )?;
            let previous = batch.count;
            let block_count = p.len() as u64;
            // The caller checked the count of the complete batch.
            batch.count += block_count;
            if previous == 0 {
                batch.reference = reference;
                if RESIDUAL {
                    batch.residual = residual;
                }
            } else {
                let share = block_count as f64 / batch.count as f64;
                let pair_weight = previous as f64 * share;
                batch.reference.merge(reference, share, pair_weight);
                if RESIDUAL {
                    batch.residual.merge(residual, share, pair_weight);
                }
            }
        }
        if !batch.moments_within_blocked_range() || batch.check().is_err() {
            return Self::collect(predictions, references, needs);
        }
        Ok(batch)
    }

    fn block_moments<
        const ALL: bool,
        const SQUARED: bool,
        const RESIDUAL: bool,
        P: Copy + Into<f64>,
        R: Copy + Into<f64>,
    >(
        &mut self,
        predictions: &[P],
        references: &[R],
        base: usize,
    ) -> Result<(CentralMoment, CentralMoment), RegressionError> {
        // Anchor before computing the two-pass mean and centered sum of
        // squares so large common offsets never enter the reduction.
        let reference_anchor = references[0].into();
        let residual_anchor = if RESIDUAL {
            Self::checked_residual(predictions[0].into(), reference_anchor, base)?
        } else {
            0.0
        };
        let mut reference_shifted = [0.0; MOMENT_BLOCK_SIZE];
        let mut residual_shifted = [0.0; MOMENT_BLOCK_SIZE];
        let mut reference_varied = false;
        let mut residual_varied = false;
        let mut reference_sum = 0.0;
        let mut residual_sum = 0.0;
        for (index, ((&prediction, &reference), (shifted_y, shifted_e))) in predictions
            .iter()
            .zip(references)
            .zip(reference_shifted.iter_mut().zip(&mut residual_shifted))
            .enumerate()
        {
            let reference = reference.into();
            let residual = Self::checked_residual(prediction.into(), reference, base + index)?;
            // Keep the compensated error sums in observation order across
            // blocks, especially the signed sum under severe cancellation.
            if ALL {
                self.absolute.add(residual.abs());
                self.signed.add(residual);
            }
            if SQUARED {
                self.squared.add(residual * residual);
                self.nonzero_residual |= residual != 0.0;
            }
            *shifted_y = reference - reference_anchor;
            reference_sum += *shifted_y;
            reference_varied |= *shifted_y != 0.0;
            if RESIDUAL {
                *shifted_e = residual - residual_anchor;
                residual_sum += *shifted_e;
                residual_varied |= *shifted_e != 0.0;
            }
        }
        let n = predictions.len();
        let reciprocal = 1.0 / n as f64;
        let reference_offset = reference_sum * reciprocal;
        let residual_offset = residual_sum * reciprocal;
        let mut reference_squares = 0.0;
        let mut residual_squares = 0.0;
        for (&y, &e) in reference_shifted[..n].iter().zip(&residual_shifted[..n]) {
            let y = y - reference_offset;
            reference_squares += y * y;
            if RESIDUAL {
                let e = e - residual_offset;
                residual_squares += e * e;
            }
        }
        let reference = CentralMoment {
            anchor: reference_anchor,
            offset: reference_offset,
            squared: Sum {
                main: reference_squares,
                correction: 0.0,
            },
            varied: reference_varied,
        };
        let residual = CentralMoment {
            anchor: residual_anchor,
            offset: residual_offset,
            squared: Sum {
                main: residual_squares,
                correction: 0.0,
            },
            varied: residual_varied,
        };
        Ok((reference, residual))
    }

    fn check(&self) -> Result<(), RegressionError> {
        for (name, valid) in [
            ("absolute error sum", self.absolute.total().is_finite()),
            ("squared error sum", self.squared.total().is_finite()),
            ("signed error sum", self.signed.total().is_finite()),
            ("reference central moment", self.reference.is_finite()),
            ("residual central moment", self.residual.is_finite()),
        ] {
            if !valid {
                return Err(RegressionError::StatisticOverflow(name));
            }
        }
        Ok(())
    }
}

/// Neumaier summation retains small addends even across cancellation.
#[derive(Clone, Copy, Debug, Default)]
struct Sum {
    main: f64,
    correction: f64,
}

impl Sum {
    fn add(&mut self, value: f64) {
        let next = self.main + value;
        self.correction += if self.main.abs() >= value.abs() {
            (self.main - next) + value
        } else {
            (value - next) + self.main
        };
        self.main = next;
    }

    fn merge(&mut self, other: Self) {
        self.add(other.main);
        self.add(other.correction);
    }

    fn total(self) -> f64 {
        self.main + self.correction
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct CentralMoment {
    anchor: f64,
    offset: f64,
    squared: Sum,
    varied: bool,
}

impl CentralMoment {
    fn add(&mut self, value: f64, index: usize, share: f64, old_share: f64) {
        if index == 0 {
            self.anchor = value;
            return;
        }
        let shifted = value - self.anchor;
        let delta = shifted - self.offset;
        self.varied |= shifted != 0.0;
        self.offset += delta * share;
        self.squared.add((delta * old_share) * delta);
    }

    fn merge(&mut self, other: Self, share: f64, pair_weight: f64) {
        let anchor_delta = other.anchor - self.anchor;
        let delta = anchor_delta + (other.offset - self.offset);
        self.varied |= other.varied || anchor_delta != 0.0;
        self.offset += delta * share;
        self.squared.merge(other.squared);
        self.squared.add((delta * pair_weight) * delta);
    }

    fn is_finite(self) -> bool {
        self.offset.is_finite() && self.squared.total().is_finite()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use FloatSlice::{F32, F64};

    const ALL: &[&str] = &[
        "mae",
        "mse",
        "rmse",
        "r2",
        "explained_variance",
        "mean_error",
    ];

    fn close(actual: f64, expected: f64) {
        if expected.is_nan() {
            assert!(actual.is_nan(), "expected NaN, got {actual}");
        } else if actual != expected {
            assert!(
                (actual - expected).abs() <= 1e-12 + 1e-10 * expected.abs(),
                "expected {expected}, got {actual}"
            );
        }
    }

    fn scores_close(result: &[(&str, f64)], expected: &[f64]) {
        assert_eq!(result.len(), expected.len());
        for ((_, actual), &expected) in result.iter().zip(expected) {
            close(*actual, expected);
        }
    }

    #[test]
    fn hand_calculated_mixed_precision_and_order() {
        let plan = RegressionPlan::new(ALL).unwrap();
        let scores = plan
            .evaluate(F32(&[2.0, 1.0, 7.0]), F64(&[1.0, 2.0, 4.0]))
            .unwrap();
        assert_eq!(scores.iter().map(|pair| pair.0).collect::<Vec<_>>(), ALL);
        scores_close(
            &scores,
            &[
                5.0 / 3.0,
                11.0 / 3.0,
                (11.0_f64 / 3.0).sqrt(),
                -19.0 / 14.0,
                -10.0 / 14.0,
                1.0,
            ],
        );
        let custom = RegressionPlan::new(&["mean_error", "mae"]).unwrap();
        assert_eq!(
            custom.evaluate(F64(&[-5.0]), F32(&[0.0])).unwrap(),
            vec![("mean_error", -5.0), ("mae", 5.0)],
        );
        assert_eq!(
            RegressionPlan::new(&[]).unwrap_err(),
            RegressionError::EmptyMetrics
        );
        assert_eq!(
            RegressionPlan::new(&["mae", "mae"]).unwrap_err(),
            RegressionError::DuplicateMetric("mae")
        );
        assert!(matches!(
            RegressionPlan::new(&["median_absolute_error"]),
            Err(RegressionError::UnknownMetric(_))
        ));
    }

    #[test]
    fn empty_singleton_and_constant_reference() {
        let plan = RegressionPlan::new(ALL).unwrap();
        scores_close(&plan.evaluate(F64(&[]), F64(&[])).unwrap(), &[f64::NAN; 6]);
        scores_close(
            &plan.evaluate(F64(&[0.0]), F64(&[2.0])).unwrap(),
            &[2.0, 4.0, 2.0, f64::NAN, 1.0, -2.0],
        );
        scores_close(
            &plan.evaluate(F64(&[5.0, 5.0]), F64(&[5.0, 5.0])).unwrap(),
            &[0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        );
        scores_close(
            &plan.evaluate(F64(&[4.0, 4.0]), F64(&[5.0, 5.0])).unwrap(),
            &[1.0, 1.0, 1.0, 0.0, 1.0, -1.0],
        );
        scores_close(
            &plan.evaluate(F64(&[4.0, 6.0]), F64(&[5.0, 5.0])).unwrap(),
            &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        );
        scores_close(
            &plan
                .evaluate(F64(&[1e-300, 1e-300]), F64(&[0.0, 0.0]))
                .unwrap(),
            &[1e-300, 0.0, 0.0, 0.0, 1.0, 1e-300],
        );
        let mut stats = RegressionStats::default();
        stats.update(F64(&[]), F64(&[])).unwrap();
        stats.merge(&RegressionStats::default()).unwrap();
        scores_close(&plan.compute(&stats), &[f64::NAN; 6]);
    }

    /// The small integer offsets and residuals make all these moments exact in i128.
    fn integer_oracle(references: &[i128], residuals: &[i128]) -> [f64; 6] {
        let n = references.len() as i128;
        let abs_sum = residuals.iter().map(|&x| x.abs()).sum::<i128>();
        let error_sum = residuals.iter().sum::<i128>();
        let error_sq = residuals.iter().map(|x| x * x).sum::<i128>();
        let reference_sum = references.iter().sum::<i128>();
        let reference_sq = references.iter().map(|x| x * x).sum::<i128>();
        let sst = n * reference_sq - reference_sum * reference_sum;
        let mse = error_sq as f64 / n as f64;
        [
            abs_sum as f64 / n as f64,
            mse,
            mse.sqrt(),
            (sst - n * error_sq) as f64 / sst as f64,
            (sst - (n * error_sq - error_sum * error_sum)) as f64 / sst as f64,
            error_sum as f64 / n as f64,
        ]
    }

    #[test]
    fn random_partitions_merges_and_large_offset_match_integer_oracle() {
        let plan = RegressionPlan::new(ALL).unwrap();
        let mut seed = 42u64;
        let mut draw = |bound: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) % bound
        };

        for n in [2, 17, 100, 1_003, 10_029] {
            let references: Vec<_> = (0..n).map(|_| draw(25) as i128).collect();
            let residuals: Vec<_> = (0..n).map(|_| draw(7) as i128 - 3).collect();
            let expected = integer_oracle(&references, &residuals);
            for offset in [0.0, 2.0_f64.powi(52)] {
                let predictions: Vec<_> = references
                    .iter()
                    .zip(&residuals)
                    .map(|(&reference, &residual)| offset + (reference + residual) as f64)
                    .collect();
                let references: Vec<_> = references
                    .iter()
                    .map(|&reference| offset + reference as f64)
                    .collect();
                scores_close(
                    &plan.evaluate(F64(&predictions), F64(&references)).unwrap(),
                    &expected,
                );
                let mut streamed = RegressionStats::default();
                let mut shards = Vec::new();
                let mut start = 0;
                while start < n {
                    let end = n.min(start + draw(73) as usize + 1);
                    let p = F64(&predictions[start..end]);
                    let r = F64(&references[start..end]);
                    streamed.update(p, r).unwrap();
                    let mut shard = RegressionStats::default();
                    shard.update(p, r).unwrap();
                    shards.push(shard);
                    start = end;
                }
                scores_close(&plan.compute(&streamed), &expected);
                while shards.len() > 1 {
                    shards = shards
                        .chunks(2)
                        .map(|pair| {
                            let mut merged = pair[pair.len() - 1];
                            if pair.len() > 1 {
                                merged.merge(&pair[0]).unwrap();
                            }
                            merged
                        })
                        .collect();
                }
                let mut merged = shards[0];
                scores_close(&plan.compute(&merged), &expected);
                merged.merge(&shards[0]).unwrap();
                scores_close(&plan.compute(&merged), &expected);
                scores_close(&plan.compute(&shards[0]), &expected);
            }
        }
    }

    #[test]
    fn mixed_magnitudes_preserve_signed_error() {
        let plan = RegressionPlan::new(ALL).unwrap();
        let mut stats = RegressionStats::default();
        stats.update(F64(&[1e150, 1.0]), F64(&[0.0; 2])).unwrap();
        stats.update(F64(&[-1e150]), F64(&[0.0])).unwrap();
        let expected = [
            2e150 / 3.0,
            2e300 / 3.0,
            (2e300_f64 / 3.0).sqrt(),
            0.0,
            0.0,
            1.0 / 3.0,
        ];
        scores_close(&plan.compute(&stats), &expected);
        scores_close(
            &plan
                .evaluate(F64(&[1e150, 1.0, -1e150]), F64(&[0.0; 3]))
                .unwrap(),
            &expected,
        );
    }

    #[test]
    fn long_stream_retains_small_terms() {
        let plan = RegressionPlan::new(ALL).unwrap();
        let mut stats = RegressionStats::default();
        let n = 1_000_001.0_f64;
        stats.update(F64(&[1e8]), F64(&[0.0])).unwrap();
        for _ in 0..1000 {
            stats.update(F64(&[1.0; 1000]), F64(&[0.0; 1000])).unwrap();
        }
        let mse = (1e16 + 1e6) / n;
        let expected = [(1e8 + 1e6) / n, mse, mse.sqrt(), 0.0, 0.0, (1e8 + 1e6) / n];
        scores_close(&plan.compute(&stats), &expected);
        assert_eq!(plan.compute(&stats)[1].1, mse);
    }

    #[test]
    fn invalid_inputs_and_merge_overflows_are_atomic() {
        let plan = RegressionPlan::new(ALL).unwrap();
        let mut stats = RegressionStats::default();
        stats.update(F64(&[2.0, 3.0]), F64(&[1.0, 3.0])).unwrap();
        let before = plan.compute(&stats);
        for (pred, reference) in [
            (vec![1.0, 2.0], vec![2.0]),
            (vec![1.0, f64::NAN], vec![2.0, 1.0]),
            (vec![1.0, 3.0], vec![2.0, f64::INFINITY]),
            (vec![1.0, f64::MAX], vec![2.0, -f64::MAX]),
            (vec![1.0, 1e200], vec![2.0, 1.0]),
            (vec![-1e200, 1e200], vec![-1e200, 1e200]),
        ] {
            assert!(stats.update(F64(&pred), F64(&reference)).is_err());
            assert_eq!(plan.compute(&stats), before);
        }
        let mae = RegressionPlan::new(&["mae"]).unwrap();
        assert_eq!(
            mae.evaluate(F64(&[1e200]), F64(&[0.0])).unwrap()[0].1,
            1e200
        );

        let mut near_limit = RegressionStats::default();
        near_limit
            .update(F64(&[1e154, 1e154]), F64(&[1.0, 1e154]))
            .unwrap();
        let before = plan.compute(&near_limit);
        let shard = near_limit;
        assert!(near_limit.merge(&shard).is_err());
        assert_eq!(plan.compute(&near_limit), before);

        let mut count_limit = RegressionStats::default();
        count_limit.update(F64(&[0.0]), F64(&[0.0])).unwrap();
        for _ in 0..63 {
            let shard = count_limit;
            count_limit.merge(&shard).unwrap();
        }
        let shard = count_limit;
        assert_eq!(
            count_limit.merge(&shard),
            Err(RegressionError::CountOverflow)
        );
        assert_eq!(count_limit.count, 1 << 63);
    }

    #[test]
    fn variance_ratio_retains_ieee_range_and_exposes_lost_variance() {
        let plan = RegressionPlan::new(&["r2", "explained_variance"]).unwrap();
        let scores = plan
            .evaluate(F64(&[1e100, -1e100]), F64(&[0.0, 1e-100]))
            .unwrap();
        scores_close(&scores, &[f64::NEG_INFINITY; 2]);
        let scores = plan
            .evaluate(F64(&[0.0, 0.0]), F64(&[0.0, 1e-200]))
            .unwrap();
        scores_close(&scores, &[f64::NAN; 2]);
        let scores = plan
            .evaluate(F64(&[0.0, 1e-200]), F64(&[0.0, 1e-200]))
            .unwrap();
        scores_close(&scores, &[1.0; 2]);
    }

    #[test]
    fn partial_blocks_match_scalar_moments_at_dispatch_boundaries() {
        for size in [255, 256, 257, 513] {
            let references: Vec<_> = (0..size)
                .map(|index| 2.0_f64.powi(40) + f64::from(index % 17 - 8) * 0.125)
                .collect();
            let predictions: Vec<_> = references
                .iter()
                .enumerate()
                .map(|(index, y)| y + (index % 7) as f64 * 0.015625)
                .collect();
            for metrics in [
                &["r2"][..],
                &["explained_variance"],
                &["explained_variance", "r2"],
            ] {
                let plan = RegressionPlan::new(metrics).unwrap();
                let needs = Needs::from_metrics(plan.selected);
                let mut scalar =
                    RegressionStats::collect(&predictions, &references, needs).unwrap();
                scalar.count = size as u64;
                let scalar = plan.compute(&scalar);
                let blocked = plan.evaluate(F64(&predictions), F64(&references)).unwrap();
                for ((name, value), (expected_name, expected)) in blocked.iter().zip(scalar) {
                    assert_eq!(*name, expected_name);
                    assert!(
                        (value - expected).abs() <= 2e-14,
                        "{size} {name}: {value} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn partial_blocks_replay_scalar_near_range_limits() {
        let plan = RegressionPlan::new(&["r2", "explained_variance"]).unwrap();
        let needs = Needs::from_metrics(plan.selected);
        let references = [1e-160, -1e-160].repeat(MOMENT_BLOCK_SIZE);
        let predictions = vec![0.0; references.len()];
        let ready = plan.evaluate(F64(&predictions), F64(&references)).unwrap();
        let mut scalar = RegressionStats::collect(&predictions, &references, needs).unwrap();
        scalar.count = references.len() as u64;
        let scalar = plan.compute(&scalar);
        assert_eq!(ready, scalar);
        let references = [f64::MAX * 0.25, -f64::MAX * 0.25].repeat(MOMENT_BLOCK_SIZE);
        assert_eq!(
            plan.evaluate(F64(&references), F64(&references)),
            Err(RegressionError::StatisticOverflow(
                "reference central moment"
            ))
        );
    }

    #[test]
    fn blocked_batch_keeps_serial_range_behavior() {
        let count = 2 * MOMENT_BLOCK_SIZE + 1;
        let predictions = vec![1e-200; count];
        let mut references = vec![0.0; count];
        references[count - 1] = 1e-200;
        let plan = RegressionPlan::new(ALL).unwrap();
        let blocked = plan.evaluate(F64(&predictions), F64(&references)).unwrap();
        let mut serial = RegressionStats::collect(&predictions, &references, Needs::ALL).unwrap();
        serial.count = count as u64;
        for ((metric, actual), (_, expected)) in blocked.into_iter().zip(plan.compute(&serial)) {
            assert_eq!(actual.to_bits(), expected.to_bits(), "{metric}");
        }

        references[count - 1] = 0.0;
        let overflowing = vec![1e154; count];
        assert_eq!(
            plan.evaluate(F64(&overflowing), F64(&references)),
            Err(RegressionError::StatisticOverflow("squared error sum")),
        );

        let mut targets = vec![-1e154; count];
        targets[count - 1] = 1e154;
        assert_eq!(
            plan.evaluate(F64(&targets), F64(&targets)),
            Err(RegressionError::StatisticOverflow(
                "reference central moment"
            )),
        );
    }
}
