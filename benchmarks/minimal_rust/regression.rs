//! Trusted, benchmark-only counterparts to the legacy and expanded regression collectors.
//! Keep production's one-shot dispatch and moment recurrences here so the native
//! comparison isolates validation, ordinary summation, and numerical range policy.

use evalrs_core::float_input::FloatSlice;

const BLOCK_SIZE: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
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

const METRICS: [(&str, Metric); 9] = [
    ("mae", Metric::Mae),
    ("mse", Metric::Mse),
    ("rmse", Metric::Rmse),
    ("r2", Metric::R2),
    ("explained_variance", Metric::ExplainedVariance),
    ("mean_error", Metric::MeanError),
    ("max_error", Metric::MaxError),
    ("mape", Metric::Mape),
    ("pearson", Metric::Pearson),
];
const EXTENDED: u16 = Metric::MaxError.bit() | Metric::Mape.bit() | Metric::Pearson.bit();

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

#[derive(Clone, Copy)]
struct ExpansionNeeds {
    base: Needs,
    max_error: bool,
    mape: bool,
    pearson: bool,
}

impl ExpansionNeeds {
    const fn from_metrics(selected: u16) -> Self {
        let pearson = selected & Metric::Pearson.bit() != 0;
        let mut base = Needs::from_metrics(selected);
        base.reference_moment |= pearson;
        Self {
            base,
            max_error: selected & Metric::MaxError.bit() != 0,
            mape: selected & Metric::Mape.bit() != 0,
            pearson,
        }
    }
}

pub struct MinimalRegression {
    metrics: Vec<(&'static str, Metric)>,
    selected: u16,
}

impl MinimalRegression {
    pub fn new(metrics: &[&str]) -> Self {
        let mut plan = Self {
            metrics: Vec::with_capacity(metrics.len().min(METRICS.len())),
            selected: 0,
        };
        for &name in metrics {
            let (name, metric) = METRICS
                .iter()
                .copied()
                .find(|&(key, _)| key == name)
                .unwrap();
            plan.metrics.push((name, metric));
            plan.selected |= metric.bit();
        }
        plan
    }

    pub fn evaluate(
        &self,
        predictions: FloatSlice<'_>,
        references: FloatSlice<'_>,
        weights: Option<FloatSlice<'_>>,
    ) -> Vec<(&'static str, f64)> {
        use FloatSlice::{F32, F64};
        if weights.is_none() {
            let data = match (predictions, references) {
                (F32(p), F32(y)) => ErrorTotals::collect(p, y, self.selected),
                (F32(p), F64(y)) => ErrorTotals::collect(p, y, self.selected),
                (F64(p), F32(y)) => ErrorTotals::collect(p, y, self.selected),
                (F64(p), F64(y)) => ErrorTotals::collect(p, y, self.selected),
            };
            if let Some(data) = data {
                let count = predictions.len() as f64;
                let mse = data.squared / count;
                return self
                    .metrics
                    .iter()
                    .map(|&(name, metric)| {
                        let score = if count == 0.0 {
                            f64::NAN
                        } else {
                            match metric {
                                Metric::Mae => data.absolute / count,
                                Metric::Mse => mse,
                                Metric::Rmse => mse.sqrt(),
                                Metric::MeanError => data.signed / count,
                                Metric::MaxError => data.maximum,
                                Metric::Mape => data.percentage / count,
                                _ => unreachable!("only narrow error profiles reach this path"),
                            }
                        };
                        (name, score)
                    })
                    .collect();
            }
        }
        if weights.is_none() && self.selected & EXTENDED == 0 {
            let needs = Needs::from_metrics(self.selected);
            let mut stats = match (predictions, references) {
                (F32(p), F32(y)) => Legacy::collect_dispatch(p, y, needs),
                (F32(p), F64(y)) => Legacy::collect_dispatch(p, y, needs),
                (F64(p), F32(y)) => Legacy::collect_dispatch(p, y, needs),
                (F64(p), F64(y)) => Legacy::collect_dispatch(p, y, needs),
            };
            stats.count = predictions.len() as u64;
            let denominator = stats.count as f64;
            let mse = stats.squared / denominator;
            return self
                .metrics
                .iter()
                .map(|&(name, metric)| (name, stats.score(metric, denominator, mse)))
                .collect();
        }

        let needs = ExpansionNeeds::from_metrics(self.selected);
        let stats = match (predictions, references) {
            (F32(p), F32(y)) => Expanded::collect_dispatch(p, y, weights, needs),
            (F32(p), F64(y)) => Expanded::collect_dispatch(p, y, weights, needs),
            (F64(p), F32(y)) => Expanded::collect_dispatch(p, y, weights, needs),
            (F64(p), F64(y)) => Expanded::collect_dispatch(p, y, weights, needs),
        };
        self.metrics
            .iter()
            .map(|&(name, metric)| (name, stats.score(metric)))
            .collect()
    }
}

const MAE: u16 = Metric::Mae.bit();
const MSE: u16 = Metric::Mse.bit();
const RMSE: u16 = Metric::Rmse.bit();
const SQUARED: u16 = MSE | RMSE;
const MEAN: u16 = Metric::MeanError.bit();
const MAX: u16 = Metric::MaxError.bit();
const MAPE: u16 = Metric::Mape.bit();
const ABSOLUTE_SIGNED: u16 = MAE | MEAN;
const ABSOLUTE: u16 = MAE | MAX | MAPE;

#[derive(Default)]
struct ErrorTotals {
    absolute: f64,
    squared: f64,
    signed: f64,
    maximum: f64,
    percentage: f64,
}

impl ErrorTotals {
    fn collect<P: Copy + Into<f64>, Y: Copy + Into<f64>>(
        predictions: &[P],
        references: &[Y],
        selected: u16,
    ) -> Option<Self> {
        let totals = match selected {
            MAE => Self::reduce::<MAE, _, _>(predictions, references),
            MSE | RMSE | SQUARED => Self::reduce::<SQUARED, _, _>(predictions, references),
            MEAN => Self::reduce::<MEAN, _, _>(predictions, references),
            MAX => {
                let bits = predictions
                    .iter()
                    .zip(references)
                    .map(|(&p, &y)| (p.into() - y.into()).abs().to_bits())
                    .max()
                    .unwrap_or(0);
                Self {
                    maximum: f64::from_bits(bits),
                    ..Self::default()
                }
            }
            MAPE => Self::reduce::<MAPE, _, _>(predictions, references),
            ABSOLUTE_SIGNED => Self::reduce::<ABSOLUTE_SIGNED, _, _>(predictions, references),
            ABSOLUTE => Self::reduce::<ABSOLUTE, _, _>(predictions, references),
            _ => return None,
        };
        Some(totals)
    }

    fn reduce<const METRICS: u16, P: Copy + Into<f64>, Y: Copy + Into<f64>>(
        predictions: &[P],
        references: &[Y],
    ) -> Self {
        let mut totals = Self::default();
        for (&p, &y) in predictions.iter().zip(references) {
            let reference = y.into();
            let residual = p.into() - reference;
            if METRICS & MAE != 0 {
                totals.absolute += residual.abs();
            }
            if METRICS & SQUARED != 0 {
                totals.squared += residual * residual;
            }
            if METRICS & MEAN != 0 {
                totals.signed += residual;
            }
            if METRICS & MAX != 0 {
                totals.maximum = totals.maximum.max(residual.abs());
            }
            if METRICS & MAPE != 0 {
                totals.percentage += residual.abs() / reference.abs().max(f64::EPSILON);
            }
        }
        totals
    }
}

#[derive(Clone, Copy, Default)]
struct Moment {
    anchor: f64,
    offset: f64,
    squared: f64,
    varied: bool,
}

impl Moment {
    fn add(&mut self, value: f64, first: bool, share: f64, pair_weight: f64) {
        if first {
            self.anchor = value;
            return;
        }
        let shifted = value - self.anchor;
        let delta = shifted - self.offset;
        self.varied |= shifted != 0.0;
        self.offset += delta * share;
        self.squared += (delta * pair_weight) * delta;
    }

    fn delta(self, other: Self) -> f64 {
        (other.anchor - self.anchor) + (other.offset - self.offset)
    }

    fn combine(&mut self, other: Self, share: f64, pair_weight: f64) {
        let anchor_delta = other.anchor - self.anchor;
        let delta = anchor_delta + (other.offset - self.offset);
        self.varied |= other.varied || anchor_delta != 0.0;
        self.offset += delta * share;
        self.squared += other.squared;
        self.squared += (delta * pair_weight) * delta;
    }
}

fn variance_score(numerator: f64, zero_numerator: bool, reference: Moment) -> f64 {
    if zero_numerator {
        1.0
    } else if !reference.varied {
        0.0
    } else if reference.squared == 0.0 {
        f64::NAN
    } else {
        1.0 - numerator / reference.squared
    }
}

#[derive(Default)]
struct Legacy {
    count: u64,
    absolute: f64,
    squared: f64,
    signed: f64,
    reference: Moment,
    residual: Moment,
    nonzero_residual: bool,
}

impl Legacy {
    fn collect_dispatch<P: Copy + Into<f64>, Y: Copy + Into<f64>>(
        predictions: &[P],
        references: &[Y],
        needs: Needs,
    ) -> Self {
        if predictions.len() >= BLOCK_SIZE {
            if needs == Needs::ALL {
                return Self::collect_blocked::<true, true, true, _, _>(predictions, references);
            }
            if needs.reference_moment && !needs.absolute && !needs.signed {
                return match (needs.squared, needs.residual_moment) {
                    (true, false) => {
                        Self::collect_blocked::<false, true, false, _, _>(predictions, references)
                    }
                    (false, true) => {
                        Self::collect_blocked::<false, false, true, _, _>(predictions, references)
                    }
                    (true, true) => {
                        Self::collect_blocked::<false, true, true, _, _>(predictions, references)
                    }
                    (false, false) => {
                        unreachable!("a legacy reference moment needs R² or explained variance")
                    }
                };
            }
        }
        Self::collect(predictions, references, needs)
    }

    fn collect<P: Copy + Into<f64>, Y: Copy + Into<f64>>(
        predictions: &[P],
        references: &[Y],
        needs: Needs,
    ) -> Self {
        let mut batch = Self::default();
        for (index, (&prediction, &reference)) in predictions.iter().zip(references).enumerate() {
            let reference = reference.into();
            let residual = prediction.into() - reference;
            if needs.absolute {
                batch.absolute += residual.abs();
            }
            if needs.signed {
                batch.signed += residual;
            }
            if needs.squared {
                batch.squared += residual * residual;
                batch.nonzero_residual |= residual != 0.0;
            }
            if needs.reference_moment || needs.residual_moment {
                let share = 1.0 / (index + 1) as f64;
                let pair_weight = index as f64 * share;
                if needs.reference_moment {
                    batch
                        .reference
                        .add(reference, index == 0, share, pair_weight);
                }
                if needs.residual_moment {
                    batch.residual.add(residual, index == 0, share, pair_weight);
                }
            }
        }
        batch
    }

    #[inline(never)]
    fn collect_blocked<
        const ALL: bool,
        const SQUARED: bool,
        const RESIDUAL: bool,
        P: Copy + Into<f64>,
        Y: Copy + Into<f64>,
    >(
        predictions: &[P],
        references: &[Y],
    ) -> Self {
        let mut batch = Self::default();
        for (p, y) in predictions
            .chunks(BLOCK_SIZE)
            .zip(references.chunks(BLOCK_SIZE))
        {
            let (reference, residual) = batch.block_moments::<ALL, SQUARED, RESIDUAL, _, _>(p, y);
            let previous = batch.count;
            let count = p.len() as u64;
            batch.count += count;
            if previous == 0 {
                batch.reference = reference;
                if RESIDUAL {
                    batch.residual = residual;
                }
            } else {
                let share = count as f64 / batch.count as f64;
                let pair_weight = previous as f64 * share;
                batch.reference.combine(reference, share, pair_weight);
                if RESIDUAL {
                    batch.residual.combine(residual, share, pair_weight);
                }
            }
        }
        batch
    }

    fn block_moments<
        const ALL: bool,
        const SQUARED: bool,
        const RESIDUAL: bool,
        P: Copy + Into<f64>,
        Y: Copy + Into<f64>,
    >(
        &mut self,
        predictions: &[P],
        references: &[Y],
    ) -> (Moment, Moment) {
        let reference_anchor = references[0].into();
        let residual_anchor = if RESIDUAL {
            predictions[0].into() - reference_anchor
        } else {
            0.0
        };
        let mut reference_shifted = [0.0; BLOCK_SIZE];
        let mut residual_shifted = [0.0; BLOCK_SIZE];
        let mut reference = BlockMoment::default();
        let mut residual = BlockMoment::default();
        for ((&p, &y), (shifted_y, shifted_e)) in predictions
            .iter()
            .zip(references)
            .zip(reference_shifted.iter_mut().zip(&mut residual_shifted))
        {
            let y = y.into();
            let e = p.into() - y;
            if ALL {
                self.absolute += e.abs();
                self.signed += e;
            }
            if SQUARED {
                self.squared += e * e;
                self.nonzero_residual |= e != 0.0;
            }
            *shifted_y = reference.shift(y, reference_anchor);
            if RESIDUAL {
                *shifted_e = residual.shift(e, residual_anchor);
            }
        }
        let n = predictions.len();
        let reciprocal = 1.0 / n as f64;
        let reference_offset = reference.sum * reciprocal;
        let residual_offset = residual.sum * reciprocal;
        for (&y, &e) in reference_shifted[..n].iter().zip(&residual_shifted[..n]) {
            let y = y - reference_offset;
            reference.squares += y * y;
            if RESIDUAL {
                let e = e - residual_offset;
                residual.squares += e * e;
            }
        }
        (
            reference.finish(reference_anchor, reference_offset),
            residual.finish(residual_anchor, residual_offset),
        )
    }

    fn score(&self, metric: Metric, denominator: f64, mse: f64) -> f64 {
        if self.count == 0 {
            return f64::NAN;
        }
        match metric {
            Metric::Mae => self.absolute / denominator,
            Metric::Mse => mse,
            Metric::Rmse => mse.sqrt(),
            Metric::R2 if self.count < 2 => f64::NAN,
            Metric::R2 => variance_score(self.squared, !self.nonzero_residual, self.reference),
            Metric::ExplainedVariance => {
                variance_score(self.residual.squared, !self.residual.varied, self.reference)
            }
            Metric::MeanError => self.signed / denominator,
            _ => unreachable!("extended metrics require expanded statistics"),
        }
    }
}

#[derive(Default)]
struct Extras {
    max_error: f64,
    mape: f64,
}

#[derive(Default)]
struct Expanded {
    core: Legacy,
    extras: Extras,
    pearson: Pearson,
    weight: f64,
    weighted: bool,
}

impl Expanded {
    fn collect_dispatch<P: Copy + Into<f64>, Y: Copy + Into<f64>>(
        predictions: &[P],
        references: &[Y],
        weights: Option<FloatSlice<'_>>,
        needs: ExpansionNeeds,
    ) -> Self {
        if weights.is_none() && needs.pearson && predictions.len() >= BLOCK_SIZE {
            return Self::collect_blocks(predictions, references, needs);
        }
        match weights {
            Some(FloatSlice::F32(w)) => Self::collect_weighted(predictions, references, w, needs),
            Some(FloatSlice::F64(w)) => Self::collect_weighted(predictions, references, w, needs),
            None => Self::collect::<false, _, _, _>(
                predictions,
                references,
                std::iter::repeat(1.0),
                needs,
            ),
        }
    }

    fn collect_weighted<P: Copy + Into<f64>, Y: Copy + Into<f64>, W: Copy + Into<f64>>(
        predictions: &[P],
        references: &[Y],
        weights: &[W],
        needs: ExpansionNeeds,
    ) -> Self {
        if needs.base.reference_moment && predictions.len() >= BLOCK_SIZE {
            return match (needs.pearson, needs.base.residual_moment) {
                (false, false) => weighted_centered::<false, false, _, _, _>(
                    predictions,
                    references,
                    weights,
                    needs,
                ),
                (false, true) => weighted_centered::<false, true, _, _, _>(
                    predictions,
                    references,
                    weights,
                    needs,
                ),
                (true, false) => weighted_centered::<true, false, _, _, _>(
                    predictions,
                    references,
                    weights,
                    needs,
                ),
                (true, true) => weighted_centered::<true, true, _, _, _>(
                    predictions,
                    references,
                    weights,
                    needs,
                ),
            };
        }
        Self::collect::<true, _, _, _>(
            predictions,
            references,
            weights.iter().copied().map(Into::into),
            needs,
        )
    }

    fn collect<
        const WEIGHTED: bool,
        P: Copy + Into<f64>,
        Y: Copy + Into<f64>,
        W: Iterator<Item = f64>,
    >(
        predictions: &[P],
        references: &[Y],
        weights: W,
        needs: ExpansionNeeds,
    ) -> Self {
        let mut batch = Self {
            weighted: WEIGHTED,
            ..Self::default()
        };
        let needs_moments = needs.base.reference_moment || needs.base.residual_moment;
        for ((&prediction, &reference), weight) in predictions.iter().zip(references).zip(weights) {
            let previous_weight = if WEIGHTED {
                if weight == 0.0 {
                    continue;
                }
                let previous_weight = if needs_moments { batch.weight } else { 0.0 };
                batch.weight += weight;
                previous_weight
            } else {
                0.0
            };
            let prediction = prediction.into();
            let reference = reference.into();
            let residual = prediction - reference;
            batch.add_errors::<WEIGHTED>(residual, reference, weight, needs);
            if needs_moments {
                batch.add_moments::<WEIGHTED>(
                    prediction,
                    reference,
                    residual,
                    needs,
                    previous_weight,
                    weight,
                );
            }
            batch.core.count += 1;
        }
        batch
    }

    #[inline]
    fn add_errors<const WEIGHTED: bool>(
        &mut self,
        residual: f64,
        reference: f64,
        weight: f64,
        needs: ExpansionNeeds,
    ) {
        let weighted_residual =
            if WEIGHTED && (needs.base.absolute || needs.base.signed || needs.base.squared) {
                residual * weight
            } else {
                residual
            };
        if needs.base.absolute {
            self.core.absolute += weighted_residual.abs();
        }
        if needs.base.signed {
            self.core.signed += weighted_residual;
        }
        if needs.base.squared {
            self.core.squared += weighted_residual * residual;
            self.core.nonzero_residual |= residual != 0.0;
        }
        let absolute = residual.abs();
        if needs.max_error {
            self.extras.max_error = self.extras.max_error.max(absolute);
        }
        if needs.mape {
            let term = absolute / reference.abs().max(f64::EPSILON);
            self.extras.mape += if WEIGHTED { weight * term } else { term };
        }
    }

    fn add_moments<const WEIGHTED: bool>(
        &mut self,
        prediction: f64,
        reference: f64,
        residual: f64,
        needs: ExpansionNeeds,
        previous_weight: f64,
        weight: f64,
    ) {
        let first = self.core.count == 0;
        let (share, pair_weight) = if WEIGHTED && !first {
            // Use the ordinary recurrence with the first positive-weight anchor.
            (
                weight / self.weight,
                weight * (previous_weight / self.weight),
            )
        } else {
            let share = 1.0 / (self.core.count + 1) as f64;
            (share, self.core.count as f64 * share)
        };
        if needs.pearson {
            let reference_delta = if first {
                0.0
            } else {
                (reference - self.core.reference.anchor) - self.core.reference.offset
            };
            self.pearson
                .add(prediction, reference_delta, first, share, pair_weight);
        }
        if needs.base.reference_moment {
            self.core
                .reference
                .add(reference, first, share, pair_weight);
        }
        if needs.base.residual_moment {
            self.core.residual.add(residual, first, share, pair_weight);
        }
    }

    fn score(&self, metric: Metric) -> f64 {
        if self.core.count == 0 {
            return f64::NAN;
        }
        let denominator = if self.weighted {
            self.weight
        } else {
            self.core.count as f64
        };
        match metric {
            Metric::MaxError => self.extras.max_error,
            Metric::Mape => self.extras.mape / denominator,
            Metric::Pearson => self.pearson.score(self.core.reference),
            _ => self
                .core
                .score(metric, denominator, self.core.squared / denominator),
        }
    }

    #[inline(never)]
    fn collect_blocks<P: Copy + Into<f64>, Y: Copy + Into<f64>>(
        predictions: &[P],
        references: &[Y],
        needs: ExpansionNeeds,
    ) -> Self {
        if needs.base.residual_moment {
            Self::collect_centered::<true, _, _>(predictions, references, needs)
        } else {
            Self::collect_centered::<false, _, _>(predictions, references, needs)
        }
    }

    fn collect_centered<const RESIDUAL: bool, P: Copy + Into<f64>, Y: Copy + Into<f64>>(
        predictions: &[P],
        references: &[Y],
        needs: ExpansionNeeds,
    ) -> Self {
        let mut batch = Self::default();
        for (p, y) in predictions
            .chunks(BLOCK_SIZE)
            .zip(references.chunks(BLOCK_SIZE))
        {
            let (pearson, reference, residual) = batch.block_moments::<RESIDUAL, _, _>(p, y, needs);
            let previous = batch.core.count;
            let count = p.len() as u64;
            batch.core.count += count;
            if previous == 0 {
                batch.pearson = pearson;
                batch.core.reference = reference;
                batch.core.residual = residual;
            } else {
                let share = count as f64 / batch.core.count as f64;
                let pair_weight = previous as f64 * share;
                let reference_delta = batch.core.reference.delta(reference);
                batch
                    .pearson
                    .combine(pearson, reference_delta, share, pair_weight);
                batch.core.reference.combine(reference, share, pair_weight);
                if RESIDUAL {
                    batch.core.residual.combine(residual, share, pair_weight);
                }
            }
        }
        batch
    }

    fn block_moments<const RESIDUAL: bool, P: Copy + Into<f64>, Y: Copy + Into<f64>>(
        &mut self,
        predictions: &[P],
        references: &[Y],
        needs: ExpansionNeeds,
    ) -> (Pearson, Moment, Moment) {
        let prediction_anchor = predictions[0].into();
        let reference_anchor = references[0].into();
        let residual_anchor = prediction_anchor - reference_anchor;
        let mut prediction = BlockMoment::default();
        let mut reference = BlockMoment::default();
        let mut residual = BlockMoment::default();
        let mut px = [0.0; BLOCK_SIZE];
        let mut yr = [0.0; BLOCK_SIZE];
        let mut er = [0.0; BLOCK_SIZE];
        for (i, (&p, &y)) in predictions.iter().zip(references).enumerate() {
            let p = p.into();
            let y = y.into();
            let e = p - y;
            self.add_errors::<false>(e, y, 1.0, needs);
            px[i] = prediction.shift(p, prediction_anchor);
            yr[i] = reference.shift(y, reference_anchor);
            if RESIDUAL {
                er[i] = residual.shift(e, residual_anchor);
            }
        }
        let size = predictions.len();
        let reciprocal = 1.0 / size as f64;
        let prediction_offset = prediction.sum * reciprocal;
        let reference_offset = reference.sum * reciprocal;
        let residual_offset = residual.sum * reciprocal;
        let mut covariance = 0.0;
        for ((&p, &y), &e) in px[..size].iter().zip(&yr[..size]).zip(&er[..size]) {
            let p = p - prediction_offset;
            let y = y - reference_offset;
            prediction.squares += p * p;
            reference.squares += y * y;
            covariance += p * y;
            if RESIDUAL {
                let e = e - residual_offset;
                residual.squares += e * e;
            }
        }
        (
            Pearson {
                prediction: prediction.finish(prediction_anchor, prediction_offset),
                covariance,
            },
            reference.finish(reference_anchor, reference_offset),
            residual.finish(residual_anchor, residual_offset),
        )
    }
}

#[derive(Default)]
struct Pearson {
    prediction: Moment,
    covariance: f64,
}

impl Pearson {
    fn add(
        &mut self,
        prediction: f64,
        reference_delta: f64,
        first: bool,
        share: f64,
        pair_weight: f64,
    ) {
        if first {
            self.prediction.anchor = prediction;
            return;
        }
        let shifted = prediction - self.prediction.anchor;
        let delta = shifted - self.prediction.offset;
        self.prediction.varied |= shifted != 0.0;
        self.prediction.offset += delta * share;
        self.prediction.squared += (delta * pair_weight) * delta;
        self.covariance += (delta * pair_weight) * reference_delta;
    }

    fn combine(&mut self, other: Self, reference_delta: f64, share: f64, pair_weight: f64) {
        let delta = self.prediction.delta(other.prediction);
        self.prediction
            .combine(other.prediction, share, pair_weight);
        self.covariance += other.covariance;
        self.covariance += (delta * pair_weight) * reference_delta;
    }

    fn score(&self, reference: Moment) -> f64 {
        if self.prediction.squared == 0.0 || reference.squared == 0.0 {
            return f64::NAN;
        }
        (self.covariance / self.prediction.squared.sqrt() / reference.squared.sqrt())
            .clamp(-1.0, 1.0)
    }
}

#[derive(Default)]
struct BlockMoment {
    sum: f64,
    squares: f64,
    varied: bool,
}

impl BlockMoment {
    fn shift(&mut self, value: f64, anchor: f64) -> f64 {
        let delta = value - anchor;
        self.sum += delta;
        self.varied |= delta != 0.0;
        delta
    }

    fn finish(self, anchor: f64, offset: f64) -> Moment {
        Moment {
            anchor,
            offset,
            squared: self.squares,
            varied: self.varied,
        }
    }
}
// Production's weighted blocks pack the positive support and choose the
// greatest individual weight as the local anchor. This trusted variant
// uses the same block merge with ordinary accumulation and no range replay.
const WEIGHTED_SQUARES_GROUP: usize = 32;

struct WeightedScratch {
    prediction: [f64; BLOCK_SIZE],
    reference: [f64; BLOCK_SIZE],
    residual: [f64; BLOCK_SIZE],
    weight: [f64; BLOCK_SIZE],
}

#[derive(Default)]
struct WeightedMoments {
    count: usize,
    weight: f64,
    reference: Moment,
    residual: Moment,
    pearson: Pearson,
}

fn weighted_centered<
    const PEARSON: bool,
    const RESIDUAL: bool,
    P: Copy + Into<f64>,
    Y: Copy + Into<f64>,
    W: Copy + Into<f64>,
>(
    predictions: &[P],
    references: &[Y],
    weights: &[W],
    needs: ExpansionNeeds,
) -> Expanded {
    let mut batch = Expanded {
        weighted: true,
        ..Expanded::default()
    };
    let mut scratch = WeightedScratch {
        prediction: [0.0; BLOCK_SIZE],
        reference: [0.0; BLOCK_SIZE],
        residual: [0.0; BLOCK_SIZE],
        weight: [0.0; BLOCK_SIZE],
    };

    for ((p, y), w) in predictions
        .chunks(BLOCK_SIZE)
        .zip(references.chunks(BLOCK_SIZE))
        .zip(weights.chunks(BLOCK_SIZE))
    {
        let previous_weight = batch.weight;
        let local = scratch.moments::<PEARSON, RESIDUAL, _, _, _>(p, y, w, needs, &mut batch);
        if local.count == 0 {
            continue;
        }
        let count = local.count;
        if batch.core.count == 0 {
            batch.pearson = local.pearson;
            batch.core.reference = local.reference;
            batch.core.residual = local.residual;
        } else if local.weight > previous_weight {
            let previous = WeightedMoments {
                pearson: batch.pearson,
                reference: batch.core.reference,
                residual: batch.core.residual,
                ..WeightedMoments::default()
            };
            batch.pearson = local.pearson;
            batch.core.reference = local.reference;
            batch.core.residual = local.residual;
            let share = previous_weight / batch.weight;
            let pair_weight = previous_weight * (local.weight / batch.weight);
            combine_weighted::<PEARSON, RESIDUAL>(&mut batch, previous, share, pair_weight);
        } else {
            let share = local.weight / batch.weight;
            let pair_weight = local.weight * (previous_weight / batch.weight);
            combine_weighted::<PEARSON, RESIDUAL>(&mut batch, local, share, pair_weight);
        }
        batch.core.count += count as u64;
    }
    batch
}

fn combine_weighted<const PEARSON: bool, const RESIDUAL: bool>(
    batch: &mut Expanded,
    other: WeightedMoments,
    share: f64,
    pair_weight: f64,
) {
    if PEARSON {
        let delta = batch.core.reference.delta(other.reference);
        batch
            .pearson
            .combine(other.pearson, delta, share, pair_weight);
    }
    batch
        .core
        .reference
        .combine(other.reference, share, pair_weight);
    if RESIDUAL {
        batch
            .core
            .residual
            .combine(other.residual, share, pair_weight);
    }
}

impl WeightedScratch {
    fn moments<
        const PEARSON: bool,
        const RESIDUAL: bool,
        P: Copy + Into<f64>,
        Y: Copy + Into<f64>,
        W: Copy + Into<f64>,
    >(
        &mut self,
        predictions: &[P],
        references: &[Y],
        weights: &[W],
        needs: ExpansionNeeds,
        batch: &mut Expanded,
    ) -> WeightedMoments {
        let mut weight = 0.0;
        let mut count = 0;
        let mut largest_weight = 0.0;
        let mut anchor = 0;
        for ((&p, &y), &w) in predictions.iter().zip(references).zip(weights) {
            let w = w.into();
            if w == 0.0 {
                continue;
            }
            let p = p.into();
            let y = y.into();
            let residual = p - y;
            if w > largest_weight {
                largest_weight = w;
                anchor = count;
            }
            weight += w;
            batch.weight += w;
            batch.add_errors::<true>(residual, y, w, needs);
            if PEARSON {
                self.prediction[count] = p;
            }
            self.reference[count] = y;
            if RESIDUAL {
                self.residual[count] = residual;
            }
            self.weight[count] = w;
            count += 1;
        }
        if count == 0 {
            return WeightedMoments::default();
        }

        let p_anchor = self.prediction[anchor];
        let r_anchor = self.reference[anchor];
        let e_anchor = self.residual[anchor];
        let mut p = BlockMoment::default();
        let mut r = BlockMoment::default();
        let mut e = BlockMoment::default();
        let prediction = &mut self.prediction[..count];
        let reference = &mut self.reference[..count];
        let residual = &mut self.residual[..count];
        let weights = &self.weight[..count];
        for (((p_value, y_value), e_value), &w) in prediction
            .iter_mut()
            .zip(reference.iter_mut())
            .zip(residual.iter_mut())
            .zip(weights)
        {
            shift_weighted(&mut r, y_value, r_anchor, w);
            if PEARSON {
                shift_weighted(&mut p, p_value, p_anchor, w);
            }
            if RESIDUAL {
                shift_weighted(&mut e, e_value, e_anchor, w);
            }
        }

        let reciprocal = 1.0 / weight;
        let r_offset = r.sum * reciprocal;
        let p_offset = p.sum * reciprocal;
        let e_offset = e.sum * reciprocal;
        let mut covariance = 0.0;
        for (((p_group, y_group), e_group), w_group) in prediction
            .chunks(WEIGHTED_SQUARES_GROUP)
            .zip(reference.chunks(WEIGHTED_SQUARES_GROUP))
            .zip(residual.chunks(WEIGHTED_SQUARES_GROUP))
            .zip(weights.chunks(WEIGHTED_SQUARES_GROUP))
        {
            let mut reference_squares = 0.0;
            let mut prediction_squares = 0.0;
            let mut residual_squares = 0.0;
            for (((&p_value, &y_value), &e_value), &w) in
                p_group.iter().zip(y_group).zip(e_group).zip(w_group)
            {
                let ry = y_value - r_offset;
                reference_squares += (ry * w) * ry;
                if PEARSON {
                    let px = p_value - p_offset;
                    prediction_squares += (px * w) * px;
                    covariance += (px * w) * ry;
                }
                if RESIDUAL {
                    let er = e_value - e_offset;
                    residual_squares += (er * w) * er;
                }
            }
            r.squares += reference_squares;
            if PEARSON {
                p.squares += prediction_squares;
            }
            if RESIDUAL {
                e.squares += residual_squares;
            }
        }

        WeightedMoments {
            count,
            weight,
            reference: r.finish(r_anchor, r_offset),
            residual: e.finish(e_anchor, e_offset),
            pearson: Pearson {
                prediction: p.finish(p_anchor, p_offset),
                covariance,
            },
        }
    }
}

fn shift_weighted(moment: &mut BlockMoment, value: &mut f64, anchor: f64, weight: f64) {
    *value -= anchor;
    moment.sum += weight * *value;
    moment.varied |= *value != 0.0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use evalrs_core::regression::RegressionPlan;

    fn compare(p: FloatSlice<'_>, y: FloatSlice<'_>, weights: Option<FloatSlice<'_>>) {
        let all: Vec<_> = METRICS.iter().map(|&(name, _)| name).collect();
        let variance = ["r2", "explained_variance"];
        let squared = ["rmse", "mse"];
        for metrics in [all.as_slice(), &all[..6], &variance, &squared]
            .into_iter()
            .chain(all.iter().map(std::slice::from_ref))
        {
            let production = RegressionPlan::new(metrics).unwrap();
            let expected = match weights {
                Some(w) => production.evaluate_weighted(p, y, w),
                None => production.evaluate(p, y),
            }
            .unwrap();
            let actual = MinimalRegression::new(metrics).evaluate(p, y, weights);
            assert_eq!(expected.len(), actual.len());
            for ((name, want), (actual_name, got)) in expected.into_iter().zip(actual) {
                assert_eq!(name, actual_name);
                assert!(
                    (want.is_nan() && got.is_nan())
                        || (got - want).abs() <= 1e-12 + 1e-10 * want.abs(),
                    "{name}: expected {want:?}, got {got:?}",
                );
            }
        }
    }

    #[test]
    fn mixed_widths_sparse_weights_and_mape_floor() {
        let p = FloatSlice::F32(&[3.0, 1.0, 1.0, -2.0, 100.0]);
        let y = FloatSlice::F64(&[2.0, 0.0, 2.0_f64.powi(-53), -3.0, 2.0]);
        compare(p, y, None);
        compare(p, y, Some(FloatSlice::F32(&[1.0, 2.0, 0.25, 4.0, 0.0])));
    }

    #[test]
    fn offset_and_degenerate_support() {
        let big = 2.0_f64.powi(40);
        let p = FloatSlice::F64(&[big, big + 0.125, big - 0.25, big + 0.5]);
        let y = FloatSlice::F64(&[big + 0.125, big + 0.25, big - 0.5, big + 0.5]);
        compare(p, y, None);
        compare(p, y, Some(FloatSlice::F64(&[0.0, 0.25, 0.5, 1.0])));
        compare(p, y, Some(FloatSlice::F64(&[0.0, 0.0, 0.0, 1.0])));
        compare(p, y, Some(FloatSlice::F64(&[0.0; 4])));
        compare(p, FloatSlice::F64(&[big; 4]), None);
        compare(FloatSlice::F32(&[2.0; 4]), FloatSlice::F32(&[1.0; 4]), None);
        compare(FloatSlice::F32(&[]), FloatSlice::F64(&[]), None);
    }

    #[test]
    fn block_dispatch_and_tail_preserve_centered_scores() {
        let offset = 2.0_f64.powi(40);
        let y: Vec<_> = (0..513)
            .map(|index| offset + f64::from(index % 17) / 8.0)
            .collect();
        let p: Vec<_> = y
            .iter()
            .enumerate()
            .map(|(index, value)| value + (index % 7) as f64 / 32.0)
            .collect();
        let f32_predictions: Vec<_> = p.iter().map(|value| *value as f32).collect();
        for size in [
            1,
            BLOCK_SIZE - 1,
            BLOCK_SIZE,
            BLOCK_SIZE + 1,
            2 * BLOCK_SIZE,
            y.len(),
        ] {
            compare(
                FloatSlice::F64(&p[..size]),
                FloatSlice::F64(&y[..size]),
                None,
            );
            compare(
                FloatSlice::F32(&f32_predictions[..size]),
                FloatSlice::F64(&y[..size]),
                None,
            );
        }
    }

    #[test]
    fn online_weighted_recurrence_handles_unequal_positive_support() {
        let p = FloatSlice::F64(&[3.0, -9.0, 3.5, 1.0, -3.0]);
        let y = FloatSlice::F32(&[2.0, 1.0, 3.0, -5.0, 9.0]);
        compare(p, y, Some(FloatSlice::F64(&[2.0, 0.0, 1e-12, 1e12, 1e-9])));
    }

    #[test]
    fn ordinary_reduction_exposes_signed_cancellation_limit() {
        let p = FloatSlice::F64(&[2.0_f64.powi(53), 1.0, -2.0_f64.powi(53), 1.0]);
        let y = FloatSlice::F64(&[0.0; 4]);
        let expected = RegressionPlan::new(&["mean_error"])
            .unwrap()
            .evaluate(p, y)
            .unwrap();
        let actual = MinimalRegression::new(&["mean_error"]).evaluate(p, y, None);
        assert_eq!(expected[0].1, 0.5);
        assert_eq!(actual[0].1, 0.25);
    }
}
