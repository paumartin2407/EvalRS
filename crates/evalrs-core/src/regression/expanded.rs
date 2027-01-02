//! Extended scalar reductions and weighted centered moments.

mod weighted_blocks;

use super::pearson::{Pearson, collect_blocks};
use super::percentage::{ExpansionNeeds, Extras};
use super::{
    CentralMoment, FloatSlice, MOMENT_BLOCK_SIZE, Metric, RegressionError, RegressionStats, Sum,
    variance_score,
};

/// All new statistics are kept outside the legacy accumulator.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ExpandedStats {
    pub(super) core: RegressionStats,
    extras: Extras,
    pub(super) pearson: Pearson,
    weight: Sum,
    weighted: bool,
}

impl ExpandedStats {
    pub(super) fn batch(
        predictions: FloatSlice<'_>,
        references: FloatSlice<'_>,
        sample_weight: Option<FloatSlice<'_>>,
        needs: ExpansionNeeds,
    ) -> Result<Self, RegressionError> {
        let size = predictions.len();
        if size != references.len() {
            return Err(RegressionError::LengthMismatch {
                predictions: size,
                references: references.len(),
            });
        }
        if let Some(weights) = sample_weight {
            if weights.len() != size {
                return Err(RegressionError::WeightLengthMismatch {
                    weights: weights.len(),
                    observations: size,
                });
            }
        }
        // Positive support cannot exceed the length of the validated batch.
        u64::try_from(size).map_err(|_| RegressionError::CountOverflow)?;
        use FloatSlice::{F32, F64};
        let batch = match (predictions, references) {
            (F32(p), F32(r)) => Self::collect_dispatch(p, r, sample_weight, needs)?,
            (F32(p), F64(r)) => Self::collect_dispatch(p, r, sample_weight, needs)?,
            (F64(p), F32(r)) => Self::collect_dispatch(p, r, sample_weight, needs)?,
            (F64(p), F64(r)) => Self::collect_dispatch(p, r, sample_weight, needs)?,
        };
        batch.check()?;
        Ok(batch)
    }

    fn collect_dispatch<P: Copy + Into<f64>, R: Copy + Into<f64>>(
        predictions: &[P],
        references: &[R],
        sample_weight: Option<FloatSlice<'_>>,
        needs: ExpansionNeeds,
    ) -> Result<Self, RegressionError> {
        if sample_weight.is_none() && needs.pearson && predictions.len() >= MOMENT_BLOCK_SIZE {
            if let Some(batch) = collect_blocks(predictions, references, needs)? {
                return Ok(batch);
            }
        }
        match sample_weight {
            Some(FloatSlice::F32(weights)) => {
                Self::collect_weighted(predictions, references, weights, needs)
            }
            Some(FloatSlice::F64(weights)) => {
                Self::collect_weighted(predictions, references, weights, needs)
            }
            None => Self::collect::<false, _, _, _>(
                predictions,
                references,
                std::iter::repeat(1.0),
                needs,
            ),
        }
    }

    fn collect_weighted<P: Copy + Into<f64>, R: Copy + Into<f64>, W: Copy + Into<f64>>(
        predictions: &[P],
        references: &[R],
        weights: &[W],
        needs: ExpansionNeeds,
    ) -> Result<Self, RegressionError> {
        if needs.base.reference_moment && predictions.len() >= MOMENT_BLOCK_SIZE {
            if let Some(batch) = weighted_blocks::collect(predictions, references, weights, needs)?
            {
                return Ok(batch);
            }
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
        R: Copy + Into<f64>,
        W: Iterator<Item = f64>,
    >(
        predictions: &[P],
        references: &[R],
        weights: W,
        needs: ExpansionNeeds,
    ) -> Result<Self, RegressionError> {
        let mut batch = Self {
            weighted: WEIGHTED,
            ..Self::default()
        };
        let needs_moments = needs.base.reference_moment || needs.base.residual_moment;
        for (index, ((&prediction, &reference), weight)) in
            predictions.iter().zip(references).zip(weights).enumerate()
        {
            let prediction = prediction.into();
            let reference = reference.into();
            let residual = RegressionStats::checked_residual(prediction, reference, index)?;
            let previous_weight = if WEIGHTED {
                if !weight.is_finite() || weight < 0.0 {
                    return Err(RegressionError::InvalidWeight(index));
                }
                if weight == 0.0 {
                    continue;
                }
                let previous_weight = if needs_moments {
                    batch.weight.total()
                } else {
                    0.0
                };
                batch.weight.add(weight);
                previous_weight
            } else {
                0.0
            };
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
        Ok(batch)
    }

    #[inline]
    pub(super) fn add_errors<const WEIGHTED: bool>(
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
            self.core.absolute.add(weighted_residual.abs());
        }
        if needs.base.signed {
            self.core.signed.add(weighted_residual);
        }
        if needs.base.squared {
            // Weight one factor before squaring to avoid overflow or
            // underflow from constructing an unweighted square first.
            self.core.squared.add(weighted_residual * residual);
            self.core.nonzero_residual |= residual != 0.0;
        }
        let absolute = residual.abs();
        if needs.max_error {
            self.extras.add_max(absolute);
        }
        if needs.mape {
            if WEIGHTED {
                self.extras.add_mape(absolute, reference, weight);
            } else {
                self.extras.add_unweighted_mape(absolute, reference);
            }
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
        let first = self.is_empty();
        // A negligible first observation may be far from all later
        // observations. Keep the more influential side's anchor when weights
        // differ so that it does not erase variation in the main group.
        let reanchor = WEIGHTED && !first && weight > previous_weight;
        let (share, pair_weight) = if WEIGHTED && !first {
            let total = self.weight.total();
            if reanchor {
                (previous_weight / total, previous_weight * (weight / total))
            } else {
                (weight / total, weight * (previous_weight / total))
            }
        } else {
            let share = 1.0 / (self.core.count + 1) as f64;
            (share, self.core.count as f64 * share)
        };

        if needs.pearson {
            let delta = if first {
                0.0
            } else {
                (reference - self.core.reference.anchor) - self.core.reference.offset
            };
            if reanchor {
                let mut next = Pearson::default();
                next.add(prediction, 0.0, true, 0.0, 0.0);
                next.merge(self.pearson, -delta, share, pair_weight);
                self.pearson = next;
            } else {
                self.pearson
                    .add(prediction, delta, first, share, pair_weight);
            }
        }
        if needs.base.reference_moment {
            add_moment(
                &mut self.core.reference,
                reference,
                first,
                share,
                pair_weight,
                reanchor,
            );
        }
        if needs.base.residual_moment {
            add_moment(
                &mut self.core.residual,
                residual,
                first,
                share,
                pair_weight,
                reanchor,
            );
        }
    }

    pub(super) fn merge(&mut self, other: &Self) -> Result<(), RegressionError> {
        if other.is_empty() {
            return Ok(());
        }
        if self.is_empty() {
            *self = *other;
            return Ok(());
        }
        if self.weighted != other.weighted {
            return Err(RegressionError::IncompatibleState);
        }
        let mut merged = *self;
        if self.weighted {
            merged.merge_weighted(other)?;
        } else {
            merged.core.merge(&other.core)?;
            let share = other.core.count as f64 / merged.core.count as f64;
            let delta = moment_delta(self.core.reference, other.core.reference);
            merged
                .pearson
                .merge(other.pearson, delta, share, self.core.count as f64 * share);
        }
        merged.extras.merge(other.extras);
        merged.check()?;
        *self = merged;
        Ok(())
    }

    fn merge_weighted(&mut self, other: &Self) -> Result<(), RegressionError> {
        let left_weight = self.weight.total();
        let right_weight = other.weight.total();
        self.weight.merge(other.weight);
        let total = self.weight.total();
        if !total.is_finite() {
            return Err(RegressionError::StatisticOverflow("total weight"));
        }
        self.core.count = self
            .core
            .count
            .checked_add(other.core.count)
            .ok_or(RegressionError::CountOverflow)?;
        self.core.absolute.merge(other.core.absolute);
        self.core.squared.merge(other.core.squared);
        self.core.signed.merge(other.core.signed);
        self.core.nonzero_residual |= other.core.nonzero_residual;

        let (right, right_share, pair_weight) = if left_weight >= right_weight {
            (
                other,
                right_weight / total,
                right_weight * (left_weight / total),
            )
        } else {
            let previous = *self;
            self.core.reference = other.core.reference;
            self.core.residual = other.core.residual;
            self.pearson = other.pearson;
            self.merge_moments(
                &previous,
                left_weight / total,
                left_weight * (right_weight / total),
            );
            return Ok(());
        };
        self.merge_moments(right, right_share, pair_weight);
        Ok(())
    }

    fn merge_moments(&mut self, other: &Self, share: f64, pair_weight: f64) {
        let delta = moment_delta(self.core.reference, other.core.reference);
        self.pearson.merge(other.pearson, delta, share, pair_weight);
        self.core
            .reference
            .merge(other.core.reference, share, pair_weight);
        self.core
            .residual
            .merge(other.core.residual, share, pair_weight);
    }

    pub(super) fn check(&self) -> Result<(), RegressionError> {
        if self.weighted && !self.weight.total().is_finite() {
            return Err(RegressionError::StatisticOverflow("total weight"));
        }
        self.core.check()?;
        self.pearson.check()?;
        if !self.extras.mape_sum().is_finite() {
            return Err(RegressionError::StatisticOverflow("percentage error sum"));
        }
        Ok(())
    }

    pub(super) fn is_empty(&self) -> bool {
        self.core.count == 0
    }

    pub(super) fn score(&self, metric: Metric) -> f64 {
        if self.is_empty() {
            return f64::NAN;
        }
        let denominator = if self.weighted {
            self.weight.total()
        } else {
            self.core.count as f64
        };
        match metric {
            Metric::Mae => self.core.absolute.total() / denominator,
            Metric::Mse => self.core.squared.total() / denominator,
            Metric::Rmse => (self.core.squared.total() / denominator).sqrt(),
            Metric::R2 if self.core.count < 2 => f64::NAN,
            Metric::R2 => variance_score(
                self.core.squared.total(),
                !self.core.nonzero_residual,
                self.core.reference,
            ),
            Metric::ExplainedVariance => variance_score(
                self.core.residual.squared.total(),
                !self.core.residual.varied,
                self.core.reference,
            ),
            Metric::MeanError => self.core.signed.total() / denominator,
            Metric::MaxError => self.extras.max(),
            Metric::Mape => self.extras.mape_sum() / denominator,
            Metric::Pearson => self.pearson.score(self.core.reference),
        }
    }
}

fn moment_delta(left: CentralMoment, right: CentralMoment) -> f64 {
    (right.anchor - left.anchor) + (right.offset - left.offset)
}

fn add_moment(
    moment: &mut CentralMoment,
    value: f64,
    first: bool,
    share: f64,
    pair_weight: f64,
    reanchor: bool,
) {
    if reanchor {
        let shifted = value - moment.anchor;
        let delta = shifted - moment.offset;
        moment.anchor = value;
        moment.offset = -delta * share;
        moment.varied |= shifted != 0.0;
        moment.squared.add((delta * pair_weight) * delta);
    } else {
        moment.add(value, usize::from(!first), share, pair_weight);
    }
}
