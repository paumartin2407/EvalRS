//! Anchored prediction moments and covariance with a shared reference moment.

use super::expanded::ExpandedStats;
use super::percentage::ExpansionNeeds;
use super::{CentralMoment, MOMENT_BLOCK_SIZE, RegressionError, RegressionStats, Sum};

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Pearson {
    prediction: CentralMoment,
    covariance: Sum,
}

impl Pearson {
    pub(super) fn from_weighted_block(prediction: CentralMoment, covariance: Sum) -> Self {
        Self {
            prediction,
            covariance,
        }
    }

    pub(super) fn regular_weighted_range(self) -> bool {
        regular_range(self.prediction)
    }

    /// Add one positive-weight observation. The reference delta is measured
    /// from the old reference mean, before the owner updates that moment.
    pub(super) fn add(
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
        self.prediction.squared.add((delta * pair_weight) * delta);
        self.add_covariance(delta, reference_delta, pair_weight);
    }

    /// The reference delta is the difference of the two anchored shard means.
    pub(super) fn merge(
        &mut self,
        other: Self,
        reference_delta: f64,
        share: f64,
        pair_weight: f64,
    ) {
        let delta = (other.prediction.anchor - self.prediction.anchor)
            + (other.prediction.offset - self.prediction.offset);
        self.prediction.merge(other.prediction, share, pair_weight);
        self.covariance.merge(other.covariance);
        self.add_covariance(delta, reference_delta, pair_weight);
    }

    fn add_covariance(&mut self, prediction_delta: f64, reference_delta: f64, pair_weight: f64) {
        // Weight the larger magnitude first. When both second moments fit,
        // this avoids prematurely underflowing the smaller delta times weight
        // without risking an overflow above either squared-moment term.
        let (large, small) = if prediction_delta.abs() >= reference_delta.abs() {
            (prediction_delta, reference_delta)
        } else {
            (reference_delta, prediction_delta)
        };
        self.covariance.add((large * pair_weight) * small);
    }

    pub(super) fn check(self) -> Result<(), RegressionError> {
        if !self.prediction.is_finite() {
            return Err(RegressionError::StatisticOverflow(
                "prediction central moment",
            ));
        }
        if !self.covariance.total().is_finite() {
            return Err(RegressionError::StatisticOverflow(
                "prediction-reference covariance",
            ));
        }
        Ok(())
    }

    pub(super) fn score(self, reference: CentralMoment) -> f64 {
        let prediction_m2 = self.prediction.squared.total();
        let reference_m2 = reference.squared.total();
        if prediction_m2 == 0.0 || reference_m2 == 0.0 {
            return f64::NAN;
        }

        // Divide by the smaller norm first to avoid premature underflow when
        // the norms are far apart. Cauchy–Schwarz bounds the quotient by the
        // larger norm, so this also avoids the unscaled variance product.
        let small_norm = prediction_m2.min(reference_m2).sqrt();
        let large_norm = prediction_m2.max(reference_m2).sqrt();
        (self.covariance.total() / small_norm / large_norm).clamp(-1.0, 1.0)
    }
}

/// Keep scratch storage outside the scalar collection frame. Weighted inputs
/// and partial blocks below the dispatch threshold use the scalar recurrence.
#[inline(never)]
pub(super) fn collect_blocks<P: Copy + Into<f64>, R: Copy + Into<f64>>(
    predictions: &[P],
    references: &[R],
    needs: ExpansionNeeds,
) -> Result<Option<ExpandedStats>, RegressionError> {
    if needs.base.residual_moment {
        collect_centered::<true, _, _>(predictions, references, needs)
    } else {
        collect_centered::<false, _, _>(predictions, references, needs)
    }
}

fn collect_centered<const RESIDUAL: bool, P: Copy + Into<f64>, R: Copy + Into<f64>>(
    predictions: &[P],
    references: &[R],
    needs: ExpansionNeeds,
) -> Result<Option<ExpandedStats>, RegressionError> {
    let mut batch = ExpandedStats::default();
    for (block, (p, r)) in predictions
        .chunks(MOMENT_BLOCK_SIZE)
        .zip(references.chunks(MOMENT_BLOCK_SIZE))
        .enumerate()
    {
        let start = block * MOMENT_BLOCK_SIZE;
        let (pearson, reference, residual) =
            block_moments::<RESIDUAL, _, _>(p, r, start, needs, &mut batch)?;
        if !regular_range(pearson.prediction)
            || !regular_range(reference)
            || (RESIDUAL && !regular_range(residual))
        {
            return Ok(None);
        }

        let old_count = batch.core.count;
        let block_count = p.len() as u64;
        // The dispatch validated the size of the full batch.
        batch.core.count += block_count;
        if old_count == 0 {
            batch.pearson = pearson;
            batch.core.reference = reference;
            batch.core.residual = residual;
        } else {
            let share = block_count as f64 / batch.core.count as f64;
            let factor = old_count as f64 * share;
            let reference_delta = (reference.anchor - batch.core.reference.anchor)
                + (reference.offset - batch.core.reference.offset);
            batch.pearson.merge(pearson, reference_delta, share, factor);
            batch.core.reference.merge(reference, share, factor);
            if RESIDUAL {
                batch.core.residual.merge(residual, share, factor);
            }
        }
    }

    // A cross-block correction may reach a range limit even when each
    // individual block is well conditioned. Replay in observation order
    // there, and retain the serial statistic error priority.
    if !regular_range(batch.pearson.prediction)
        || !regular_range(batch.core.reference)
        || (RESIDUAL && !regular_range(batch.core.residual))
        || batch.check().is_err()
    {
        return Ok(None);
    }
    Ok(Some(batch))
}

fn regular_range(moment: CentralMoment) -> bool {
    !moment.varied || (1e-250..=1e250).contains(&moment.squared.total())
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

    fn finish(self, anchor: f64, offset: f64) -> CentralMoment {
        CentralMoment {
            anchor,
            offset,
            squared: Sum {
                main: self.squares,
                correction: 0.0,
            },
            varied: self.varied,
        }
    }
}

fn block_moments<const RESIDUAL: bool, P: Copy + Into<f64>, R: Copy + Into<f64>>(
    predictions: &[P],
    references: &[R],
    start: usize,
    needs: ExpansionNeeds,
    batch: &mut ExpandedStats,
) -> Result<(Pearson, CentralMoment, CentralMoment), RegressionError> {
    let prediction_anchor = predictions[0].into();
    let reference_anchor = references[0].into();
    let residual_anchor =
        RegressionStats::checked_residual(prediction_anchor, reference_anchor, start)?;
    let mut prediction = BlockMoment::default();
    let mut reference = BlockMoment::default();
    let mut residual = BlockMoment::default();
    let mut px = [0.0; MOMENT_BLOCK_SIZE];
    let mut yr = [0.0; MOMENT_BLOCK_SIZE];
    let mut er = [0.0; MOMENT_BLOCK_SIZE];

    for (i, (&p, &y)) in predictions.iter().zip(references).enumerate() {
        let p = p.into();
        let y = y.into();
        let e = RegressionStats::checked_residual(p, y, start + i)?;
        batch.add_errors::<false>(e, y, 1.0, needs);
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
    let mut covariance = Sum::default();
    for ((&p, &y), &e) in px[..size].iter().zip(&yr[..size]).zip(&er[..size]) {
        let p = p - prediction_offset;
        let y = y - reference_offset;
        prediction.squares += p * p;
        reference.squares += y * y;
        covariance.add(p * y);
        if RESIDUAL {
            let e = e - residual_offset;
            residual.squares += e * e;
        }
    }

    Ok((
        Pearson {
            prediction: prediction.finish(prediction_anchor, prediction_offset),
            covariance,
        },
        reference.finish(reference_anchor, reference_offset),
        residual.finish(residual_anchor, residual_offset),
    ))
}
