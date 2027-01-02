//! Guarded weighted blocks with scalar replay at numerical boundaries.

use super::{ExpandedStats, Pearson, moment_delta};
use crate::regression::{
    CentralMoment, ExpansionNeeds, MOMENT_BLOCK_SIZE, RegressionError, RegressionStats, Sum,
};

// Ordinary-scale envelope. With n <= 2^64, these upper bounds keep
// raw weights, shifted sums, squares and pair corrections below 2^320.
// Replay for extreme support weights or tiny nonzero operands rather than
// changing the scalar path's intermediate range and underflow behavior.
const MAX_VALUE: f64 = (1_u64 << 52) as f64 * (1_u64 << 52) as f64;
const MIN_VALUE: f64 = 1.0 / MAX_VALUE;
const MAX_WEIGHT: f64 = (1_u64 << 32) as f64;
const MIN_WEIGHT: f64 = 1.0 / MAX_WEIGHT;
// Bound rounding within a short nonnegative sum, then combine the sums
// with compensation. Raw errors and covariance still reduce per term.
const SQUARES_GROUP: usize = 32;

#[inline(never)]
pub(super) fn collect<P: Copy + Into<f64>, Y: Copy + Into<f64>, W: Copy + Into<f64>>(
    predictions: &[P],
    references: &[Y],
    weights: &[W],
    needs: ExpansionNeeds,
) -> Result<Option<ExpandedStats>, RegressionError> {
    match (needs.pearson, needs.base.residual_moment) {
        (false, false) => {
            centered::<false, false, _, _, _>(predictions, references, weights, needs)
        }
        (false, true) => centered::<false, true, _, _, _>(predictions, references, weights, needs),
        (true, false) => centered::<true, false, _, _, _>(predictions, references, weights, needs),
        (true, true) => centered::<true, true, _, _, _>(predictions, references, weights, needs),
    }
}

fn centered<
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
) -> Result<Option<ExpandedStats>, RegressionError> {
    let mut batch = ExpandedStats {
        weighted: true,
        ..ExpandedStats::default()
    };
    let mut scratch = Scratch::default();
    for (block, ((p, y), w)) in predictions
        .chunks(MOMENT_BLOCK_SIZE)
        .zip(references.chunks(MOMENT_BLOCK_SIZE))
        .zip(weights.chunks(MOMENT_BLOCK_SIZE))
        .enumerate()
    {
        let start = block * MOMENT_BLOCK_SIZE;
        let previous_weight = batch.weight.total();
        let Some(local) =
            scratch.moments::<PEARSON, RESIDUAL, _, _, _>(p, y, w, start, needs, &mut batch)?
        else {
            return Ok(None);
        };
        if local.count == 0 {
            continue;
        }
        if batch.core.count == 0 {
            batch.pearson = local.pearson;
            batch.core.reference = local.reference;
            batch.core.residual = local.residual;
        } else {
            let total = batch.weight.total();
            if local.weight > previous_weight {
                let smaller = Moments {
                    pearson: batch.pearson,
                    reference: batch.core.reference,
                    residual: batch.core.residual,
                    ..Moments::default()
                };
                batch.pearson = local.pearson;
                batch.core.reference = local.reference;
                batch.core.residual = local.residual;
                merge::<PEARSON, RESIDUAL>(
                    &mut batch,
                    smaller,
                    previous_weight / total,
                    previous_weight * (local.weight / total),
                );
            } else {
                let weight = local.weight;
                merge::<PEARSON, RESIDUAL>(
                    &mut batch,
                    local,
                    weight / total,
                    weight * (previous_weight / total),
                );
            }
        }
        batch.core.count += local.count as u64;
    }
    if !regular_range(batch.core.reference)
        || (RESIDUAL && !regular_range(batch.core.residual))
        || (PEARSON && !batch.pearson.regular_weighted_range())
        || batch.check().is_err()
    {
        return Ok(None);
    }
    Ok(Some(batch))
}

fn merge<const PEARSON: bool, const RESIDUAL: bool>(
    batch: &mut ExpandedStats,
    other: Moments,
    share: f64,
    pair_weight: f64,
) {
    if PEARSON {
        let delta = moment_delta(batch.core.reference, other.reference);
        batch
            .pearson
            .merge(other.pearson, delta, share, pair_weight);
    }
    batch
        .core
        .reference
        .merge(other.reference, share, pair_weight);
    if RESIDUAL {
        batch
            .core
            .residual
            .merge(other.residual, share, pair_weight);
    }
}

fn regular_value(value: f64) -> bool {
    let bits = value.to_bits() & (u64::MAX >> 1);
    // One unsigned range test also rejects nonfinite inputs.
    bits == 0 || bits.wrapping_sub(MIN_VALUE.to_bits()) <= MAX_VALUE.to_bits() - MIN_VALUE.to_bits()
}

fn regular_range(moment: CentralMoment) -> bool {
    !moment.varied || (1e-250..=1e250).contains(&moment.squared.total())
}

#[derive(Clone, Copy, Default)]
struct Moments {
    count: usize,
    weight: f64,
    reference: CentralMoment,
    residual: CentralMoment,
    pearson: Pearson,
}

struct Scratch {
    prediction: [f64; MOMENT_BLOCK_SIZE],
    reference: [f64; MOMENT_BLOCK_SIZE],
    residual: [f64; MOMENT_BLOCK_SIZE],
    weight: [f64; MOMENT_BLOCK_SIZE],
}

impl Default for Scratch {
    fn default() -> Self {
        Self {
            prediction: [0.0; MOMENT_BLOCK_SIZE],
            reference: [0.0; MOMENT_BLOCK_SIZE],
            residual: [0.0; MOMENT_BLOCK_SIZE],
            weight: [0.0; MOMENT_BLOCK_SIZE],
        }
    }
}

impl Scratch {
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
        start: usize,
        needs: ExpansionNeeds,
        batch: &mut ExpandedStats,
    ) -> Result<Option<Moments>, RegressionError> {
        let mut local_weight = Sum::default();
        let mut count = 0;
        let mut largest_weight = 0.0;
        let mut anchor = 0;
        for (index, ((&p, &y), &weight)) in
            predictions.iter().zip(references).zip(weights).enumerate()
        {
            let p = p.into();
            let y = y.into();
            let residual = RegressionStats::checked_residual(p, y, start + index)?;
            let weight = weight.into();
            if weight == 0.0 {
                continue;
            }
            if !(MIN_WEIGHT..=MAX_WEIGHT).contains(&weight)
                || !regular_value(y)
                || (PEARSON && !regular_value(p))
                || (RESIDUAL && !regular_value(residual))
            {
                return Ok(None);
            }
            if weight > largest_weight {
                largest_weight = weight;
                anchor = count;
            }
            // Keep each raw error and total-weight sum in original row order.
            local_weight.add(weight);
            batch.weight.add(weight);
            batch.add_errors::<true>(residual, y, weight, needs);
            if PEARSON {
                self.prediction[count] = p;
            }
            self.reference[count] = y;
            if RESIDUAL {
                self.residual[count] = residual;
            }
            self.weight[count] = weight;
            count += 1;
        }
        if count == 0 {
            return Ok(Some(Moments::default()));
        }

        let weight = local_weight.total();
        let mut r = LocalMoment::new(self.reference[anchor]);
        let mut p = LocalMoment::new(self.prediction[anchor]);
        let mut e = LocalMoment::new(self.residual[anchor]);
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
            r.shift(y_value, w);
            if PEARSON {
                p.shift(p_value, w);
            }
            if RESIDUAL {
                e.shift(e_value, w);
            }
        }

        let reciprocal = 1.0 / weight;
        let r_offset = r.shifted_sum * reciprocal;
        let p_offset = p.shifted_sum * reciprocal;
        let e_offset = e.shifted_sum * reciprocal;
        let mut covariance = Sum::default();
        for (((p_group, y_group), e_group), w_group) in prediction
            .chunks(SQUARES_GROUP)
            .zip(reference.chunks(SQUARES_GROUP))
            .zip(residual.chunks(SQUARES_GROUP))
            .zip(weights.chunks(SQUARES_GROUP))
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
                    // The gate excludes range-sensitive covariance.
                    covariance.add((px * w) * ry);
                }
                if RESIDUAL {
                    let er = e_value - e_offset;
                    residual_squares += (er * w) * er;
                }
            }
            r.squares.add(reference_squares);
            if PEARSON {
                p.squares.add(prediction_squares);
            }
            if RESIDUAL {
                e.squares.add(residual_squares);
            }
        }

        let reference = r.finish(r_offset);
        let prediction = p.finish(p_offset);
        let residual = e.finish(e_offset);
        if !regular_range(reference)
            || (PEARSON && !regular_range(prediction))
            || (RESIDUAL && !regular_range(residual))
        {
            return Ok(None);
        }
        Ok(Some(Moments {
            count,
            weight,
            reference,
            residual,
            pearson: Pearson::from_weighted_block(prediction, covariance),
        }))
    }
}

struct LocalMoment {
    anchor: f64,
    shifted_sum: f64,
    squares: Sum,
    varied: bool,
}

impl LocalMoment {
    fn new(anchor: f64) -> Self {
        Self {
            anchor,
            shifted_sum: 0.0,
            squares: Sum::default(),
            varied: false,
        }
    }

    fn shift(&mut self, value: &mut f64, weight: f64) {
        *value -= self.anchor;
        self.shifted_sum += weight * *value;
        self.varied |= *value != 0.0;
    }

    fn finish(self, offset: f64) -> CentralMoment {
        CentralMoment {
            anchor: self.anchor,
            offset,
            squared: self.squares,
            varied: self.varied,
        }
    }
}
