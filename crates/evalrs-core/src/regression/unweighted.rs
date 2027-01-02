//! One-shot reductions for narrow unweighted error profiles.

use super::{FloatSlice, Metric, RegressionError, RegressionPlan, RegressionStats, Sum};

#[derive(Clone, Copy)]
pub(super) enum ErrorKernel {
    Absolute,
    Squared,
    Signed,
    Maximum,
    Percentage,
    AbsoluteSigned,
    AbsoluteMaximumPercentage,
}

impl ErrorKernel {
    pub(super) fn for_metrics(selected: u16) -> Option<Self> {
        const MAE: u16 = Metric::Mae.bit();
        const MSE: u16 = Metric::Mse.bit();
        const RMSE: u16 = Metric::Rmse.bit();
        const SQUARED: u16 = MSE | RMSE;
        const MEAN: u16 = Metric::MeanError.bit();
        const MAX: u16 = Metric::MaxError.bit();
        const MAPE: u16 = Metric::Mape.bit();
        const ABSOLUTE_SIGNED: u16 = MAE | MEAN;
        const ABSOLUTE: u16 = MAE | MAX | MAPE;
        match selected {
            MAE => Some(Self::Absolute),
            MSE | RMSE | SQUARED => Some(Self::Squared),
            MEAN => Some(Self::Signed),
            MAX => Some(Self::Maximum),
            MAPE => Some(Self::Percentage),
            ABSOLUTE_SIGNED => Some(Self::AbsoluteSigned),
            ABSOLUTE => Some(Self::AbsoluteMaximumPercentage),
            _ => None,
        }
    }

    #[inline(never)]
    pub(super) fn evaluate(
        self,
        plan: &RegressionPlan,
        predictions: FloatSlice<'_>,
        references: FloatSlice<'_>,
    ) -> Result<Vec<(&'static str, f64)>, RegressionError> {
        let size = predictions.len();
        if size != references.len() {
            return Err(RegressionError::LengthMismatch {
                predictions: size,
                references: references.len(),
            });
        }
        let count = u64::try_from(size).map_err(|_| RegressionError::CountOverflow)?;
        use FloatSlice::{F32, F64};
        let errors = match (predictions, references) {
            (F32(p), F32(r)) => self.collect(p, r),
            (F32(p), F64(r)) => self.collect(p, r),
            (F64(p), F32(r)) => self.collect(p, r),
            (F64(p), F64(r)) => self.collect(p, r),
        }?;
        errors.check()?;

        let denominator = count as f64;
        let mse = errors.squared.total() / denominator;
        Ok(plan
            .metrics
            .iter()
            .map(|&(metric, name)| {
                let value = if count == 0 {
                    f64::NAN
                } else {
                    match metric {
                        Metric::Mae => errors.absolute.total() / denominator,
                        Metric::Mse => mse,
                        Metric::Rmse => mse.sqrt(),
                        Metric::MeanError => errors.signed.total() / denominator,
                        Metric::MaxError => errors.maximum,
                        Metric::Mape => errors.percentage.total() / denominator,
                        _ => unreachable!("only narrow error profiles reach this path"),
                    }
                };
                (name, value)
            })
            .collect())
    }

    fn collect<P: Copy + Into<f64>, R: Copy + Into<f64>>(
        self,
        predictions: &[P],
        references: &[R],
    ) -> Result<ErrorSums, RegressionError> {
        let initial = ErrorSums::default();
        match self {
            Self::Absolute => fold(predictions, references, initial, |state, e, _| {
                state.absolute.add(e.abs())
            }),
            Self::Squared => fold(predictions, references, initial, |state, e, _| {
                state.squared.add(e * e)
            }),
            Self::Signed => fold(predictions, references, initial, |state, e, _| {
                state.signed.add(e)
            }),
            Self::Maximum => Ok(ErrorSums {
                maximum: maximum(predictions, references)?,
                ..initial
            }),
            Self::Percentage => fold(predictions, references, initial, |state, e, r| {
                state
                    .percentage
                    .add(super::percentage::percentage(e.abs(), r));
            }),
            Self::AbsoluteSigned => fold(predictions, references, initial, |state, e, _| {
                state.absolute.add(e.abs());
                state.signed.add(e);
            }),
            Self::AbsoluteMaximumPercentage => {
                fold(predictions, references, initial, |state, e, r| {
                    let absolute = e.abs();
                    state.absolute.add(absolute);
                    state.maximum = state.maximum.max(absolute);
                    state
                        .percentage
                        .add(super::percentage::percentage(absolute, r));
                })
            }
        }
    }
}

#[derive(Default)]
struct ErrorSums {
    absolute: Sum,
    squared: Sum,
    signed: Sum,
    maximum: f64,
    percentage: Sum,
}

impl ErrorSums {
    fn check(&self) -> Result<(), RegressionError> {
        // Match the general collector's priority when multiple sums overflow.
        for (sum, name) in [
            (self.absolute, "absolute error sum"),
            (self.squared, "squared error sum"),
            (self.signed, "signed error sum"),
            (self.percentage, "percentage error sum"),
        ] {
            if !sum.total().is_finite() {
                return Err(RegressionError::StatisticOverflow(name));
            }
        }
        Ok(())
    }
}

fn fold<P: Copy + Into<f64>, R: Copy + Into<f64>, T>(
    predictions: &[P],
    references: &[R],
    mut state: T,
    mut step: impl FnMut(&mut T, f64, f64),
) -> Result<T, RegressionError> {
    for (index, (&prediction, &reference)) in predictions.iter().zip(references).enumerate() {
        let prediction = prediction.into();
        let reference = reference.into();
        let residual = prediction - reference;
        if !residual.is_finite() {
            // With IEEE binary64 subtraction, a nonfinite operand always
            // produces a nonfinite residual. Classify that error in the
            // same order as the general kernel.
            return Err(
                RegressionStats::checked_residual(prediction, reference, index).unwrap_err(),
            );
        }
        step(&mut state, residual, reference);
    }
    Ok(state)
}

fn maximum<P: Copy + Into<f64>, R: Copy + Into<f64>>(
    predictions: &[P],
    references: &[R],
) -> Result<f64, RegressionError> {
    // Absolute binary64 bit patterns preserve the ordering of finite
    // magnitudes. Any infinity or NaN sorts above every finite value, so
    // the same reduction also detects invalid residuals.
    let bits = predictions
        .iter()
        .zip(references)
        .map(|(&prediction, &reference)| (prediction.into() - reference.into()).abs().to_bits())
        .max()
        .unwrap_or(0);
    let maximum = f64::from_bits(bits);
    if !maximum.is_finite() {
        fold(predictions, references, (), |_, _, _| {})?;
    }
    Ok(maximum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use FloatSlice::{F32, F64};

    #[test]
    fn narrow_errors_preserve_validation_priority() {
        for metrics in [
            &["mae"][..],
            &["mse", "rmse"],
            &["mean_error"],
            &["max_error"],
            &["mape"],
            &["mae", "mean_error"],
            &["mape", "max_error", "mae"],
        ] {
            let plan = RegressionPlan::new(metrics).unwrap();
            assert_eq!(
                plan.evaluate(F64(&[f64::MAX, f64::NAN]), F64(&[-f64::MAX, f64::NAN])),
                Err(RegressionError::ResidualOverflow(0))
            );
            assert_eq!(
                plan.evaluate(F32(&[1.0, f32::NAN]), F64(&[0.0, f64::INFINITY])),
                Err(RegressionError::NonFiniteInput {
                    input: "predictions",
                    index: 1
                })
            );
            assert_eq!(
                plan.evaluate(F64(&[-0.0, 0.0]), F32(&[0.0, f32::INFINITY])),
                Err(RegressionError::NonFiniteInput {
                    input: "references",
                    index: 1
                })
            );
            assert!(
                plan.evaluate(F32(&[]), F64(&[]))
                    .unwrap()
                    .iter()
                    .all(|(_, v)| v.is_nan())
            );
        }
        assert_eq!(
            RegressionPlan::new(&["mse"])
                .unwrap()
                .evaluate(F32(&[1.0]), F64(&[f64::MAX])),
            Err(RegressionError::StatisticOverflow("squared error sum"))
        );
        assert_eq!(
            RegressionPlan::new(&["max_error"])
                .unwrap()
                .evaluate(F32(&[-0.0]), F64(&[0.0]))
                .unwrap()[0]
                .1
                .to_bits(),
            0.0_f64.to_bits()
        );
    }

    #[test]
    fn narrow_sums_match_observation_order_under_cancellation() {
        let plan = RegressionPlan::new(&["mae", "mean_error"]).unwrap();
        let predictions = [2.0_f64.powi(53), 1.0, -2.0_f64.powi(53), 1.0].repeat(4096);
        let references = vec![0.0_f32; predictions.len()];
        let optimized = plan.evaluate(F64(&predictions), F32(&references)).unwrap();
        let original = RegressionStats::batch(
            F64(&predictions),
            F32(&references),
            super::super::Needs::from_metrics(plan.selected),
        )
        .unwrap();
        assert_eq!(optimized, plan.compute(&original));
        assert_eq!(optimized[1], ("mean_error", 0.5));
    }
}
