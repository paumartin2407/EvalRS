//! Trusted, benchmark-only regression on prepared native-width vectors.

use evalrs_core::float_input::FloatSlice;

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

#[derive(Default)]
struct Needs {
    absolute: bool,
    squared: bool,
    signed: bool,
    max: bool,
    percentage: bool,
    reference_moment: bool,
    residual_moment: bool,
    pearson: bool,
    r2: bool,
}

pub struct MinimalRegression {
    metrics: Vec<(&'static str, Metric)>,
    needs: Needs,
}

impl MinimalRegression {
    pub fn new(metrics: &[&str]) -> Self {
        let metrics: Vec<_> = metrics
            .iter()
            .map(|&name| {
                METRICS
                    .iter()
                    .copied()
                    .find(|&(key, _)| key == name)
                    .unwrap()
            })
            .collect();
        let has = |metric| metrics.iter().any(|&(_, requested)| requested == metric);
        let needs = Needs {
            absolute: has(Metric::Mae),
            squared: has(Metric::Mse) || has(Metric::Rmse) || has(Metric::R2),
            signed: has(Metric::MeanError),
            max: has(Metric::MaxError),
            percentage: has(Metric::Mape),
            reference_moment: has(Metric::R2)
                || has(Metric::ExplainedVariance)
                || has(Metric::Pearson),
            residual_moment: has(Metric::ExplainedVariance),
            pearson: has(Metric::Pearson),
            r2: has(Metric::R2),
        };
        Self { metrics, needs }
    }

    pub fn evaluate(
        &self,
        predictions: FloatSlice<'_>,
        references: FloatSlice<'_>,
        weights: Option<FloatSlice<'_>>,
    ) -> Vec<(&'static str, f64)> {
        match (predictions, references) {
            (FloatSlice::F32(p), FloatSlice::F32(y)) => self.evaluate_pair(p, y, weights),
            (FloatSlice::F32(p), FloatSlice::F64(y)) => self.evaluate_pair(p, y, weights),
            (FloatSlice::F64(p), FloatSlice::F32(y)) => self.evaluate_pair(p, y, weights),
            (FloatSlice::F64(p), FloatSlice::F64(y)) => self.evaluate_pair(p, y, weights),
        }
    }

    fn evaluate_pair<P: Copy + Into<f64>, Y: Copy + Into<f64>>(
        &self,
        predictions: &[P],
        references: &[Y],
        weights: Option<FloatSlice<'_>>,
    ) -> Vec<(&'static str, f64)> {
        match weights {
            Some(FloatSlice::F32(w)) => self.evaluate_typed(predictions, references, Some(w)),
            Some(FloatSlice::F64(w)) => self.evaluate_typed(predictions, references, Some(w)),
            None => self.evaluate_typed::<_, _, f64>(predictions, references, None),
        }
    }

    fn evaluate_typed<P: Copy + Into<f64>, Y: Copy + Into<f64>, W: Copy + Into<f64>>(
        &self,
        predictions: &[P],
        references: &[Y],
        weights: Option<&[W]>,
    ) -> Vec<(&'static str, f64)> {
        let n = &self.needs;
        let mut totals = Totals::default();
        if !n.reference_moment && self.metrics.len() == 1 {
            let (name, requested) = self.metrics[0];
            let value = match requested {
                Metric::Mae => average(predictions, references, weights, |p, y, w| {
                    w * (p - y).abs()
                }),
                Metric::Mse | Metric::Rmse => {
                    let mse = squared_error(predictions, references, weights);
                    if requested == Metric::Rmse {
                        mse.sqrt()
                    } else {
                        mse
                    }
                }
                Metric::MeanError => {
                    average(predictions, references, weights, |p, y, w| w * (p - y))
                }
                Metric::Mape => average(predictions, references, weights, |p, y, w| {
                    w * ((p - y).abs() / y.abs().max(f64::EPSILON))
                }),
                Metric::MaxError => {
                    let mut maximum = f64::NAN;
                    visit(predictions, references, weights, |p, y, _| {
                        maximum = maximum.max((p - y).abs());
                    });
                    maximum
                }
                _ => unreachable!(),
            };
            return vec![(name, value)];
        }
        if self.metrics.len() == 2
            && self
                .metrics
                .iter()
                .all(|&(_, metric)| matches!(metric, Metric::Mse | Metric::Rmse))
        {
            let mse = squared_error(predictions, references, weights);
            return self
                .metrics
                .iter()
                .map(|&(name, metric)| {
                    (
                        name,
                        if metric == Metric::Rmse {
                            mse.sqrt()
                        } else {
                            mse
                        },
                    )
                })
                .collect();
        }

        let need_residual =
            n.absolute || n.squared || n.signed || n.max || n.percentage || n.residual_moment;
        let mut reference_anchor = 0.0;
        let mut prediction_anchor = 0.0;
        let mut residual_anchor = 0.0;
        let weighted = weights.is_some();
        visit(predictions, references, weights, |p, y, w| {
            let residual = if need_residual { p - y } else { 0.0 };
            if n.reference_moment && totals.count == 0 {
                reference_anchor = y;
                prediction_anchor = p;
                residual_anchor = residual;
            }
            totals.count += 1;
            if weighted {
                totals.weight += w;
            }
            if n.absolute {
                totals.absolute += w * residual.abs();
            }
            if n.squared {
                totals.squared += (w * residual) * residual;
            }
            if n.signed {
                totals.signed += w * residual;
            }
            if n.max {
                totals.max = totals.max.max(residual.abs());
            }
            if n.percentage {
                totals.percentage += w * (residual.abs() / y.abs().max(f64::EPSILON));
            }
            if n.r2 {
                totals.nonzero_error |= residual != 0.0;
            }
            if n.reference_moment {
                let shifted = y - reference_anchor;
                totals.reference_shift += w * shifted;
                totals.varied_reference |= shifted != 0.0;
            }
            if n.residual_moment {
                let shifted = residual - residual_anchor;
                totals.error_shift += w * shifted;
                totals.varied_error |= shifted != 0.0;
            }
            if n.pearson {
                totals.prediction_shift += w * (p - prediction_anchor);
            }
        });

        if totals.count == 0 {
            return self
                .metrics
                .iter()
                .map(|&(name, _)| (name, f64::NAN))
                .collect();
        }
        if !weighted {
            totals.weight = totals.count as f64;
        }
        if n.reference_moment {
            // Center on a represented observation before taking each mean. This
            // avoids losing variation around a large common offset. Revisit the
            // input rather than allocating observation-sized residual arrays.
            let reference_mean = totals.reference_shift / totals.weight;
            let error_mean = totals.error_shift / totals.weight;
            let prediction_mean = totals.prediction_shift / totals.weight;
            visit(predictions, references, weights, |p, y, w| {
                let centered_reference = (y - reference_anchor) - reference_mean;
                totals.reference_m2 += (w * centered_reference) * centered_reference;
                if n.residual_moment {
                    let error = ((p - y) - residual_anchor) - error_mean;
                    totals.error_m2 += (w * error) * error;
                }
                if n.pearson {
                    let prediction = (p - prediction_anchor) - prediction_mean;
                    let weighted_prediction = w * prediction;
                    totals.prediction_m2 += weighted_prediction * prediction;
                    totals.covariance += weighted_prediction * centered_reference;
                }
            });
        }
        self.metrics
            .iter()
            .map(|&(name, metric)| (name, totals.score(metric)))
            .collect()
    }
}

fn visit<P, Y, W>(
    predictions: &[P],
    references: &[Y],
    weights: Option<&[W]>,
    mut visit_row: impl FnMut(f64, f64, f64),
) where
    P: Copy + Into<f64>,
    Y: Copy + Into<f64>,
    W: Copy + Into<f64>,
{
    let pairs = predictions.iter().zip(references);
    if let Some(weights) = weights {
        for ((&prediction, &reference), &weight) in pairs.zip(weights) {
            let weight = weight.into();
            if weight > 0.0 {
                visit_row(prediction.into(), reference.into(), weight);
            }
        }
    } else {
        for (&prediction, &reference) in pairs {
            visit_row(prediction.into(), reference.into(), 1.0);
        }
    }
}

fn average<P: Copy + Into<f64>, Y: Copy + Into<f64>, W: Copy + Into<f64>>(
    predictions: &[P],
    references: &[Y],
    weights: Option<&[W]>,
    term: impl Fn(f64, f64, f64) -> f64,
) -> f64 {
    if weights.is_none() {
        let total: f64 = predictions
            .iter()
            .zip(references)
            .map(|(&prediction, &reference)| term(prediction.into(), reference.into(), 1.0))
            .sum();
        return total / predictions.len() as f64;
    }
    let mut total = 0.0;
    let mut denominator = 0.0;
    visit(predictions, references, weights, |p, y, w| {
        total += term(p, y, w);
        denominator += w;
    });
    total / denominator
}

fn squared_error<P: Copy + Into<f64>, Y: Copy + Into<f64>, W: Copy + Into<f64>>(
    predictions: &[P],
    references: &[Y],
    weights: Option<&[W]>,
) -> f64 {
    average(predictions, references, weights, |p, y, w| {
        let residual = p - y;
        (w * residual) * residual
    })
}

#[derive(Default)]
struct Totals {
    count: usize,
    weight: f64,
    absolute: f64,
    squared: f64,
    signed: f64,
    max: f64,
    percentage: f64,
    nonzero_error: bool,
    varied_reference: bool,
    varied_error: bool,
    reference_shift: f64,
    error_shift: f64,
    prediction_shift: f64,
    reference_m2: f64,
    error_m2: f64,
    prediction_m2: f64,
    covariance: f64,
}

impl Totals {
    fn variance_score(&self, numerator: f64, exact_zero: bool) -> f64 {
        if exact_zero {
            1.0
        } else if !self.varied_reference {
            0.0
        } else if self.reference_m2 == 0.0 {
            f64::NAN
        } else {
            1.0 - numerator / self.reference_m2
        }
    }

    fn score(&self, metric: Metric) -> f64 {
        match metric {
            Metric::Mae => self.absolute / self.weight,
            Metric::Mse => self.squared / self.weight,
            Metric::Rmse => (self.squared / self.weight).sqrt(),
            Metric::R2 if self.count < 2 => f64::NAN,
            Metric::R2 => self.variance_score(self.squared, !self.nonzero_error),
            Metric::ExplainedVariance => self.variance_score(self.error_m2, !self.varied_error),
            Metric::MeanError => self.signed / self.weight,
            Metric::MaxError => self.max,
            Metric::Mape => self.percentage / self.weight,
            Metric::Pearson
                if self.count < 2 || self.reference_m2 == 0.0 || self.prediction_m2 == 0.0 =>
            {
                f64::NAN
            }
            Metric::Pearson => {
                (self.covariance / self.reference_m2.sqrt() / self.prediction_m2.sqrt())
                    .clamp(-1.0, 1.0)
            }
        }
    }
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
