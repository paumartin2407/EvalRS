//! Planner and shared state for the additional error reductions.

use super::{Metric, Needs, Sum};

#[derive(Clone, Copy)]
pub(super) struct ExpansionNeeds {
    pub(super) base: Needs,
    pub(super) max_error: bool,
    pub(super) mape: bool,
    pub(super) pearson: bool,
}

impl ExpansionNeeds {
    pub(super) const ALL: Self = Self {
        base: Needs::ALL,
        max_error: true,
        mape: true,
        pearson: true,
    };

    pub(super) const fn from_metrics(selected: u16) -> Self {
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

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Extras {
    max_error: f64,
    mape: Sum,
}

impl Extras {
    pub(super) fn add_max(&mut self, absolute_residual: f64) {
        self.max_error = self.max_error.max(absolute_residual);
    }

    pub(super) fn add_mape(&mut self, absolute_residual: f64, reference: f64, weight: f64) {
        self.mape
            .add(weight * percentage(absolute_residual, reference));
    }

    pub(super) fn add_unweighted_mape(&mut self, absolute_residual: f64, reference: f64) {
        self.mape.add(percentage(absolute_residual, reference));
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.add_max(other.max_error);
        self.mape.merge(other.mape);
    }

    pub(super) fn max(&self) -> f64 {
        self.max_error
    }

    pub(super) fn mape_sum(&self) -> f64 {
        self.mape.total()
    }
}

pub(super) fn percentage(absolute_residual: f64, reference: f64) -> f64 {
    absolute_residual / reference.abs().max(f64::EPSILON)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentage_and_maximum_plans_enable_only_requested_statistics() {
        let empty_base = Needs::from_metrics(0);
        let max = ExpansionNeeds::from_metrics(Metric::MaxError.bit());
        assert!(max.max_error && !max.mape && !max.pearson && max.base == empty_base);
        let mape = ExpansionNeeds::from_metrics(Metric::Mape.bit());
        assert!(!mape.max_error && mape.mape && !mape.pearson && mape.base == empty_base);

        let mixed = ExpansionNeeds::from_metrics(
            Metric::Mae.bit() | Metric::Mape.bit() | Metric::Pearson.bit(),
        );
        let mut expected = Needs::from_metrics(Metric::Mae.bit());
        expected.reference_moment = true;
        assert!(!mixed.max_error && mixed.mape && mixed.pearson && mixed.base == expected);

        let legacy = Metric::Mae.bit()
            | Metric::Mse.bit()
            | Metric::Rmse.bit()
            | Metric::R2.bit()
            | Metric::ExplainedVariance.bit()
            | Metric::MeanError.bit();
        let full = ExpansionNeeds::from_metrics(legacy | Metric::Mape.bit());
        assert!(full.base == Needs::ALL);
    }

    #[test]
    fn percentage_merge_preserves_rounding_corrections() {
        let mut large = Extras::default();
        let mut small = Extras::default();
        let big = 2.0_f64.powi(53);
        large.add_unweighted_mape(big, -1.0);
        small.add_unweighted_mape(1.0, 1.0);
        small.add_mape(4.0, 2.0, 0.5);
        // Each separate small term is half an ulp of the dominant term.
        large.merge(small);
        assert_eq!(large.mape_sum(), big + 2.0);
    }
}
