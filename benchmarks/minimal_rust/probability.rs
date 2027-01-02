//! Trusted, benchmark-only probability metrics on prepared row-major buffers.

use evalrs_core::classification_stats::LabelSlice;
use evalrs_core::float_input::FloatSlice;

// Match the production dispatch for the separate rank pass.
const MIN_SPLIT_RANK_CLASSES: usize = 10;

enum Metric {
    LogLoss,
    Brier,
    Ece,
    TopK(usize),
}

pub struct MinimalProbability {
    metrics: Vec<(String, Metric)>,
    classes: usize,
    bins: usize,
    log_loss: bool,
    brier: bool,
    top_k: Vec<usize>,
}

impl MinimalProbability {
    pub fn new(metrics: &[&str], classes: usize, bins: usize) -> Self {
        let mut plan = Self {
            metrics: Vec::with_capacity(metrics.len()),
            classes,
            bins: 0,
            log_loss: false,
            brier: false,
            top_k: Vec::new(),
        };
        for &name in metrics {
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
                    plan.bins = bins;
                    Metric::Ece
                }
                _ => {
                    let k = name
                        .strip_prefix("top_k_accuracy_")
                        .unwrap()
                        .parse()
                        .unwrap();
                    plan.top_k.push(k);
                    Metric::TopK(k)
                }
            };
            plan.metrics.push((name.to_owned(), metric));
        }
        plan.top_k.sort_unstable();
        for (_, metric) in &mut plan.metrics {
            if let Metric::TopK(k) = metric {
                *k = plan.top_k.partition_point(|threshold| threshold < k);
            }
        }
        plan
    }

    pub fn evaluate(
        &self,
        values: FloatSlice<'_>,
        references: LabelSlice<'_>,
    ) -> Vec<(String, f64)> {
        match values {
            FloatSlice::F32(values) => self.evaluate_labels(values, references),
            FloatSlice::F64(values) => self.evaluate_labels(values, references),
        }
    }

    fn evaluate_labels<P: Copy + Into<f64> + PartialOrd>(
        &self,
        values: &[P],
        references: LabelSlice<'_>,
    ) -> Vec<(String, f64)> {
        match references {
            LabelSlice::I32(labels) => self.evaluate_typed(values, labels, |label| label as usize),
            LabelSlice::I64(labels) => self.evaluate_typed(values, labels, |label| label as usize),
            LabelSlice::Usize(labels) => self.evaluate_typed(values, labels, |label| label),
        }
    }

    fn evaluate_typed<P: Copy + Into<f64> + PartialOrd, L: Copy>(
        &self,
        values: &[P],
        references: &[L],
        as_index: impl Fn(L) -> usize,
    ) -> Vec<(String, f64)> {
        let mut batch = BatchStats {
            count: references.len() as u64,
            log_loss: 0.0,
            brier: 0.0,
            bins: vec![Bin::default(); self.bins],
            top_hits: vec![0; self.top_k.len()],
        };
        let measure_rank = self.top_k.first().is_some_and(|&k| k < self.classes);
        let measure_calibration = self.bins != 0;

        // A trusted k=K request is satisfied by the observation count.
        // Log loss needs only the reference cell once row validation is removed.
        if !(self.brier || measure_rank || measure_calibration) {
            if self.log_loss {
                for (row, &label) in values.chunks_exact(self.classes).zip(references) {
                    let true_probability = row[as_index(label)].into();
                    batch.log_loss += -true_probability.max(f64::EPSILON).ln();
                }
            }
            if let Some(hits) = batch.top_hits.first_mut() {
                *hits = batch.count;
            }
            return self.scores(&batch);
        }

        // Match the production row strategy. The trusted wide rank-only path
        // does not need the first pass when no other metric requests it.
        let split_rank = measure_rank && self.classes >= MIN_SPLIT_RANK_CLASSES;
        let measure_inline_rank = measure_rank && !split_rank;
        for (row, &label) in values.chunks_exact(self.classes).zip(references) {
            let reference = as_index(label);
            let true_probability = row[reference].into();
            let mut brier = 0.0;
            let mut confidence = 0.0;
            let mut predicted = 0;
            let mut preceding = 0;

            if self.brier || measure_calibration || measure_inline_rank {
                for (column, &probability) in row.iter().enumerate() {
                    let probability = probability.into();
                    if self.brier {
                        let residual = probability - f64::from(column == reference);
                        brier += residual * residual;
                    }
                    if measure_calibration && probability >= confidence {
                        confidence = probability;
                        predicted = column;
                    }
                    if measure_inline_rank {
                        preceding += usize::from(
                            probability > true_probability
                                || (probability == true_probability && column > reference),
                        );
                    }
                }
            }
            if split_rank {
                let (left, right) = row.split_at(reference);
                let pivot = right[0];
                preceding = left.iter().filter(|&&value| value > pivot).count()
                    + right[1..].iter().filter(|&&value| value >= pivot).count();
            }

            if self.log_loss {
                batch.log_loss += -true_probability.max(f64::EPSILON).ln();
            }
            if self.brier {
                batch.brier += brier;
            }
            if measure_calibration {
                let index = calibration_bin(confidence, self.bins);
                let bin = &mut batch.bins[index];
                bin.count += 1;
                bin.confidence += confidence;
                bin.correct += u64::from(predicted == reference);
            }
            let first_hit = self.top_k.partition_point(|&k| k <= preceding);
            if let Some(hits) = batch.top_hits.get_mut(first_hit) {
                *hits += 1;
            }
        }
        self.scores(&batch)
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

        let mut calibration_error = 0.0;
        for bin in data.bins.iter().filter(|bin| bin.count != 0) {
            calibration_error += (bin.confidence - bin.correct as f64).abs();
        }
        self.metrics
            .iter()
            .map(|(name, metric)| {
                let total = match metric {
                    Metric::LogLoss => data.log_loss,
                    Metric::Brier => data.brier,
                    Metric::Ece => calibration_error,
                    Metric::TopK(index) => top_hits[*index] as f64,
                };
                (name.clone(), total / count)
            })
            .collect()
    }
}

#[derive(Clone, Copy, Default)]
struct Bin {
    count: u64,
    confidence: f64,
    correct: u64,
}

struct BatchStats {
    count: u64,
    log_loss: f64,
    brier: f64,
    bins: Vec<Bin>,
    top_hits: Vec<u64>,
}

fn calibration_bin(confidence: f64, bins: usize) -> usize {
    // The bin contract uses rounded binary64 edges. Multiplication and
    // floor alone can incorrectly put a value on an edge in the lower bin.
    let nearest = (confidence * bins as f64).round() as usize;
    if nearest == 0 {
        0
    } else if nearest >= bins || confidence < nearest as f64 / bins as f64 {
        nearest.min(bins) - 1
    } else {
        nearest
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use evalrs_core::probability::ProbabilityPlan;

    fn compare(
        metrics: &[&str],
        values: FloatSlice<'_>,
        labels: LabelSlice<'_>,
        k: usize,
        bins: usize,
    ) {
        let expected = ProbabilityPlan::new(metrics, k, bins)
            .unwrap()
            .evaluate(values, labels)
            .unwrap();
        let actual = MinimalProbability::new(metrics, k, bins).evaluate(values, labels);
        assert_eq!(expected.len(), actual.len());
        for ((name, want), (actual_name, got)) in expected.into_iter().zip(actual) {
            assert_eq!(name, actual_name);
            assert!(
                (want.is_nan() && got.is_nan()) || (got - want).abs() <= 1e-14 + 1e-12 * want.abs(),
                "{name}: expected {want:?}, got {got:?}",
            );
        }
    }

    #[test]
    fn ties_endpoints_and_thresholds_in_request_order() {
        let metrics = [
            "top_k_accuracy_4",
            "top_k_accuracy_3",
            "log_loss",
            "top_k_accuracy_1",
            "ece",
            "brier_score",
            "top_k_accuracy_2",
        ];
        let values = FloatSlice::F32(&[0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 1.0, 0.0]);
        let labels = LabelSlice::I64(&[2, 0]);
        compare(&metrics, values, labels, 4, 15);
        for metric in metrics {
            compare(&[metric], values, labels, 4, 15);
        }
        compare(
            &["top_k_accuracy_2", "top_k_accuracy_1"],
            values,
            labels,
            4,
            15,
        );
        compare(&["log_loss", "brier_score"], values, labels, 4, 15);
    }

    #[test]
    fn rounded_bin_boundary_and_empty_inputs() {
        let bins = 22;
        let edge = 15.0 / bins as f64;
        let lower = f64::from_bits(edge.to_bits() - 1);
        let values = FloatSlice::F64(&[lower, 1.0 - lower, edge, 1.0 - edge]);
        compare(&["ece"], values, LabelSlice::I32(&[1, 0]), 2, bins);
        compare(
            &["ece", "log_loss", "brier_score", "top_k_accuracy_2"],
            FloatSlice::F64(&[]),
            LabelSlice::Usize(&[]),
            2,
            bins,
        );
        let tail = 2.0_f64.powi(-30);
        compare(
            &["brier_score"],
            FloatSlice::F64(&[1.0 - tail, tail]),
            LabelSlice::Usize(&[0]),
            2,
            bins,
        );
    }
}
