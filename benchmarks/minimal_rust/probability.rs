//! Trusted, benchmark-only probability metrics on prepared row-major buffers.

use evalrs_core::classification_stats::LabelSlice;
use evalrs_core::float_input::FloatSlice;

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
        let mut top_k: Vec<_> = metrics
            .iter()
            .filter_map(|name| name.strip_prefix("top_k_accuracy_"))
            .map(|suffix| suffix.parse::<usize>().unwrap())
            .filter(|&k| k < classes)
            .collect();
        top_k.sort_unstable();

        Self {
            metrics: metrics
                .iter()
                .map(|&name| {
                    let metric = match name {
                        "log_loss" => Metric::LogLoss,
                        "brier_score" => Metric::Brier,
                        "ece" => Metric::Ece,
                        _ => {
                            let k = name
                                .strip_prefix("top_k_accuracy_")
                                .unwrap()
                                .parse()
                                .unwrap();
                            let index = top_k.partition_point(|&threshold| threshold < k);
                            Metric::TopK(index)
                        }
                    };
                    (name.to_owned(), metric)
                })
                .collect(),
            classes,
            bins: if metrics.contains(&"ece") { bins } else { 0 },
            log_loss: metrics.contains(&"log_loss"),
            brier: metrics.contains(&"brier_score"),
            top_k,
        }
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

    fn evaluate_labels<P: Copy + Into<f64>>(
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

    fn evaluate_typed<P: Copy + Into<f64>, L: Copy>(
        &self,
        values: &[P],
        references: &[L],
        as_index: impl Fn(L) -> usize,
    ) -> Vec<(String, f64)> {
        if references.is_empty() {
            return self
                .metrics
                .iter()
                .map(|(name, _)| (name.clone(), f64::NAN))
                .collect();
        }

        let rank = !self.top_k.is_empty();
        let calibrate = self.bins != 0;
        let mut totals = Totals {
            log_loss: 0.0,
            brier: 0.0,
            bins: vec![Bin::default(); self.bins],
            top_hits: vec![0; self.top_k.len()],
        };
        // Top-k with k equal to the class count is determined by the row count.
        // Log loss needs only the reference cell in each row.
        if self.log_loss || self.brier || rank || calibrate {
            for (row, &label) in values.chunks_exact(self.classes).zip(references) {
                let reference = as_index(label);
                let actual = row[reference].into();
                if self.log_loss {
                    totals.log_loss -= actual.max(f64::EPSILON).ln();
                }
                let row_scores = match (self.brier, rank, calibrate) {
                    (false, false, false) => continue,
                    (true, false, false) => scan_brier(row, reference, actual),
                    (false, true, false) => scan_rank(row, reference, actual),
                    (false, false, true) => scan::<false, false, true, _>(row, reference, actual),
                    (true, true, false) => scan::<true, true, false, _>(row, reference, actual),
                    (true, false, true) => scan::<true, false, true, _>(row, reference, actual),
                    (false, true, true) => scan::<false, true, true, _>(row, reference, actual),
                    (true, true, true) => scan::<true, true, true, _>(row, reference, actual),
                };
                if self.brier {
                    totals.brier += row_scores.brier;
                }
                if rank {
                    let first_hit = self.top_k.partition_point(|&k| k <= row_scores.preceding);
                    if let Some(hits) = totals.top_hits.get_mut(first_hit) {
                        *hits += 1;
                    }
                }
                if calibrate {
                    let bin = &mut totals.bins[calibration_bin(row_scores.confidence, self.bins)];
                    bin.confidence += row_scores.confidence;
                    bin.correct += usize::from(row_scores.predicted == reference);
                }
            }
        }

        let mut cumulative = 0;
        for count in &mut totals.top_hits {
            cumulative += *count;
            *count = cumulative;
        }
        let count = references.len() as f64;
        let ece = totals
            .bins
            .into_iter()
            .map(|bin| (bin.correct as f64 - bin.confidence).abs())
            .sum::<f64>()
            / count;
        self.metrics
            .iter()
            .map(|(name, metric)| {
                let score = match metric {
                    Metric::LogLoss => totals.log_loss / count,
                    Metric::Brier => totals.brier / count,
                    Metric::Ece => ece,
                    Metric::TopK(index) => totals
                        .top_hits
                        .get(*index)
                        .map_or(1.0, |&hits| hits as f64 / count),
                };
                (name.clone(), score)
            })
            .collect()
    }
}

#[derive(Clone, Copy, Default)]
struct Bin {
    confidence: f64,
    correct: usize,
}

struct Totals {
    log_loss: f64,
    brier: f64,
    bins: Vec<Bin>,
    top_hits: Vec<usize>,
}

#[derive(Default)]
struct RowScores {
    brier: f64,
    preceding: usize,
    confidence: f64,
    predicted: usize,
}

fn scan_brier<P: Copy + Into<f64>>(row: &[P], reference: usize, actual: f64) -> RowScores {
    let (left, right) = row.split_at(reference);
    let error = actual - 1.0;
    let mut brier = error * error;
    for &value in left.iter().chain(&right[1..]) {
        let probability = value.into();
        brier += probability * probability;
    }
    RowScores {
        brier,
        ..RowScores::default()
    }
}

fn scan_rank<P: Copy + Into<f64>>(row: &[P], reference: usize, actual: f64) -> RowScores {
    let (left, right) = row.split_at(reference);
    let preceding = left.iter().filter(|&&value| value.into() > actual).count()
        + right[1..]
            .iter()
            .filter(|&&value| value.into() >= actual)
            .count();
    RowScores {
        preceding,
        ..RowScores::default()
    }
}

fn scan<const BRIER: bool, const RANK: bool, const ECE: bool, P: Copy + Into<f64>>(
    row: &[P],
    reference: usize,
    actual: f64,
) -> RowScores {
    let mut scores = RowScores::default();
    for (column, &value) in row.iter().enumerate() {
        let probability = value.into();
        if BRIER {
            let error = probability - f64::from(column == reference);
            scores.brier += error * error;
        }
        if RANK {
            scores.preceding +=
                usize::from(probability > actual || (probability == actual && column > reference));
        }
        if ECE && probability >= scores.confidence {
            scores.confidence = probability;
            scores.predicted = column;
        }
    }
    scores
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
