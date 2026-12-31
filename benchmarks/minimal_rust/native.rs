#![forbid(unsafe_code)]

//! Native timing on prepared buffers. The Python runner supplies the same
//! represented values and reference scores used for the ready API experiment.

mod classification;
mod probability;
mod ranking;
mod regression;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use evalrs_core::binary_ranking::BinaryRankingPlan;
use evalrs_core::classification::ClassificationPlan;
use evalrs_core::classification_stats::LabelSlice;
use evalrs_core::float_input::FloatSlice;
use evalrs_core::multilabel::{MultilabelPlan, MultilabelStats};
use evalrs_core::probability::ProbabilityPlan;
use evalrs_core::regression::RegressionPlan;

enum Input {
    I32(Vec<i32>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

#[allow(
    clippy::chunks_exact_to_as_chunks,
    reason = "production MSRV is Rust 1.85"
)]
fn decode<T, const N: usize>(bytes: &[u8], decode_element: impl Fn([u8; N]) -> T) -> Vec<T> {
    let elements = bytes.chunks_exact(N);
    assert!(elements.remainder().is_empty());
    elements
        .map(|element| decode_element(element.try_into().unwrap()))
        .collect()
}

impl Input {
    fn load(path: &Path, dtype: &str) -> Self {
        let bytes = fs::read(path).unwrap();
        match dtype {
            "int32" => Self::I32(decode(&bytes, i32::from_ne_bytes)),
            "int64" => Self::I64(decode(&bytes, i64::from_ne_bytes)),
            "float32" => Self::F32(decode(&bytes, f32::from_ne_bytes)),
            "float64" => Self::F64(decode(&bytes, f64::from_ne_bytes)),
            _ => panic!("unsupported dtype {dtype}"),
        }
    }

    fn labels(&self) -> LabelSlice<'_> {
        match self {
            Self::I32(values) => LabelSlice::I32(values),
            Self::I64(values) => LabelSlice::I64(values),
            _ => panic!("expected labels"),
        }
    }

    fn floats(&self) -> FloatSlice<'_> {
        match self {
            Self::F32(values) => FloatSlice::F32(values),
            Self::F64(values) => FloatSlice::F64(values),
            _ => panic!("expected floats"),
        }
    }

    fn indices(&self) -> Vec<usize> {
        match self.labels() {
            LabelSlice::I32(values) => values
                .iter()
                .map(|&x| usize::try_from(x).unwrap())
                .collect(),
            LabelSlice::I64(values) => values
                .iter()
                .map(|&x| usize::try_from(x).unwrap())
                .collect(),
            LabelSlice::Usize(values) => values.to_vec(),
        }
    }
}

enum Scores {
    Static(Vec<(&'static str, f64)>),
    Owned(Vec<(String, f64)>),
}

impl Scores {
    fn append(self, target: &mut BTreeMap<String, f64>) {
        match self {
            Self::Static(scores) => target.extend(scores.into_iter().map(|(k, v)| (k.into(), v))),
            Self::Owned(scores) => target.extend(scores),
        }
    }
}

type Call<'a> = Box<dyn Fn() -> Scores + 'a>;

struct Workload<'a> {
    domain: &'a str,
    classes: usize,
    bins: usize,
    normalization_atol: f64,
    inputs: Vec<Input>,
    sparse: Vec<Vec<usize>>,
}

impl Workload<'_> {
    fn calls(&self, names: &[&str]) -> [Call<'_>; 2] {
        let classes = self.classes;
        match self.domain {
            "classification" => {
                let p = self.inputs[0].labels();
                let y = self.inputs[1].labels();
                let minimal = classification::SingleLabelPlan::new(names);
                let production = ClassificationPlan::new(names).unwrap();
                [
                    Box::new(move || Scores::Static(minimal.evaluate(classes, p, y))),
                    Box::new(move || {
                        Scores::Static(production.evaluate_labels(classes, p, y).unwrap())
                    }),
                ]
            }
            "multilabel" => {
                let [pi, po, yi, yo] = self.sparse.as_slice() else {
                    panic!("expected four sparse buffers");
                };
                let minimal = classification::SparseMultilabelPlan::new(names);
                let production = MultilabelPlan::new(names).unwrap();
                [
                    Box::new(move || Scores::Static(minimal.evaluate(classes, pi, po, yi, yo))),
                    Box::new(move || {
                        let mut stats = MultilabelStats::new(classes).unwrap();
                        stats.update_sparse(pi, po, yi, yo).unwrap();
                        Scores::Static(production.compute(&stats))
                    }),
                ]
            }
            "regression" | "weighted_regression" => {
                let p = self.inputs[0].floats();
                let y = self.inputs[1].floats();
                let minimal = regression::MinimalRegression::new(names);
                let production = RegressionPlan::new(names).unwrap();
                if let Some(w) = self.inputs.get(2).map(Input::floats) {
                    [
                        Box::new(move || Scores::Static(minimal.evaluate(p, y, Some(w)))),
                        Box::new(move || {
                            Scores::Static(production.evaluate_weighted(p, y, w).unwrap())
                        }),
                    ]
                } else {
                    [
                        Box::new(move || Scores::Static(minimal.evaluate(p, y, None))),
                        Box::new(move || Scores::Static(production.evaluate(p, y).unwrap())),
                    ]
                }
            }
            "probability" => {
                let p = self.inputs[0].floats();
                let y = self.inputs[1].labels();
                let minimal = probability::MinimalProbability::new(names, classes, self.bins);
                let production = ProbabilityPlan::new_with_normalization_atol(
                    names,
                    classes,
                    self.bins,
                    self.normalization_atol,
                )
                .unwrap();
                [
                    Box::new(move || Scores::Owned(minimal.evaluate(p, y))),
                    Box::new(move || Scores::Owned(production.evaluate(p, y).unwrap())),
                ]
            }
            "ranking" => {
                let p = self.inputs[0].floats();
                let y = self.inputs[1].labels();
                let minimal = ranking::Plan::new(names);
                let production = BinaryRankingPlan::new(names).unwrap();
                [
                    Box::new(move || Scores::Static(minimal.evaluate(p, y))),
                    Box::new(move || Scores::Static(production.evaluate(p, y).unwrap())),
                ]
            }
            _ => panic!("unknown domain {}", self.domain),
        }
    }
}

struct Agreement {
    valid: bool,
    absolute: f64,
    relative: f64,
}

fn check(calls: &[Call<'_>], expected: &BTreeMap<&str, f64>, tolerance: f64) -> Agreement {
    let mut scores = BTreeMap::new();
    for call in calls {
        call().append(&mut scores);
    }
    let mut valid = scores.len() == expected.len();
    let mut absolute: f64 = 0.0;
    let mut relative: f64 = 0.0;
    for (&name, &value) in expected {
        let Some(&score) = scores.get(name) else {
            valid = false;
            absolute = f64::INFINITY;
            relative = f64::INFINITY;
            continue;
        };
        if score == value || (score.is_nan() && value.is_nan()) {
            continue;
        }
        if !score.is_finite() || !value.is_finite() {
            valid = false;
            absolute = f64::INFINITY;
            relative = f64::INFINITY;
            continue;
        }
        let difference = (score - value).abs();
        absolute = absolute.max(difference);
        relative = relative.max(difference / value.abs());
        valid &= difference <= tolerance.max(tolerance * score.abs().max(value.abs()));
    }
    Agreement {
        valid,
        absolute,
        relative,
    }
}

fn one_workflow(calls: &[Call<'_>]) {
    for call in calls {
        black_box(call());
    }
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    let [
        directory,
        domain,
        classes,
        bins,
        normalization_atol,
        warmups,
        repeats,
        tolerance,
        dtypes @ ..,
    ] = args.as_slice()
    else {
        panic!(
            "expected directory domain classes bins normalization_atol warmups repeats tolerance dtypes..."
        );
    };
    let folder = Path::new(directory);
    let inputs: Vec<_> = dtypes
        .iter()
        .enumerate()
        .map(|(index, dtype)| Input::load(&folder.join(format!("{index}.bin")), dtype))
        .collect();
    let sparse = if domain == "multilabel" {
        inputs.iter().map(Input::indices).collect()
    } else {
        Vec::new()
    };
    let workload = Workload {
        domain,
        classes: classes.parse().unwrap(),
        bins: bins.parse().unwrap(),
        normalization_atol: normalization_atol.parse().unwrap(),
        inputs,
        sparse,
    };
    let warmups: usize = warmups.parse().unwrap();
    let repeats: usize = repeats.parse().unwrap();
    let tolerance: f64 = tolerance.parse().unwrap();

    for (row, line) in fs::read_to_string(folder.join("profiles.tsv"))
        .unwrap()
        .lines()
        .enumerate()
    {
        let mut fields = line.split('\t');
        let independent = fields.next().unwrap() == "B";
        let names: Vec<_> = fields.next().unwrap().split(',').collect();
        let expected = names
            .iter()
            .copied()
            .zip(fields.map(|x| x.parse().unwrap()))
            .collect();
        let [mut minimal, mut production] = [Vec::new(), Vec::new()];
        if independent {
            for name in &names {
                let [a, b] = workload.calls(&[*name]);
                minimal.push(a);
                production.push(b);
            }
        } else {
            let [a, b] = workload.calls(&names);
            minimal.push(a);
            production.push(b);
        }
        let implementations = [minimal, production];
        let agreement = implementations
            .each_ref()
            .map(|calls| check(calls, &expected, tolerance));
        let mut samples = [Vec::new(), Vec::new()];
        for trial in 0..(warmups + repeats) {
            for index in [(trial + row) % 2, (trial + row + 1) % 2] {
                if agreement[index].valid {
                    let start = Instant::now();
                    one_workflow(&implementations[index]);
                    let elapsed = start.elapsed().as_nanos();
                    if trial >= warmups {
                        samples[index].push(elapsed);
                    }
                }
            }
        }
        for (index, name) in ["minimal_rust", "evalrs_core"].into_iter().enumerate() {
            let Agreement {
                valid,
                absolute,
                relative,
            } = agreement[index];
            let timing = samples[index]
                .iter()
                .map(u128::to_string)
                .collect::<Vec<_>>()
                .join(",");
            println!("{row}\t{name}\t{valid}\t{absolute}\t{relative}\t{timing}");
        }
    }
}
