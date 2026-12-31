//! Release benchmark of the production Rust API and isolated diagnostic kernels.

use evalrs_core::float_input::FloatSlice::F64;
use evalrs_core::regression::{RegressionAccumulator, RegressionPlan, RegressionStats};
use std::hint::black_box;
use std::mem::size_of;
use std::time::Instant;

const ALL: &[&str] = &[
    "mae",
    "mse",
    "rmse",
    "r2",
    "explained_variance",
    "mean_error",
    "max_error",
    "mape",
    "pearson",
];

fn draw(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 11) as f64 / (1_u64 << 53) as f64
}

fn measure<T>(name: &str, repeats: usize, calls: usize, mut run: impl FnMut() -> T) {
    for repeat in 0..repeats + 3 {
        let start = Instant::now();
        for _ in 0..calls {
            black_box(run());
        }
        let ns = start.elapsed().as_nanos() as f64 / calls as f64;
        if repeat >= 3 {
            println!("{name},{},{calls},{ns:.3}", repeat - 3);
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|arg| arg != "--bench")
        .collect();
    let usage =
        "regression <rows> <batch> <repeats> <legacy|all|max_error|mape|pearson|variance> <seed>";
    if args.is_empty() || args == ["--help"] {
        println!("{usage}");
        return;
    }
    assert_eq!(args.len(), 5, "{usage}");
    let rows = args[0].parse::<usize>().unwrap();
    let batch = args[1].parse::<usize>().unwrap();
    let repeats = args[2].parse::<usize>().unwrap();
    assert!(rows > 1 && batch > 0 && repeats > 0);
    let metrics = match args[3].as_str() {
        "legacy" => &ALL[..6],
        "all" => ALL,
        "max_error" => &["max_error"][..],
        "mape" => &["mape"][..],
        "pearson" => &["pearson"][..],
        "variance" => &["pearson", "r2", "explained_variance"][..],
        _ => panic!("unknown profile"),
    };
    let mut seed = args[4].parse::<u64>().unwrap();
    println!(
        "# args={args:?} legacy_bytes={} accumulator_handle_bytes={}",
        size_of::<RegressionStats>(),
        size_of::<RegressionAccumulator>()
    );
    println!("case,repeat,calls,nanoseconds_per_call");
    let references: Vec<_> = (0..rows).map(|_| 1.0 + draw(&mut seed)).collect();
    let predictions: Vec<_> = references
        .iter()
        .map(|&reference| reference + 0.1 * (draw(&mut seed) - 0.5))
        .collect();
    let weights: Vec<_> = (0..rows).map(|_| 0.1 + draw(&mut seed)).collect();
    let p = black_box(&predictions);
    let r = black_box(&references);
    let w = black_box(&weights);
    let plan = RegressionPlan::new(metrics).unwrap();

    let update = |weighted: bool| {
        let mut state = RegressionAccumulator::new(&plan, false);
        state
            .update(F64(p), F64(r), weighted.then_some(F64(w)))
            .unwrap();
        state
    };
    let calls = if rows <= 1024 { 128 } else { 1 };
    measure("one_shot", repeats, calls, || {
        plan.evaluate(F64(p), F64(r)).unwrap()
    });
    measure("one_shot_weighted", repeats, calls, || {
        plan.evaluate_weighted(F64(p), F64(r), F64(w)).unwrap()
    });
    measure("update", repeats, calls, || update(false));
    measure("update_weighted", repeats, calls, || update(true));

    for weighted in [false, true] {
        let mut state = update(weighted);
        let source = update(weighted);
        let suffix = if weighted { "_weighted" } else { "" };
        measure(&format!("stream{suffix}"), repeats, calls, || {
            let mut state = RegressionAccumulator::new(&plan, false);
            for ((p, r), w) in p.chunks(batch).zip(r.chunks(batch)).zip(w.chunks(batch)) {
                state
                    .update(F64(p), F64(r), weighted.then_some(F64(w)))
                    .unwrap();
            }
            state.compute(&plan).unwrap()
        });
        measure(&format!("compute{suffix}"), repeats, 1024, || {
            state.compute(&plan).unwrap()
        });
        measure(&format!("merge{suffix}"), repeats, 1024, || {
            state.merge(&source).unwrap();
        });
    }

    // Ordinary inputs only. These probes are neither production equivalents
    // nor an additive decomposition of the fused kernels.
    if args[3] == "all" {
        measure("diagnostic_validation", repeats, calls, || {
            p.iter()
                .zip(r)
                .all(|(&p, &r)| p.is_finite() && r.is_finite() && (p - r).is_finite())
        });
        measure("diagnostic_residual_signed", repeats, calls, || {
            p.iter().zip(r).map(|(&p, &r)| p - r).sum::<f64>()
        });
        measure("diagnostic_residual_absolute", repeats, calls, || {
            p.iter().zip(r).map(|(&p, &r)| (p - r).abs()).sum::<f64>()
        });
        measure("diagnostic_residual_squared", repeats, calls, || {
            p.iter().zip(r).map(|(&p, &r)| (p - r).powi(2)).sum::<f64>()
        });
        measure("diagnostic_residual_percentage", repeats, calls, || {
            p.iter()
                .zip(r)
                .map(|(&p, &r)| (p - r).abs() / r.abs().max(f64::EPSILON))
                .sum::<f64>()
        });
    }
}
