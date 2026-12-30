//! Release benchmark of the core production paths, without Python preparation.

use evalrs_core::classification_stats::LabelSlice;
use evalrs_core::float_input::FloatSlice;
use evalrs_core::probability::ProbabilityPlan;
use std::hint::black_box;
use std::time::Instant;

const PROBABILITY: &[&str] = &[
    "log_loss",
    "brier_score",
    "ece",
    "top_k_accuracy_1",
    "top_k_accuracy_2",
];

fn draw(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*state >> 11) as f64 / (1_u64 << 53) as f64
}

fn measure<T>(name: &str, repeats: usize, calls: usize, mut run: impl FnMut() -> T) {
    for _ in 0..3 {
        for _ in 0..calls {
            black_box(run());
        }
    }
    for repeat in 0..repeats {
        let start = Instant::now();
        for _ in 0..calls {
            black_box(run());
        }
        let ns = start.elapsed().as_nanos() as f64 / calls as f64;
        println!("{name},{repeat},{calls},{ns:.3}");
    }
}

fn probability(n: usize, classes: usize, batch: usize, repeats: usize, mut seed: u64) {
    let matrix_size = n.checked_mul(classes).expect("matrix size overflow");
    let mut probabilities = Vec::with_capacity(matrix_size);
    let mut references = Vec::with_capacity(n);
    for _ in 0..n {
        let start = probabilities.len();
        probabilities.extend((0..classes).map(|_| draw(&mut seed) + 0.01));
        let row = &mut probabilities[start..];
        let sum: f64 = row.chunks(32).map(|block| block.iter().sum::<f64>()).sum();
        row.iter_mut().for_each(|p| *p /= sum);
        references.push((draw(&mut seed) * classes as f64) as usize);
    }
    let entire = || {
        (
            FloatSlice::F64(black_box(&probabilities)),
            LabelSlice::Usize(black_box(&references)),
        )
    };
    let plan = ProbabilityPlan::new(PROBABILITY, classes, 15).unwrap();
    let one = ProbabilityPlan::new(&["log_loss"], classes, 15).unwrap();
    let validation_profile =
        ProbabilityPlan::new(&[&format!("top_k_accuracy_{classes}")], classes, 15).unwrap();
    let independent: Vec<_> = PROBABILITY
        .iter()
        .map(|&metric| ProbabilityPlan::new(&[metric], classes, 15).unwrap())
        .collect();
    let mut stats = plan.new_stats().unwrap();
    let (p, y) = entire();
    stats.update(p, y).unwrap();
    let stream = || {
        let mut state = plan.new_stats().unwrap();
        for (p, y) in probabilities
            .chunks(batch * classes)
            .zip(references.chunks(batch))
        {
            state
                .update(FloatSlice::F64(p), LabelSlice::Usize(y))
                .unwrap();
        }
        state.compute()
    };
    for ((_, actual), (_, expected)) in stream().into_iter().zip(stats.compute()) {
        assert!((actual - expected).abs() <= 1e-12 + 1e-10 * expected.abs());
    }
    measure("one_shot_log_loss", repeats, 1, || {
        let (p, y) = entire();
        one.evaluate(p, y).unwrap()
    });
    measure("one_shot_top_k_eq_classes", repeats, 1, || {
        let (p, y) = entire();
        validation_profile.evaluate(p, y).unwrap()
    });
    measure("one_shot_fused", repeats, 1, || {
        let (p, y) = entire();
        plan.evaluate(p, y).unwrap()
    });
    measure("one_shot_independent", repeats, 1, || {
        let (p, y) = entire();
        for single in &independent {
            black_box(single.evaluate(p, y).unwrap());
        }
    });
    let mut update_state = plan.new_stats().unwrap();
    measure("update_with_validation", repeats, 1, || {
        let (p, y) = entire();
        update_state.update(p, y).unwrap();
    });
    measure("stream_and_finalize", repeats, 1, stream);
    measure("finalize", repeats, 1_000, || black_box(&stats).compute());
    let mut destination = plan.new_stats().unwrap();
    measure("merge_nonempty", repeats, 1_000, || {
        destination.merge(black_box(&stats)).unwrap();
        black_box(&destination);
    });
}

fn main() {
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|arg| arg != "--bench")
        .collect();
    let usage = "probability <rows> <classes> <batch> <repeats> <seed>";
    if args.is_empty() || args == ["--help"] {
        println!("{usage}");
        return;
    }
    assert_eq!(args.len(), 5, "{usage}");
    let rows: usize = args[0].parse().unwrap();
    let classes: usize = args[1].parse().unwrap();
    let batch: usize = args[2].parse().unwrap();
    let repeats: usize = args[3].parse().unwrap();
    let seed = args[4].parse().unwrap();
    assert!(rows > 1 && classes > 1 && batch > 0 && repeats > 0);
    assert!(batch.checked_mul(classes).is_some());
    println!("# rows={rows} classes={classes} batch={batch} seed={seed} warmups=3 dtype=f64");
    println!("stage,repeat,calls,nanoseconds_per_call");
    probability(rows, classes, batch, repeats, seed);
}
