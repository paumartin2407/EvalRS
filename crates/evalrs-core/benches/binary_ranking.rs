//! Release benchmark of binary ranking's production Rust entry points.

use std::{cmp::Reverse, hint::black_box, time::Instant};

use evalrs_core::{
    binary_ranking::{BinaryRankingPlan, BinaryRankingStats},
    classification_stats::LabelSlice,
    float_input::FloatSlice,
};

fn draw(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    *seed
}

fn measure<T>(name: &str, repeats: usize, mut prepare: impl FnMut() -> T, mut run: impl FnMut(T)) {
    for repeat in 0..repeats + 3 {
        let input = prepare();
        let start = Instant::now();
        run(input);
        let elapsed = start.elapsed().as_nanos();
        if repeat >= 3 {
            println!("{name},{},{elapsed}", repeat - 3);
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|value| value != "--bench")
        .collect();
    let usage = "binary_ranking <rows> <distinct-or-0> <positive-every> <batch> <repeats> <seed> <random|sorted>";
    if args.is_empty() || args == ["--help"] {
        println!("{usage}");
        return;
    }
    assert_eq!(args.len(), 7, "{usage}");
    let rows: usize = args[0].parse().unwrap();
    let distinct: u64 = args[1].parse().unwrap();
    let positive_every: u64 = args[2].parse().unwrap();
    let batch: usize = args[3].parse().unwrap();
    let repeats: usize = args[4].parse().unwrap();
    let mut seed: u64 = args[5].parse().unwrap();
    let sorted = match args[6].as_str() {
        "sorted" => true,
        "random" => false,
        _ => panic!("{usage}"),
    };
    assert!(rows > 1 && positive_every > 1 && batch > 0 && repeats > 0);
    println!(
        "# rows={rows} distinct={distinct} positive_every={positive_every} batch={batch} seed={seed} order={} dtype=f64 warmups=3",
        args[6]
    );
    println!("stage,repeat,nanoseconds");

    let mut generated: Vec<_> = (0..rows)
        .map(|_| {
            let random = draw(&mut seed) >> 11;
            let score = if distinct == 0 {
                random
            } else {
                random % distinct
            };
            let positive = (draw(&mut seed) >> 11) % positive_every == 0;
            (score, i32::from(positive))
        })
        .collect();
    generated[0].1 = 1;
    generated[1].1 = 0;
    if sorted {
        generated.sort_unstable_by_key(|pair| Reverse(pair.0));
    }
    let scores: Vec<_> = generated.iter().map(|&(score, _)| score as f64).collect();
    let references: Vec<_> = generated.iter().map(|&(_, label)| label).collect();
    let plan = BinaryRankingPlan::new(&["roc_auc", "average_precision"]).unwrap();
    let roc = BinaryRankingPlan::new(&["roc_auc"]).unwrap();
    let ap = BinaryRankingPlan::new(&["average_precision"]).unwrap();
    let whole = || {
        (
            FloatSlice::F64(black_box(&scores)),
            LabelSlice::I32(black_box(&references)),
        )
    };
    let build = |scores, references| {
        let mut state = BinaryRankingStats::default();
        state
            .update(FloatSlice::F64(scores), LabelSlice::I32(references))
            .unwrap();
        state
    };

    let (p, y) = whole();
    let expected = plan.evaluate(p, y).unwrap();
    let populated = build(&scores, &references);
    assert_eq!(expected, plan.compute(&populated).unwrap());
    assert_eq!(expected[0], roc.evaluate(p, y).unwrap()[0]);
    assert_eq!(expected[1], ap.evaluate(p, y).unwrap()[0]);

    measure("one_shot_fused", repeats, whole, |(p, y)| {
        black_box(plan.evaluate(p, y).unwrap());
    });
    measure("one_shot_roc_auc", repeats, whole, |(p, y)| {
        black_box(roc.evaluate(p, y).unwrap());
    });
    measure("one_shot_independent", repeats, whole, |(p, y)| {
        black_box(roc.evaluate(p, y).unwrap());
        black_box(ap.evaluate(p, y).unwrap());
    });
    measure("validated_pack", repeats, whole, |(p, y)| {
        let mut state = BinaryRankingStats::default();
        state.update(p, y).unwrap();
        black_box(state);
    });
    measure(
        "compute_with_scratch",
        repeats,
        || (),
        |()| {
            black_box(plan.compute(black_box(&populated)).unwrap());
        },
    );
    measure(
        "stream_and_compute",
        repeats,
        || (),
        |()| {
            let mut state = BinaryRankingStats::default();
            for (scores, references) in scores.chunks(batch).zip(references.chunks(batch)) {
                state
                    .update(FloatSlice::F64(scores), LabelSlice::I32(references))
                    .unwrap();
            }
            black_box(plan.compute(&state).unwrap());
        },
    );
    let mid = rows / 2;
    let source = build(&scores[mid..], &references[mid..]);
    measure(
        "merge_retained",
        repeats,
        || build(&scores[..mid], &references[..mid]),
        |mut state| {
            state.merge(black_box(&source)).unwrap();
            black_box(state);
        },
    );

    // Diagnostics use the same integer ordering but omit packing and
    // reduction. Indirect sorting still needs to gather labels afterward.
    measure(
        "direct_pair_sort_diagnostic",
        repeats,
        || generated.clone(),
        |mut pairs| {
            pairs.sort_unstable_by_key(|pair| Reverse(pair.0));
            black_box(pairs);
        },
    );
    measure(
        "indirect_index_sort_diagnostic",
        repeats,
        || (0..rows).collect::<Vec<_>>(),
        |mut indices| {
            indices.sort_unstable_by_key(|&index| Reverse(generated[index].0));
            black_box(indices);
        },
    );
}
