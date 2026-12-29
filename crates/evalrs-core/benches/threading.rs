use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use evalrs_core::classification::ClassificationPlan;
use evalrs_core::classification_stats::{ClassificationStats, LabelSlice};
use evalrs_core::multilabel::{MultilabelPlan, MultilabelStats};

fn array(path: &Path, name: &str) -> Vec<i32> {
    let buffer = std::fs::read(path.join(name)).unwrap();
    assert_eq!(buffer.len() % 4, 0);
    buffer
        .chunks_exact(4)
        .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn peak() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status.lines().find_map(|line| {
                line.strip_prefix("VmHWM:")?
                    .split_whitespace()
                    .next()?
                    .parse()
                    .ok()
            })
        })
        .unwrap_or(0)
}

fn main() {
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|arg| arg != "--bench")
        .collect();
    let [
        directory,
        family,
        mode,
        classes,
        batch,
        metrics,
        warmups,
        repeats,
        jobs,
    ] = args.as_slice()
    else {
        panic!("usage: threading DIR FAMILY MODE CLASSES BATCH METRICS WARMUPS REPEATS JOBS");
    };
    let classes = classes.parse::<usize>().unwrap();
    let batch = batch.parse::<usize>().unwrap();
    let warmups = warmups.parse::<usize>().unwrap();
    let repeats = repeats.parse::<usize>().unwrap();
    let jobs = jobs.parse::<usize>().unwrap();
    let metrics: Vec<_> = metrics.split(',').collect();
    let directory = Path::new(directory);
    let predictions = array(directory, "predictions.bin");
    let references = array(directory, "references.bin");
    if family == "multilabel" {
        let as_usize = |raw: Vec<i32>| {
            raw.into_iter()
                .map(|value| usize::try_from(value).unwrap())
                .collect::<Vec<_>>()
        };
        let po = as_usize(array(directory, "prediction_offsets.bin"));
        let ro = as_usize(array(directory, "reference_offsets.bin"));
        let predictions = as_usize(predictions);
        let references = as_usize(references);
        let plan = MultilabelPlan::new(&metrics).unwrap();
        let rows = po.len() - 1;
        let ranges = ranges(rows, batch, mode);
        // Offsets are batch-local in the public API. Prepare them outside the timer.
        let batches: Vec<_> = ranges
            .into_iter()
            .map(|(start, end)| {
                let p = &predictions[po[start]..po[end]];
                let r = &references[ro[start]..ro[end]];
                let p_offsets: Vec<_> = po[start..=end]
                    .iter()
                    .map(|&offset| offset - po[start])
                    .collect();
                let r_offsets: Vec<_> = ro[start..=end]
                    .iter()
                    .map(|&offset| offset - ro[start])
                    .collect();
                (p, p_offsets, r, r_offsets)
            })
            .collect();
        let small = || {
            let mut stats = MultilabelStats::new(classes).unwrap();
            stats.update_sparse(&[0], &[0, 1], &[0], &[0, 1]).unwrap();
            std::hint::black_box(plan.compute(&stats));
        };
        measure(warmups, repeats, jobs, &small, &|| {
            let mut stats = MultilabelStats::new(classes).unwrap();
            let start = Instant::now();
            for (p, po, r, ro) in &batches {
                stats.update_sparse(p, po, r, ro).unwrap();
            }
            (Some(start.elapsed().as_nanos()), plan.compute(&stats))
        });
    } else {
        let plan = ClassificationPlan::new(&metrics).unwrap();
        let ranges = ranges(predictions.len(), batch, mode);
        let kind = std::env::var("EVALRS_BENCH_LABEL_TYPE").unwrap_or_default();
        match kind.as_str() {
            "int64" => {
                let p: Vec<_> = predictions.into_iter().map(i64::from).collect();
                let r: Vec<_> = references.into_iter().map(i64::from).collect();
                single(
                    classes,
                    mode,
                    batches(&ranges, &p, &r, LabelSlice::I64),
                    &plan,
                    warmups,
                    repeats,
                    jobs,
                );
            }
            "list" => {
                let cast = |values: Vec<i32>| {
                    values
                        .into_iter()
                        .map(|label| label as usize)
                        .collect::<Vec<_>>()
                };
                let p = cast(predictions);
                let r = cast(references);
                single(
                    classes,
                    mode,
                    batches(&ranges, &p, &r, LabelSlice::Usize),
                    &plan,
                    warmups,
                    repeats,
                    jobs,
                );
            }
            _ => single(
                classes,
                mode,
                batches(&ranges, &predictions, &references, LabelSlice::I32),
                &plan,
                warmups,
                repeats,
                jobs,
            ),
        }
    }
}

fn ranges(samples: usize, batch: usize, mode: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < samples {
        let width = match mode {
            "one-shot" => samples,
            "irregular" if ranges.len() % 2 == 1 => (batch / 3).max(1),
            _ => batch,
        };
        let end = (start + width).min(samples);
        ranges.push((start, end));
        start = end;
    }
    ranges
}

fn batches<'a, T>(
    ranges: &[(usize, usize)],
    p: &'a [T],
    r: &'a [T],
    view: impl Fn(&'a [T]) -> LabelSlice<'a>,
) -> Vec<(LabelSlice<'a>, LabelSlice<'a>)> {
    ranges
        .iter()
        .map(|&(start, end)| (view(&p[start..end]), view(&r[start..end])))
        .collect()
}

fn single(
    classes: usize,
    mode: &str,
    batches: Vec<(LabelSlice<'_>, LabelSlice<'_>)>,
    plan: &ClassificationPlan,
    warmups: usize,
    repeats: usize,
    jobs: usize,
) {
    if mode == "one-shot" {
        let [(predictions, references)] = batches.as_slice() else {
            panic!("one-shot benchmark expects one batch");
        };
        let small = || {
            let labels = LabelSlice::I32(&[0]);
            std::hint::black_box(plan.evaluate_labels(classes, labels, labels).unwrap());
        };
        measure(warmups, repeats, jobs, &small, &|| {
            (
                None,
                plan.evaluate_labels(classes, *predictions, *references)
                    .unwrap(),
            )
        });
        return;
    }
    let small = || {
        let mut stats = ClassificationStats::new(classes).unwrap();
        stats
            .update_labels(LabelSlice::I32(&[0]), LabelSlice::I32(&[0]))
            .unwrap();
        std::hint::black_box(plan.compute(&stats));
    };
    measure(warmups, repeats, jobs, &small, &|| {
        let mut stats = ClassificationStats::new(classes).unwrap();
        let start = Instant::now();
        for &(p, r) in &batches {
            stats.update_labels(p, r).unwrap();
        }
        (Some(start.elapsed().as_nanos()), plan.compute(&stats))
    });
}

type Scores = Vec<(&'static str, f64)>;

fn json_update(nanos: Option<u128>) -> String {
    nanos.map_or_else(|| "null".to_owned(), |value| value.to_string())
}

fn measure(
    warmups: usize,
    repeats: usize,
    jobs: usize,
    small: &(impl Fn() + Sync),
    operation: &(impl Fn() -> (Option<u128>, Scores) + Sync),
) {
    let before = peak();
    let small_first = std::env::var("EVALRS_BENCH_SMALL_FIRST").as_deref() == Ok("1");
    let barrier = std::sync::Barrier::new(jobs);
    let operation = || {
        barrier.wait();
        let trial = || {
            let start = Instant::now();
            let (update, scores) = operation();
            (start.elapsed().as_nanos(), update, scores)
        };
        let small_first_ns = if small_first {
            let start = Instant::now();
            small();
            start.elapsed().as_nanos().to_string()
        } else {
            String::from("null")
        };
        let (cold_ns, cold_update, scores) = trial();
        let cold_peak = peak();
        for _ in 0..warmups {
            std::hint::black_box(trial());
        }
        let mut trials = Vec::new();
        for _ in 0..repeats {
            barrier.wait();
            trials.push(trial());
        }
        let wall: Vec<_> = trials.iter().map(|row| row.0).collect();
        let update = trials
            .iter()
            .map(|row| json_update(row.1))
            .collect::<Vec<_>>()
            .join(",");
        let values: Vec<_> = scores.iter().map(|(_, score)| *score).collect();
        format!(
            "{{\"cold_ns\":{cold_ns},\"cold_update_ns\":{},\"small_first_ns\":{small_first_ns},\"warm_ns\":{wall:?},\"warm_update_ns\":[{update}],\"scores\":{values:?},\"prepared_peak_kib\":{before},\"cold_peak_kib\":{cold_peak},\"peak_kib\":{}}}",
            json_update(cold_update),
            peak(),
        )
    };
    std::thread::scope(|scope| {
        if jobs == 1 {
            println!("{}", operation());
        } else {
            let workers: Vec<_> = (0..jobs).map(|_| scope.spawn(operation)).collect();
            for worker in workers {
                println!("{}", worker.join().unwrap());
            }
        }
        io::stdout().flush().unwrap();
    });
}
