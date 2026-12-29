use evalrs_core::classification::ClassificationPlan;
use evalrs_core::classification_stats::{ClassificationStats, LabelSlice};
use std::hint::black_box;
use std::time::{Duration, Instant};

const MACRO: &[&str] = &["precision_macro", "recall_macro", "f1_macro"];
const CACHED: &[&str] = &["accuracy", "recall_weighted"];
const ALL: &[&str] = &[
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "balanced_accuracy",
    "mcc",
    "cohen_kappa",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
];

const USAGE: &str = "cargo bench -p evalrs-core --bench classification --locked -- [OPTIONS]
  --samples N              Sample count, at least 2 (default 100000)
  --classes K              Configured classes, fitting int32 (default 100)
  --batch-size N           Streaming chunk size (default 16384)
  --repeats N              Timed repetitions, at least 2 (default 7)
  --warmups N              Untimed repetitions (default 2)
  --seed N                 Unsigned random seed (default 42)
  --distribution NAME      uniform or imbalanced (default uniform)
  --profile NAME           one, weighted-recall, macro, all or cached (default all)
  --workflow NAME          all, one-shot, accumulator, streaming, shard-merge or isolated (default all)
  --acceleration X         Hypothetical counting acceleration (default 4)
";

struct Options {
    samples: usize,
    classes: usize,
    batch_size: usize,
    repeats: usize,
    warmups: usize,
    seed: u64,
    distribution: String,
    profile: String,
    workflow: String,
    acceleration: f64,
}

impl Options {
    fn parse() -> Result<Option<Self>, String> {
        let mut options = Self {
            samples: 100_000,
            classes: 100,
            batch_size: 16_384,
            repeats: 7,
            warmups: 2,
            seed: 42,
            distribution: String::from("uniform"),
            profile: String::from("all"),
            workflow: String::from("all"),
            acceleration: 4.0,
        };
        let mut args = std::env::args().skip(1);
        while let Some(argument) = args.next() {
            if argument == "--help" || argument == "-h" {
                return Ok(None);
            }
            if argument == "--bench" {
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| format!("{argument} requires a value"))?;
            match argument.as_str() {
                "--samples" => options.samples = number(&argument, &value)?,
                "--classes" => options.classes = number(&argument, &value)?,
                "--batch-size" => options.batch_size = number(&argument, &value)?,
                "--repeats" => options.repeats = number(&argument, &value)?,
                "--warmups" => options.warmups = number(&argument, &value)?,
                "--seed" => options.seed = number(&argument, &value)?,
                "--distribution" => options.distribution = value,
                "--profile" => options.profile = value,
                "--workflow" => options.workflow = value,
                "--acceleration" => options.acceleration = number(&argument, &value)?,
                _ => return Err(format!("unknown option {argument}")),
            }
        }
        if options.samples < 2 || options.repeats < 2 || options.batch_size == 0 {
            return Err(
                "samples and repeats must be at least 2, and batch size must be positive".into(),
            );
        }
        if options.classes == 0 || i32::try_from(options.classes - 1).is_err() {
            return Err("classes must be positive and the largest class ID must fit int32".into());
        }
        if !matches!(options.distribution.as_str(), "uniform" | "imbalanced") {
            return Err("distribution must be uniform or imbalanced".into());
        }
        if !matches!(
            options.profile.as_str(),
            "one" | "weighted-recall" | "macro" | "all" | "cached"
        ) {
            return Err("profile must be one, weighted-recall, macro, all or cached".into());
        }
        if !matches!(
            options.workflow.as_str(),
            "all" | "one-shot" | "accumulator" | "streaming" | "shard-merge" | "isolated"
        ) {
            return Err(
                "workflow must be all, one-shot, accumulator, streaming, shard-merge or isolated"
                    .into(),
            );
        }
        if !options.acceleration.is_finite() || options.acceleration < 1.0 {
            return Err("acceleration must be finite and at least 1".into());
        }
        Ok(Some(options))
    }

    fn metrics(&self) -> &[&str] {
        match self.profile.as_str() {
            "one" => &["accuracy"],
            "weighted-recall" => &["recall_weighted"],
            "macro" => MACRO,
            "cached" => CACHED,
            _ => ALL,
        }
    }
}

fn number<T: std::str::FromStr>(argument: &str, value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("invalid {argument}: {value:?}"))
}

struct Random(u64);

impl Random {
    // SplitMix64 makes workloads independent of compiler and library RNG changes.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    fn label(&mut self, classes: u64, imbalanced: bool) -> i32 {
        if classes == 1 || (imbalanced && self.next() % 10 != 0) {
            0
        } else if imbalanced {
            (1 + self.next() % (classes - 1)) as i32
        } else {
            (self.next() % classes) as i32
        }
    }
}

fn labels(options: &Options) -> (Vec<i32>, Vec<i32>) {
    let mut random = Random(options.seed);
    let classes = options.classes as u64;
    let imbalanced = options.distribution == "imbalanced";
    let mut generate = || -> Vec<i32> {
        (0..options.samples)
            .map(|_| random.label(classes, imbalanced))
            .collect()
    };
    (generate(), generate())
}

struct Expected {
    predictions: Vec<u64>,
    references: Vec<u64>,
    true_positives: Vec<u64>,
    total: u64,
    correct: u64,
}

impl Expected {
    fn count(predictions: &[i32], references: &[i32], classes: usize) -> Self {
        let mut expected = Self {
            predictions: vec![0; classes],
            references: vec![0; classes],
            true_positives: vec![0; classes],
            total: predictions.len() as u64,
            correct: 0,
        };
        for (&predicted, &reference) in predictions.iter().zip(references) {
            expected.predictions[predicted as usize] += 1;
            expected.references[reference as usize] += 1;
            if predicted == reference {
                expected.true_positives[predicted as usize] += 1;
                expected.correct += 1;
            }
        }
        expected
    }

    fn check(&self, stats: &ClassificationStats) {
        assert_eq!(stats.total(), self.total);
        assert_eq!(stats.correct(), self.correct);
        assert_eq!(stats.prediction_counts(), self.predictions);
        assert_eq!(stats.reference_counts(), self.references);
        assert_eq!(stats.true_positives(), self.true_positives);
    }
}

fn timed<T>(operation: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let result = black_box(operation());
    (result, start.elapsed())
}

fn construct(classes: usize) -> ClassificationStats {
    ClassificationStats::new(black_box(classes)).expect("construct accumulator")
}

fn update(stats: &mut ClassificationStats, predictions: &[i32], references: &[i32]) {
    stats
        .update_labels(
            black_box(LabelSlice::I32(predictions)),
            black_box(LabelSlice::I32(references)),
        )
        .expect("update accumulator");
}

fn populated(classes: usize, predictions: &[i32], references: &[i32]) -> ClassificationStats {
    let mut stats = construct(classes);
    update(&mut stats, predictions, references);
    stats
}

fn merge(receiver: &mut ClassificationStats, source: &ClassificationStats) {
    receiver
        .merge(black_box(source))
        .expect("merge accumulators");
}

fn median(mut measurements: Vec<f64>) -> f64 {
    measurements.sort_unstable_by(f64::total_cmp);
    let middle = measurements.len() / 2;
    if measurements.len() % 2 == 0 {
        (measurements[middle - 1] + measurements[middle]) / 2.0
    } else {
        measurements[middle]
    }
}

fn repeat<T>(options: &Options, mut trial: impl FnMut() -> T) -> Vec<T> {
    for _ in 0..options.warmups {
        black_box(trial());
    }
    (0..options.repeats).map(|_| trial()).collect()
}

#[derive(Clone, Copy)]
struct Stages {
    construct: Duration,
    accumulate: Duration,
    compute: Duration,
    merge: Duration,
}

impl Stages {
    fn total(self) -> Duration {
        self.construct + self.accumulate + self.compute + self.merge
    }
}

#[derive(Clone, Copy)]
enum Workflow {
    Accumulator,
    Streaming,
    ShardMerge,
}

impl Workflow {
    fn name(self) -> &'static str {
        match self {
            Self::Accumulator => "full accumulator batch",
            Self::Streaming => "streaming updates",
            Self::ShardMerge => "streaming shard merges",
        }
    }
}

struct Workload<'a> {
    options: &'a Options,
    predictions: Vec<i32>,
    references: Vec<i32>,
    expected: Expected,
    plan: ClassificationPlan,
    expected_scores: Vec<(&'static str, f64)>,
}

impl<'a> Workload<'a> {
    fn new(options: &'a Options) -> Self {
        let (predictions, references) = labels(options);
        let expected = Expected::count(&predictions, &references, options.classes);
        let plan = ClassificationPlan::new(options.metrics()).expect("parse metric plan");
        let stats = populated(options.classes, &predictions, &references);
        expected.check(&stats);
        let expected_scores = plan.compute(&stats);
        assert!(expected_scores.iter().all(|(_, score)| score.is_finite()));
        Self {
            options,
            predictions,
            references,
            expected,
            plan,
            expected_scores,
        }
    }

    fn run(&self, workflow: Workflow) -> Stages {
        let classes = self.options.classes;
        let (mut stats, construct_time) = timed(|| construct(classes));
        assert_eq!(stats.total(), 0);
        let mut stages = Stages {
            construct: construct_time,
            accumulate: Duration::ZERO,
            compute: Duration::ZERO,
            merge: Duration::ZERO,
        };
        let batch_size = match workflow {
            Workflow::Accumulator => self.options.samples,
            _ => self.options.batch_size,
        };
        let mut processed = 0;
        for (predictions, references) in self
            .predictions
            .chunks(batch_size)
            .zip(self.references.chunks(batch_size))
        {
            assert_eq!(stats.total(), processed);
            if let Workflow::ShardMerge = workflow {
                let (mut shard, construction) = timed(|| construct(classes));
                assert_eq!(shard.total(), 0);
                stages.construct += construction;
                stages.accumulate += timed(|| update(&mut shard, predictions, references)).1;
                assert_eq!(shard.total(), predictions.len() as u64);
                stages.merge += timed(|| merge(&mut stats, &shard)).1;
            } else {
                stages.accumulate += timed(|| update(&mut stats, predictions, references)).1;
            }
            processed += predictions.len() as u64;
        }
        let (scores, elapsed) = timed(|| self.plan.compute(black_box(&stats)));
        stages.compute = elapsed;
        assert_eq!(scores, self.expected_scores);
        self.expected.check(&stats);
        stages
    }
}

fn print_one_shot(workload: &Workload<'_>) {
    let options = workload.options;
    let elapsed = repeat(options, || {
        let (scores, elapsed) = timed(|| {
            workload.plan.evaluate_labels(
                black_box(options.classes),
                black_box(LabelSlice::I32(&workload.predictions)),
                black_box(LabelSlice::I32(&workload.references)),
            )
        });
        assert_eq!(scores.expect("evaluate batch"), workload.expected_scores);
        elapsed.as_secs_f64() * 1_000.0
    });
    let total_ms = median(elapsed);
    println!(
        "Production one-shot, prebuilt plan and labels: {total_ms:.6} ms, {:.0} samples/s",
        options.samples as f64 * 1_000.0 / total_ms,
    );
}

fn print_workflow(workload: &Workload<'_>, workflow: Workflow) {
    let options = workload.options;
    let measurements = repeat(options, || workload.run(workflow));
    let stage_ms = |stage: fn(Stages) -> Duration| {
        median(
            measurements
                .iter()
                .map(|&row| stage(row).as_secs_f64() * 1_000.0)
                .collect(),
        )
    };
    let total_ms = stage_ms(Stages::total);
    let accumulation_share = median(
        measurements
            .iter()
            .map(|row| row.accumulate.as_secs_f64() / row.total().as_secs_f64())
            .collect(),
    );
    let upper_bound = 1.0 / (1.0 - accumulation_share + accumulation_share / options.acceleration);
    println!(
        "{:<22} {:>12.6} {:>12.6} {:>12.6} {:>12.6} {:>12.6} {:>14.0} {:>8.2}% {:>8.3}x",
        workflow.name(),
        stage_ms(|row| row.construct),
        stage_ms(|row| row.accumulate),
        stage_ms(|row| row.compute),
        stage_ms(|row| row.merge),
        total_ms,
        options.samples as f64 * 1_000.0 / total_ms,
        100.0 * accumulation_share,
        upper_bound,
    );
}

fn print_isolated(workload: &Workload<'_>) {
    let options = workload.options;
    let midpoint = options.samples / 2;
    let source = populated(
        options.classes,
        &workload.predictions[midpoint..],
        &workload.references[midpoint..],
    );
    let merge_us = repeat(options, || {
        let mut destination = populated(
            options.classes,
            &workload.predictions[..midpoint],
            &workload.references[..midpoint],
        );
        assert_eq!(destination.total(), midpoint as u64);
        assert_eq!(source.total(), (options.samples - midpoint) as u64);
        let (_, elapsed) = timed(|| merge(&mut destination, &source));
        workload.expected.check(&destination);
        elapsed.as_secs_f64() * 1_000_000.0
    });
    println!(
        "Isolated merge, fresh populated destination and reusable source: {:.3} us/op",
        median(merge_us),
    );

    let stats = populated(options.classes, &workload.predictions, &workload.references);
    let timing = repeat(options, || {
        let (scores, elapsed) = timed(|| workload.plan.compute(black_box(&stats)));
        assert_eq!(scores, workload.expected_scores);
        elapsed.as_secs_f64() * 1_000_000.0
    });
    println!(
        "Isolated accumulator finalization, selected metrics: {:.3} us/op",
        median(timing)
    );
}

fn print_environment() {
    let toolchain = std::process::Command::new("rustc")
        .arg("--version")
        .output();
    if let Ok(version) = toolchain {
        println!(
            "Rust toolchain on PATH: {}",
            String::from_utf8_lossy(&version.stdout).trim()
        );
    }
    println!(
        "EvalRS={} OS={} arch={} available logical CPUs={} debug_assertions={}",
        evalrs_core::VERSION,
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism().map_or(0, usize::from),
        cfg!(debug_assertions),
    );
    if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
        if let Some((_, name)) = info
            .lines()
            .find(|line| line.starts_with("model name"))
            .and_then(|line| line.split_once(':'))
        {
            println!("CPU: {}", name.trim());
        }
    }
}

fn main() {
    let options = match Options::parse() {
        Ok(Some(options)) => options,
        Ok(None) => {
            println!("{USAGE}");
            return;
        }
        Err(error) => {
            eprintln!("{error}\n\n{USAGE}");
            std::process::exit(2);
        }
    };
    print_environment();
    println!(
        "Native prebuilt int32 slices, samples={} classes={} seed={} distribution={} batch_size={} warmups={} repeats={} profile={}",
        options.samples,
        options.classes,
        options.seed,
        options.distribution,
        options.batch_size,
        options.warmups,
        options.repeats,
        options.profile,
    );
    let workload = Workload::new(&options);
    println!(
        "Timings exclude input generation, plan parsing and checks. Production one-shot includes internal setup and teardown. Staged accumulator totals exclude teardown."
    );
    if matches!(options.workflow.as_str(), "all" | "one-shot") {
        print_one_shot(&workload);
    }
    let workflows: &[Workflow] = match options.workflow.as_str() {
        "one-shot" | "isolated" => &[],
        "accumulator" => &[Workflow::Accumulator],
        "streaming" => &[Workflow::Streaming],
        "shard-merge" => &[Workflow::ShardMerge],
        _ => &[
            Workflow::Accumulator,
            Workflow::Streaming,
            Workflow::ShardMerge,
        ],
    };
    if !workflows.is_empty() {
        println!(
            "Totals and shares are medians of per-repeat stage sums and ratios. Amdahl is a theoretical upper bound for {:.1}x faster validation/counting, excluding threading overhead.",
            options.acceleration,
        );
        println!(
            "{:<22} {:>12} {:>12} {:>12} {:>12} {:>12} {:>14} {:>9} {:>10}",
            "workflow",
            "construct ms",
            "count ms",
            "compute ms",
            "merge ms",
            "total ms",
            "samples/s",
            "count %",
            "Amdahl",
        );
    }
    for &workflow in workflows {
        print_workflow(&workload, workflow);
    }
    if matches!(options.workflow.as_str(), "all" | "isolated") {
        print_isolated(&workload);
    }
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        if let Some(peak) = status.lines().find_map(|line| line.strip_prefix("VmHWM:")) {
            println!(
                "Linux peak RSS (VmHWM, KiB): {}. Scope: this benchmark process, including input setup, checks, warmups and selected workflows.",
                peak.trim().trim_end_matches(" kB"),
            );
        }
    }
}
