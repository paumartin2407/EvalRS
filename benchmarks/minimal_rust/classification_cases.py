"""Single-label and canonical CSR workloads for the Minimal Rust campaign."""

from functools import cache
from types import SimpleNamespace
import warnings

import numpy as np
from sklearn import metrics as sklearn_metrics

import classification as single
import evalrs
import multilabel as sparse
import sparse_optimizations as sparse_fixed
from runner import Workload


SINGLE_COMBINATIONS = {
    "accuracy-weighted-recall": single.PROFILES["cached"],
    "macro-prf": single.MACRO,
    "precision-recall-f1-families": (
        "precision_macro", "recall_macro", "f1_macro",
        "precision_weighted", "recall_weighted", "f1_weighted",
    ),
}
SPARSE_COMBINATIONS = {
    "micro-macro-f1": ("f1_micro", "f1_macro"),
    "sample-f1-jaccard": ("f1_samples", "jaccard_samples"),
}


def _single_numpy(pairs, classes, metrics):
    if metrics == single.PROFILES["all"] or metrics == single.MACRO:
        if sum(len(ref) for _, ref in pairs) == 0:
            return dict.fromkeys(metrics, 0.0)
        return single.fused_numpy(pairs, classes, metrics)
    if single.MATCH_METRICS.issuperset(metrics):
        return single.fused_numpy(pairs, classes, metrics)

    macro_precision = "precision_macro" in metrics
    macro_recall = "recall_macro" in metrics
    macro_f1 = "f1_macro" in metrics
    weighted_precision = "precision_weighted" in metrics
    weighted_f1 = "f1_weighted" in metrics
    balanced_accuracy = "balanced_accuracy" in metrics
    mcc = "mcc" in metrics
    kappa = "cohen_kappa" in metrics
    agreement = mcc or kappa
    matching = bool(single.MATCH_METRICS.intersection(metrics))
    need_prediction = set(metrics) - {"balanced_accuracy", *single.MATCH_METRICS}
    need_true_positives = (
        macro_precision or macro_recall or macro_f1 or weighted_precision or weighted_f1 or balanced_accuracy
    )

    counts = None
    total = correct = 0
    for pred, ref in pairs:
        matches = pred == ref
        total += len(ref)
        batch_counts = (
            np.bincount(pred, minlength=classes) if need_prediction else None,
            np.bincount(ref, minlength=classes),
            np.bincount(ref[matches], minlength=classes) if need_true_positives else None,
        )
        if counts is None:
            counts = batch_counts
        else:
            for accumulated, additional in zip(counts, batch_counts):
                if accumulated is not None:
                    accumulated += additional
        if matching or agreement:
            correct += int(np.count_nonzero(matches))
    if total == 0:
        return dict.fromkeys(metrics, 0.0)

    predicted, support, hits = counts
    scores = {}
    if matching:
        scores["accuracy"] = scores["recall_weighted"] = correct / total
    if macro_precision or macro_recall or macro_f1:
        observed = (predicted + support) != 0
    if macro_precision or weighted_precision:
        precision = single._divide(hits, predicted)
        if macro_precision:
            scores["precision_macro"] = np.mean(precision[observed])
        if weighted_precision:
            scores["precision_weighted"] = np.dot(precision, support) / total
    if macro_recall or balanced_accuracy:
        recall = single._divide(hits, support)
        if macro_recall:
            scores["recall_macro"] = np.mean(recall[observed])
        if balanced_accuracy:
            scores["balanced_accuracy"] = np.mean(recall[support != 0])
    if macro_f1 or weighted_f1:
        f1 = single._divide(2 * hits, predicted + support)
        if macro_f1:
            scores["f1_macro"] = np.mean(f1[observed])
        if weighted_f1:
            scores["f1_weighted"] = np.dot(f1, support) / total
    if agreement:
        pred_float = predicted.astype(np.float64)
        ref_float = support.astype(np.float64)
        expected = np.dot(pred_float, ref_float)
        numerator = correct * total - expected
        if mcc:
            pred_var = np.dot(pred_float, total - pred_float)
            ref_var = np.dot(ref_float, total - ref_float)
            scores["mcc"] = sparse.divide(numerator, np.sqrt(pred_var * ref_var))
        if kappa:
            scores["cohen_kappa"] = sparse.divide(numerator, total * total - expected)
    return {metric: scores[metric] for metric in metrics}


def _single_workload(
    name, samples, classes, batch_size, distribution, *, dtype="int32",
    reference_dtype=None, layout="contiguous", agreement=0.0,
):
    seed = 42
    reference_dtype = reference_dtype or dtype
    if distribution == "constant":
        p = np.zeros(samples, dtype=dtype)
        r = np.zeros(samples, dtype=reference_dtype)
    else:
        p, r = single.labels(samples, classes, seed, distribution)
        if agreement:
            matching = np.random.default_rng(seed + 1).random(samples) < agreement
            p[matching] = r[matching]
        p, r = p.astype(dtype, copy=False), r.astype(reference_dtype, copy=False)
    if layout == "strided":
        p, r = single._strided(p), single._strided(r)
    arrays = p, r
    one_batch = (arrays,)

    @cache
    def oracle():
        return _single_numpy(one_batch, classes, single.PROFILES["all"])

    def reference(metrics):
        scores = oracle()
        return {metric: scores[metric] for metric in metrics}

    @cache
    def sklearn_metadata():
        predicted = np.bincount(p, minlength=classes)
        support = np.bincount(r, minlength=classes)
        return np.flatnonzero(predicted + support), np.count_nonzero(predicted) > 1 and np.count_nonzero(support) > 1

    def comparators(metrics, profile):
        metrics = tuple(metrics)
        if profile == "streaming":
            batches = single._batches(p, r, batch_size)
            return {
                "evalrs_streaming": lambda: single._stream_evalrs(batches, classes, metrics),
                "numpy_trusted": lambda: _single_numpy(batches, classes, metrics),
            }
        result = {"numpy_trusted": lambda: _single_numpy(one_batch, classes, metrics)}
        if not samples:
            return result
        observed, defined_mcc = sklearn_metadata()

        def run_sklearn(grouped):
            return single.sklearn_scores(
                p, r, metrics, observed, grouped=grouped, defined_mcc=defined_mcc,
            )

        if profile in ("A", "B"):
            result["sklearn_independent"] = lambda: run_sklearn(False)
        elif any(
            metric.endswith(("_macro", "_weighted")) and metric != "recall_weighted"
            for metric in metrics
        ):
            result["sklearn_grouped"] = lambda: run_sklearn(True)
        return result

    return Workload(
        domain="classification", name=name, arrays=arrays, metrics=single.PROFILES["all"],
        combinations=SINGLE_COMBINATIONS, reference=reference, comparators=comparators,
        config=dict(samples=samples, classes=classes, batch_size=batch_size, distribution=distribution,
                    dtype=dtype, reference_dtype=reference_dtype, layout=layout, seed=seed,
                    injected_agreement=agreement,
                    sklearn_label_metadata="prepared outside timing"),
    )


def _sparse_numpy(pred, ref, metrics):
    if metrics == sparse.METRICS:
        return sparse.fused_csr_scores(pred, ref)
    rows, classes = pred.shape
    if metrics == ("subset_accuracy",):
        differing = (pred != ref).getnnz(axis=1)
        return {"subset_accuracy": sparse.divide(np.count_nonzero(differing == 0), rows)}

    overlap = pred.multiply(ref).tocsr()
    scores = {}
    if "hamming_loss" in metrics:
        differing = pred.nnz + ref.nnz - 2 * overlap.nnz
        scores["hamming_loss"] = sparse.divide(differing, rows * classes)
    if "f1_micro" in metrics:
        scores["f1_micro"] = sparse.divide(2 * overlap.nnz, pred.nnz + ref.nnz)
    if "f1_macro" in metrics:
        support = np.bincount(pred.indices, minlength=classes) + np.bincount(ref.indices, minlength=classes)
        hits = np.bincount(overlap.indices, minlength=classes)
        scores["f1_macro"] = single._divide(2 * hits, support).sum() / classes

    if any(metric in metrics for metric in ("jaccard_samples", "f1_samples", "subset_accuracy")):
        support = np.add(np.diff(pred.indptr), np.diff(ref.indptr), dtype=np.int64)
        shared = np.diff(overlap.indptr)
        if "jaccard_samples" in metrics:
            scores["jaccard_samples"] = sparse.divide(single._divide(shared, support - shared).sum(), rows)
        if "f1_samples" in metrics:
            scores["f1_samples"] = sparse.divide(single._divide(2.0 * shared, support).sum(), rows)
        if "subset_accuracy" in metrics:
            scores["subset_accuracy"] = sparse.divide(np.count_nonzero(support == 2 * shared), rows)
    return {metric: scores[metric] for metric in metrics}


_SPARSE_SKLEARN = {
    "hamming_loss": (sklearn_metrics.hamming_loss, {}),
    "jaccard_samples": (sklearn_metrics.jaccard_score, {"average": "samples", "zero_division": 0}),
    "subset_accuracy": (sklearn_metrics.accuracy_score, {}),
    "f1_micro": (sklearn_metrics.f1_score, {"average": "micro", "zero_division": 0}),
    "f1_macro": (sklearn_metrics.f1_score, {"average": "macro", "zero_division": 0}),
    "f1_samples": (sklearn_metrics.f1_score, {"average": "samples", "zero_division": 0}),
}


class _Rows:
    def __init__(self, indices, offsets):
        self.indices = indices
        self.offsets = offsets

    def __len__(self):
        return len(self.offsets) - 1

    def __iter__(self):
        for start, end in zip(self.offsets[:-1], self.offsets[1:]):
            yield self.indices[start:end]


def _sparse_workload(
    name, samples, classes, active_labels, overlap, distribution, batch_size,
    *, generator="poisson", dtype="int32", layout="contiguous", empty_rate=0.1, row_skew=False,
):
    args = SimpleNamespace(
        seed=42, samples=samples, rows=samples, classes=classes, active_labels=active_labels,
        active=active_labels, overlap=overlap, distribution=distribution,
        skewed=distribution == "imbalanced", batch_size=batch_size, batch=batch_size,
        empty_rate=empty_rate, row_skew=row_skew, dtype=dtype, mode="streaming",
    )
    if generator == "fixed":
        indicators = sparse_fixed.indicators(sparse_fixed.dataset(args), args)
    else:
        indicators = sparse.generate(args).csr()
    for matrix in indicators:
        matrix.sort_indices()
        assert matrix.has_canonical_format
        matrix.indices = matrix.indices.astype(dtype, copy=False)
        matrix.indptr = matrix.indptr.astype(dtype, copy=False)
    arrays = tuple(value for matrix in indicators for value in (matrix.indices, matrix.indptr))
    if layout == "strided":
        arrays = tuple(single._strided(values) for values in arrays)

    @cache
    def oracle():
        return sparse.set_reference(_Rows(*arrays[:2]), _Rows(*arrays[2:]), classes)

    def reference(metrics):
        scores = oracle()
        return {metric: scores[metric] for metric in metrics}

    @cache
    def labels():
        return np.arange(classes, dtype=np.int32)

    def comparators(metrics, profile):
        metrics = tuple(metrics)
        if profile == "streaming":
            batches = sparse_fixed.batch_views(arrays, args)

            def stream():
                evaluator = evalrs.MultilabelEvaluator(metrics=metrics, num_classes=classes)
                for batch in batches:
                    evaluator.update_sparse(*batch)
                return evaluator.compute()

            return {"evalrs_streaming": stream}
        result = {"scipy_csr_trusted": lambda: _sparse_numpy(*indicators, metrics)}
        if samples and profile in ("A", "B"):
            metric, = metrics
            score, options = _SPARSE_SKLEARN[metric]
            if metric == "f1_macro":
                options = {**options, "labels": labels()}

            def run_sklearn():
                return {metric: score(indicators[1], indicators[0], **options)}

            result["sklearn_independent"] = run_sklearn
        return result

    return Workload(
        domain="multilabel", name=name, arrays=arrays, metrics=sparse.METRICS,
        combinations=SPARSE_COMBINATIONS, reference=reference, comparators=comparators,
        config=dict(samples=samples, classes=classes, active_labels=active_labels, overlap=overlap,
                    distribution=distribution, batch_size=batch_size, empty_rate=empty_rate,
                    row_skew=row_skew, layout=layout, dtype=dtype, seed=args.seed, generator=generator,
                    representation="canonical sorted unique CSR; native offsets and indices use usize",
                    scipy_layout="contiguous"),
    )


def cases():
    with warnings.catch_warnings():
        # sklearn warns about prediction-only classes. Its balanced accuracy
        # deliberately still applies the reference-supported averaging rule.
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        warnings.filterwarnings("ignore", message="A single label was found in 'y_true' and 'y_pred'.*")
        yield from _cases()


def _cases():
    for name, (samples, classes, batch_size) in single.PRESETS.items():
        yield _single_workload(
            name, samples, classes, batch_size,
            "uniform" if name == "small" else "imbalanced",
        )
    for dtype, layout in (("int32", "contiguous"), ("int64", "contiguous"), ("int32", "strided")):
        yield _single_workload(
            f"million-{dtype}-{layout}", 1_000_000, 100, 16_384, "imbalanced", dtype=dtype, layout=layout,
        )
    yield _single_workload("million-uniform-int32", 1_000_000, 100, 16_384, "uniform")
    yield _single_workload("wide-mixed", 100_000, 10_000, 4_096, "uniform", reference_dtype="int64")
    yield _single_workload("binary-balanced", 1_000_000, 2, 16_384, "uniform")
    yield _single_workload("binary-imbalanced", 10_000_000, 2, 131_072, "imbalanced", agreement=0.85)
    yield _single_workload("constant-label", 1_000, 10, 128, "constant")
    yield _single_workload("empty", 0, 3, 32, "uniform")

    for name, config in sparse.PRESETS.items():
        yield _sparse_workload(name, *config)
    yield _sparse_workload("row-skew", 20_000, 1_000, 6, 0.5, "imbalanced", 1024, row_skew=True)
    yield _sparse_workload("large-poisson", 250_000, 1_000, 8, 0.6, "imbalanced", 65_536)

    fixed_cases = (
        ("empty-small", 8_192, 10, 0, 64, 0.6, False),
        ("empty-wide", 8_192, 100_000, 0, 64, 0.6, False),
        ("empty-wide-512", 8_192, 100_000, 0, 512, 0.6, False),
        ("empty-wide-once", 8_192, 100_000, 0, 8_192, 0.6, False),
        ("empty-million-classes", 8_192, 1_000_000, 0, 512, 0.6, False),
        ("wide-skewed", 10_000, 100_000, 1, 64, 0.1, True),
        ("wide-single-row", 1_000, 100_000, 1, 1, 0.9, False),
        ("dispatch-edge", 8_192, 16_384, 4, 128, 0.6, False),
        ("medium", 20_000, 1_000, 5, 512, 0.6, False),
        ("dense", 10_000, 100, 20, 512, 0.6, False),
        ("dense-once", 10_000, 1_000, 100, 10_000, 0.9, False),
        ("interop", 20_000, 1_000, 5, 20_000, 0.6, False),
        ("interop-strided", 20_000, 1_000, 5, 20_000, 0.6, False),
        ("million-rows", 1_000_000, 1_000, 1, 8_192, 0.1, False),
    )
    for name, samples, classes, active, batch, overlap, skewed in fixed_cases:
        yield _sparse_workload(
            name, samples, classes, active, overlap, "imbalanced" if skewed else "uniform", batch,
            generator="fixed", empty_rate=1.0 if active == 0 else 0.0,
            dtype="int64" if name.startswith("interop") else "int32",
            layout="strided" if name.endswith("strided") else "contiguous",
        )
