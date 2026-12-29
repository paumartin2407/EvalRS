"""Compare sparse multilabel scores and shard merges with scikit-learn."""

import random

import pytest

import evalrs


sklearn_metrics = pytest.importorskip("sklearn.metrics")
scipy_sparse = pytest.importorskip("scipy.sparse")

METRICS = (
    "hamming_loss",
    "jaccard_samples",
    "subset_accuracy",
    "f1_micro",
    "f1_macro",
    "f1_samples",
)


def _csr(rows, num_classes):
    indices = []
    offsets = [0]
    for row in rows:
        indices.extend(row)
        offsets.append(len(indices))
    matrix = scipy_sparse.csr_matrix(
        ([1] * len(indices), indices, offsets), shape=(len(rows), num_classes)
    )
    return matrix, indices, offsets


@pytest.mark.parametrize("seed", range(16))
def test_sparse_multilabel_scores_and_shard_merges(seed):
    rng = random.Random(seed)
    num_classes = rng.randrange(3, 32)
    active = range(num_classes - 1)

    def row():
        return rng.sample(active, rng.randrange(min(len(active), 8) + 1))

    # Include empty pairs, one-sided empty rows, and a configured unused class.
    predictions = [[], [0], []] + [row() for _ in range(23)]
    references = [[], [], [1]] + [row() for _ in range(23)]
    predicted, pred_indices, pred_offsets = _csr(predictions, num_classes)
    reference, ref_indices, ref_offsets = _csr(references, num_classes)
    expected = {
        "hamming_loss": sklearn_metrics.hamming_loss(reference, predicted),
        "jaccard_samples": sklearn_metrics.jaccard_score(
            reference, predicted, average="samples", zero_division=0
        ),
        "subset_accuracy": sklearn_metrics.accuracy_score(reference, predicted),
        **{
            f"f1_{average}": sklearn_metrics.f1_score(
                reference, predicted, average=average, zero_division=0
            )
            for average in ("micro", "macro", "samples")
        },
    }

    sparse = evalrs.evaluate_multilabel_sparse(
        pred_indices,
        pred_offsets,
        ref_indices,
        ref_offsets,
        METRICS,
        num_classes=num_classes,
    )
    streamed = evalrs.MultilabelEvaluator(METRICS, num_classes=num_classes)
    merged = evalrs.MultilabelEvaluator(METRICS, num_classes=num_classes)
    for start in range(0, len(predictions), 7):
        prediction_batch = predictions[start : start + 7]
        reference_batch = references[start : start + 7]
        streamed.update(prediction_batch, reference_batch)
        shard = evalrs.MultilabelEvaluator(["f1_micro"], num_classes=num_classes)
        shard.update(prediction_batch, reference_batch)
        merged.merge(shard)

    for scores in [sparse, streamed.compute(), merged.compute()]:
        assert tuple(scores) == METRICS
        assert scores == pytest.approx(expected, rel=1e-12, abs=1e-12)
