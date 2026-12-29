"""Compare the public multiclass scores with the optional scikit-learn oracle."""

import random

import pytest

import evalrs

sklearn_metrics = pytest.importorskip(
    "sklearn.metrics", reason="multiclass compatibility checks require scikit-learn"
)

METRICS = (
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
)


def _sklearn_scores(predictions, references):
    observed = sorted(set(references) | set(predictions))
    inputs = {"y_true": references, "y_pred": predictions}
    scores = {
        "accuracy": sklearn_metrics.accuracy_score(**inputs, normalize=True),
        "balanced_accuracy": sklearn_metrics.balanced_accuracy_score(
            **inputs, adjusted=False
        ),
        "mcc": sklearn_metrics.matthews_corrcoef(**inputs),
    }
    # Kappa takes the observed labels but names its two arguments y1 and y2.
    scores["cohen_kappa"] = sklearn_metrics.cohen_kappa_score(
        references, predictions, labels=observed, weights=None
    )
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = sklearn_metrics.precision_recall_fscore_support(
            **inputs, labels=observed, average=average, zero_division=0
        )
        scores[f"precision_{average}"] = precision
        scores[f"recall_{average}"] = recall
        scores[f"f1_{average}"] = f1
    return scores


def _assert_matches_sklearn(predictions, references, num_classes):
    actual = evalrs.evaluate(
        predictions=predictions,
        references=references,
        metrics=METRICS,
        num_classes=num_classes,
    )
    expected = _sklearn_scores(predictions, references)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert actual["recall_weighted"] == actual["accuracy"]
    return actual


@pytest.mark.parametrize("seed", range(24))
def test_seeded_multiclass_scores(seed):
    rng = random.Random(seed)
    num_classes = rng.randint(2, 12)
    active = rng.sample(range(num_classes), rng.randint(2, num_classes))
    remaining = rng.randint(len(active), 256) - len(active)

    # Anchor all active classes on both sides so MCC and kappa are defined.
    # Bias the remaining draws toward different classes on each side.
    references = active + rng.choices(
        active, weights=[12] + [1] * (len(active) - 1), k=remaining
    )
    predictions = rng.sample(active, len(active)) + rng.choices(
        active, weights=[1, 8] + [1] * (len(active) - 2), k=remaining
    )
    _assert_matches_sklearn(predictions, references, num_classes)


@pytest.mark.filterwarnings("ignore:y_pred contains classes not in y_true:UserWarning")
def test_prediction_only_reference_only_and_unused_classes():
    actual = _assert_matches_sklearn(
        predictions=[0, 3, 1, 0, 3],
        references=[0, 0, 1, 1, 2],
        num_classes=5,
    )
    assert actual["balanced_accuracy"] == pytest.approx(1 / 3)
    assert actual["recall_macro"] == pytest.approx(1 / 4)


@pytest.mark.parametrize(
    ("predictions", "references"),
    [
        ([1, 1, 1], [1, 1, 1]),  # Both MCC and kappa are undefined.
        ([1, 1, 1], [0, 0, 0]),  # MCC is undefined, kappa is defined as zero.
        ([1, 1, 1], [0, 1, 0]),
        ([0, 1, 0], [1, 1, 1]),
    ],
)
def test_degenerate_mcc_and_kappa_use_evalrs_zero_convention(predictions, references):
    actual = evalrs.evaluate(
        predictions=predictions,
        references=references,
        metrics=["mcc", "cohen_kappa"],
        num_classes=3,
    )
    assert actual == {"mcc": 0.0, "cohen_kappa": 0.0}


def test_empty_input_uses_evalrs_zero_convention():
    actual = evalrs.evaluate(
        predictions=[], references=[], metrics=METRICS, num_classes=4
    )
    assert actual == dict.fromkeys(METRICS, 0.0)
