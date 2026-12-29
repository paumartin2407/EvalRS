import sys

import pytest

import evalrs


PREDICTIONS = (0, 0, 2, 1)
REFERENCES = (0, 1, 2, 2)


def test_evaluate_returns_known_scores_in_request_order():
    metrics = [
        "cohen_kappa",
        "accuracy",
        "f1_macro",
        "mcc",
        "recall_weighted",
        "precision_weighted",
    ]
    scores = evalrs.evaluate(
        predictions=PREDICTIONS,
        references=list(REFERENCES),
        metrics=metrics,
        num_classes=3,
    )
    assert isinstance(scores, dict)
    assert list(scores) == metrics
    assert scores == pytest.approx(
        {
            "cohen_kappa": 3 / 11,
            "accuracy": 0.5,
            "f1_macro": 4 / 9,
            "mcc": 0.3,
            "recall_weighted": 0.5,
            "precision_weighted": 5 / 8,
        }
    )
    assert scores["accuracy"] == scores["recall_weighted"]


def test_multiple_updates_match_one_shot_and_compute_is_repeatable():
    metrics = ("balanced_accuracy", "accuracy")
    evaluator = evalrs.Evaluator(metrics=metrics, num_classes=3)
    assert evaluator.compute() == dict.fromkeys(metrics, 0.0)
    assert (
        evaluator.update(predictions=PREDICTIONS[:2], references=REFERENCES[:2]) is None
    )
    assert (
        evaluator.update(predictions=PREDICTIONS[2:], references=REFERENCES[2:]) is None
    )

    expected = evalrs.evaluate(
        predictions=PREDICTIONS, references=REFERENCES, metrics=metrics, num_classes=3
    )
    assert evaluator.compute() == pytest.approx(expected)
    assert evaluator.compute() == pytest.approx(expected)

    assert evaluator.update(predictions=[1], references=[1]) is None
    assert evaluator.compute()["accuracy"] == pytest.approx(3 / 5)


@pytest.mark.parametrize("source_metric", ["accuracy", "precision_weighted"])
def test_merge_uses_receiving_plan_and_leaves_source_reusable(source_metric):
    metrics = ["f1_macro", "accuracy"]
    receiver = evalrs.Evaluator(metrics=metrics, num_classes=3)
    source = evalrs.Evaluator(metrics=[source_metric], num_classes=3)
    receiver.update(predictions=PREDICTIONS[:2], references=REFERENCES[:2])
    source.update(predictions=PREDICTIONS[2:], references=REFERENCES[2:])
    source_scores = source.compute()

    assert receiver.merge(source) is None
    assert list(receiver.compute()) == metrics
    assert receiver.compute() == pytest.approx({"f1_macro": 4 / 9, "accuracy": 0.5})
    assert source.compute() == source_scores

    second_receiver = evalrs.Evaluator(metrics=["accuracy"], num_classes=3)
    second_receiver.update(predictions=[1], references=[1])
    assert second_receiver.merge(source) is None
    assert second_receiver.compute() == pytest.approx({"accuracy": 2 / 3})
    assert second_receiver.merge(source) is None
    assert second_receiver.compute() == pytest.approx({"accuracy": 3 / 5})
    assert source.compute() == source_scores
    assert source.update(predictions=[1], references=[1]) is None
    assert source.compute() != source_scores


@pytest.mark.parametrize("metrics", [[], ["unknown"], ["accuracy", "accuracy"]])
def test_evaluator_rejects_bad_metric_requests(metrics):
    with pytest.raises(ValueError):
        evalrs.Evaluator(metrics=metrics, num_classes=3)


def test_evaluate_rejects_bad_metrics_and_zero_classes():
    with pytest.raises(ValueError):
        evalrs.evaluate(
            predictions=[], references=[], metrics=["unknown"], num_classes=3
        )
    with pytest.raises(ValueError):
        evalrs.evaluate(
            predictions=[], references=[], metrics=["accuracy"], num_classes=0
        )
    with pytest.raises(ValueError):
        evalrs.Evaluator(metrics=["accuracy"], num_classes=0)


def test_one_shot_match_metrics_do_not_allocate_per_class_counts():
    assert evalrs.evaluate(
        [0, sys.maxsize - 1],
        [1, sys.maxsize - 1],
        ["recall_weighted", "accuracy"],
        num_classes=sys.maxsize,
    ) == {"recall_weighted": 0.5, "accuracy": 0.5}


@pytest.mark.parametrize(
    ("predictions", "references", "error"),
    [
        ([0, 1], [0], ValueError),
        ([0, 3], [0, 1], ValueError),
        ([True], [0], TypeError),
        ([0], [False], TypeError),
        ([1.0], [1], TypeError),
        ([0], ["0"], TypeError),
        ([[0]], [0], TypeError),
        ([0], [(0,)], TypeError),
        ("0", [0], TypeError),
        (range(1), [0], TypeError),
        ([-1], [0], OverflowError),
        ([0], [2**128], OverflowError),
    ],
)
def test_bad_inputs_are_rejected_by_both_paths(predictions, references, error):
    metrics = ["accuracy"]
    evaluator = evalrs.Evaluator(metrics=metrics, num_classes=3)
    evaluator.update(predictions=[1], references=[1])

    with pytest.raises(error):
        evaluator.update(predictions=predictions, references=references)
    assert evaluator.compute() == {"accuracy": 1.0}
    assert evaluator.update(predictions=[0], references=[1]) is None
    assert evaluator.compute() == {"accuracy": 0.5}

    with pytest.raises(error):
        evalrs.evaluate(
            predictions=predictions, references=references, metrics=metrics, num_classes=3
        )


def test_incompatible_and_self_merges_preserve_the_receiving_state():
    evaluator = evalrs.Evaluator(metrics=["accuracy"], num_classes=3)
    evaluator.update(predictions=[1], references=[1])
    other = evalrs.Evaluator(metrics=["accuracy"], num_classes=2)
    other.update(predictions=[0], references=[1])

    with pytest.raises(ValueError):
        evaluator.merge(other)
    with pytest.raises(ValueError, match="itself"):
        evaluator.merge(evaluator)
    assert evaluator.compute() == {"accuracy": 1.0}
    assert other.compute() == {"accuracy": 0.0}


def test_num_classes_is_keyword_only():
    with pytest.raises(TypeError):
        evalrs.Evaluator(["accuracy"], 3)
    with pytest.raises(TypeError):
        evalrs.evaluate([], [], ["accuracy"], 3)
