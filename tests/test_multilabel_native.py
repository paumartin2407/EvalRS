import inspect

import pytest

from evalrs._native import MultilabelEvaluator, evaluate_multilabel


METRICS = (
    "f1_samples",
    "subset_accuracy",
    "hamming_loss",
    "f1_macro",
    "jaccard_samples",
    "f1_micro",
)


def test_native_signatures_require_keyword_only_num_classes():
    for api in (MultilabelEvaluator, evaluate_multilabel):
        assert (
            inspect.signature(api).parameters["num_classes"].kind
            is inspect.Parameter.KEYWORD_ONLY
        )


def test_multilabel_fixture_preserves_metric_order():
    scores = evaluate_multilabel(
        predictions=[[2, 0], [1], []],
        references=((1, 0), (1,), ()),
        metrics=METRICS,
        num_classes=3,
    )
    assert tuple(scores) == METRICS
    assert scores == pytest.approx(
        {
            "f1_samples": 1 / 2,
            "subset_accuracy": 2 / 3,
            "hamming_loss": 2 / 9,
            "f1_macro": 5 / 9,
            "jaccard_samples": 4 / 9,
            "f1_micro": 2 / 3,
        }
    )


def test_empty_rows_and_never_observed_classes():
    evaluator = MultilabelEvaluator(METRICS, num_classes=4)
    assert evaluator.compute() == dict.fromkeys(METRICS, 0.0)
    assert evaluator.update(predictions=[], references=()) is None
    assert evaluator.compute() == dict.fromkeys(METRICS, 0.0)

    evaluator.update(predictions=([], (), [2]), references=[(), [], (2,)])
    assert evaluator.compute() == pytest.approx(
        {
            "f1_samples": 1 / 3,
            "subset_accuracy": 1.0,
            "hamming_loss": 0.0,
            "f1_macro": 1 / 4,
            "jaccard_samples": 1 / 3,
            "f1_micro": 1.0,
        }
    )


@pytest.mark.parametrize("source_metrics", [METRICS, ("f1_micro",)])
def test_streaming_and_merging_match_one_shot(source_metrics):
    predictions = [[0, 2], [1], [], [3, 0]]
    references = [[0, 1], [1], [], [0]]
    expected = evaluate_multilabel(
        predictions=predictions, references=references, metrics=METRICS, num_classes=4
    )

    streamed = MultilabelEvaluator(METRICS, num_classes=4)
    result = streamed.update(predictions=predictions[:2], references=references[:2])
    assert result is None
    first_scores = streamed.compute()
    assert streamed.compute() == first_scores
    result = streamed.update(predictions=predictions[2:], references=references[2:])
    assert result is None
    assert streamed.compute() == pytest.approx(expected)

    receiving = MultilabelEvaluator(METRICS, num_classes=4)
    receiving.update(predictions=predictions[:2], references=references[:2])
    source = MultilabelEvaluator(source_metrics, num_classes=4)
    source.update(predictions=predictions[2:], references=references[2:])
    source_scores = source.compute()
    assert receiving.merge(source) is None
    assert tuple(receiving.compute()) == METRICS
    assert receiving.compute() == pytest.approx(expected)
    assert source.compute() == source_scores

    recipient = MultilabelEvaluator(METRICS, num_classes=4)
    recipient.merge(source)
    assert recipient.compute() == pytest.approx(
        evaluate_multilabel(
            predictions=predictions[2:],
            references=references[2:],
            metrics=METRICS,
            num_classes=4,
        )
    )


@pytest.mark.parametrize("metrics", [(), ("accuracy",), ("f1_micro", "f1_micro")])
def test_invalid_metric_plans_raise_value_error(metrics):
    with pytest.raises(ValueError):
        MultilabelEvaluator(metrics, num_classes=3)

    with pytest.raises(ValueError):
        evaluate_multilabel(
            predictions=[], references=[], metrics=metrics, num_classes=3
        )


def test_rejects_zero_classes():
    with pytest.raises(ValueError):
        MultilabelEvaluator(METRICS, num_classes=0)


@pytest.mark.parametrize(
    ("predictions", "references", "error"),
    [
        ([[0]], [], ValueError),
        ([[0], [1, 1]], [[0], [1]], ValueError),
        ([[0], [1]], [[0], [1, 1]], ValueError),
        ([[0], [3]], [[0], []], ValueError),
        ([[0], [1]], [[0], [3]], ValueError),
        ({0: [0]}, [[0]], TypeError),
        ([[0]], {0: [0]}, TypeError),
        ([[0], 1], [[0], [1]], TypeError),
        ([[0], {1}], [[0], [1]], TypeError),
        ([[0], [[1]]], [[0], [1]], TypeError),
        ([[0], ["1"]], [[0], [1]], TypeError),
        ([[0], [1.0]], [[0], [1]], TypeError),
        ([[0], [True]], [[0], [1]], TypeError),
        ([[0], [1]], [[0], [False]], TypeError),
        ([[0], [-1]], [[0], [1]], OverflowError),
        ([[0], [2**128]], [[0], [1]], OverflowError),
    ],
)
def test_rejects_invalid_batches_atomically(predictions, references, error):
    evaluator = MultilabelEvaluator(METRICS, num_classes=3)
    evaluator.update(predictions=[[0, 1]], references=[[0]])
    before = evaluator.compute()

    with pytest.raises(error):
        evaluator.update(predictions=predictions, references=references)
    assert evaluator.compute() == before

    assert evaluator.update(predictions=[[]], references=[[]]) is None
    assert evaluator.compute() == pytest.approx(
        evaluate_multilabel(
            predictions=[[0, 1], []],
            references=[[0], []],
            metrics=METRICS,
            num_classes=3,
        )
    )


def test_rejects_incompatible_merge_and_self_merge():
    evaluator = MultilabelEvaluator(METRICS, num_classes=3)
    evaluator.update(predictions=[[1]], references=[[1]])
    before = evaluator.compute()

    other = MultilabelEvaluator(METRICS, num_classes=4)
    with pytest.raises(ValueError):
        evaluator.merge(other)
    assert evaluator.compute() == before

    with pytest.raises(ValueError, match="itself"):
        evaluator.merge(evaluator)
    assert evaluator.compute() == before
