import pytest

from evalrs._native import (
    MultilabelEvaluator,
    evaluate_multilabel,
    evaluate_multilabel_sparse,
)


METRICS = (
    "f1_samples",
    "subset_accuracy",
    "hamming_loss",
    "f1_macro",
    "jaccard_samples",
    "f1_micro",
)


def _scores(predictions, references, metrics=METRICS):
    return evaluate_multilabel(
        predictions=predictions, references=references, metrics=metrics, num_classes=4
    )


def test_flat_one_shot_streaming_and_merges_match_nested_input():
    predictions = [[2, 0], [], [], [1], [3, 0]]
    references = [[1, 0], [], [], [1], []]
    expected = _scores(predictions, references)

    one_shot = evaluate_multilabel_sparse(
        prediction_indices=[2, 0, 1, 3, 0],
        prediction_offsets=(0, 2, 2, 2, 3, 5),
        reference_indices=(1, 0, 1),
        reference_offsets=[0, 2, 2, 2, 3, 3],
        metrics=METRICS,
        num_classes=4,
    )
    assert tuple(one_shot) == METRICS
    assert one_shot == pytest.approx(expected)

    streamed = MultilabelEvaluator(METRICS, num_classes=4)
    assert streamed.update_sparse([2, 0], (0, 2, 2), [1, 0], [0, 2, 2]) is None
    assert streamed.update_sparse([1, 3, 0], (0, 0, 1, 3), [1], [0, 0, 1, 1]) is None
    assert streamed.compute() == pytest.approx(expected)

    receiver = MultilabelEvaluator(METRICS, num_classes=4)
    receiver.update(predictions=predictions[:2], references=references[:2])
    source = MultilabelEvaluator(("f1_micro",), num_classes=4)
    source.update_sparse(
        prediction_indices=[1, 3, 0],
        prediction_offsets=(0, 0, 1, 3),
        reference_indices=[1],
        reference_offsets=(0, 0, 1, 1),
    )
    assert receiver.merge(source) is None
    assert receiver.compute() == pytest.approx(expected)
    assert source.compute() == pytest.approx(
        _scores(predictions[2:], references[2:], ("f1_micro",))
    )


def test_flat_offsets_distinguish_zero_rows_from_empty_rows():
    evaluator = MultilabelEvaluator(METRICS, num_classes=4)
    assert evaluator.update_sparse([], [0], (), (0,)) is None
    assert evaluator.compute() == dict.fromkeys(METRICS, 0.0)
    assert evaluator.update_sparse([], [0, 0, 0], (), (0, 0, 0)) is None
    assert evaluator.compute() == _scores([[], []], [[], []])
    assert evaluator.compute()["subset_accuracy"] == 1.0
    assert evaluator.compute()["f1_samples"] == 0.0


@pytest.mark.parametrize(
    ("indices", "offsets", "error", "match"),
    [
        ([0], [], ValueError, "offsets"),
        ([0], [1, 1], ValueError, "offsets"),
        ([0], [0, 0], ValueError, "offsets"),
        ([0], [0, 2, 1], ValueError, "offsets"),
        ([0], [0, 2], ValueError, "offsets"),
        ([0], [0, 0, 0, 1], ValueError, "rows"),
        ([0, 4], [0, 1, 2], ValueError, "label"),
        ([0, 1, 1], [0, 1, 3], ValueError, "repeats"),
        ([0], [0, True, 1], TypeError, None),
        ([False], [0, 0, 1], TypeError, None),
        ([0], [0, -1, 1], OverflowError, None),
        (range(1), [0, 0, 1], TypeError, None),
    ],
)
@pytest.mark.parametrize("bad_side", [0, 2], ids=["predictions", "references"])
def test_flat_rejection_is_atomic_and_followed_by_valid_update(
    indices, offsets, error, match, bad_side
):
    evaluator = MultilabelEvaluator(METRICS, num_classes=4)
    evaluator.update(predictions=[[1]], references=[[1]])
    before = evaluator.compute()
    inputs = [[0], [0, 0, 1], [0], [0, 0, 1]]
    inputs[bad_side : bad_side + 2] = indices, offsets

    with pytest.raises(error, match=match):
        evaluator.update_sparse(*inputs)

    assert evaluator.compute() == before
    assert evaluator.update_sparse([2], (0, 1), (), [0, 0]) is None
    assert evaluator.compute() == pytest.approx(_scores([[1], [2]], [[1], []]))
