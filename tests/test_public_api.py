import inspect
from pathlib import Path
import re

import numpy as np
import pytest

import evalrs


_ONE_SHOT_SIGNATURE = "(predictions, references, metrics, *, num_classes)"
_CONSTRUCTOR_SIGNATURE = "(metrics, *, num_classes)"
_SPARSE_ARGUMENTS = (
    "prediction_indices, prediction_offsets, reference_indices, reference_offsets"
)


@pytest.mark.parametrize(
    ("name", "signature"),
    [
        ("evaluate", _ONE_SHOT_SIGNATURE),
        ("evaluate_multilabel", _ONE_SHOT_SIGNATURE),
        ("evaluate_multilabel_sparse", f"({_SPARSE_ARGUMENTS}, metrics, *, num_classes)"),
        ("Evaluator", _CONSTRUCTOR_SIGNATURE),
        ("Evaluator.update", "(self, /, predictions, references)"),
        ("Evaluator.compute", "(self, /)"),
        ("Evaluator.merge", "(self, /, other)"),
        ("MultilabelEvaluator", _CONSTRUCTOR_SIGNATURE),
        ("MultilabelEvaluator.update", "(self, /, predictions, references)"),
        ("MultilabelEvaluator.update_sparse", f"(self, /, {_SPARSE_ARGUMENTS})"),
        ("MultilabelEvaluator.compute", "(self, /)"),
        ("MultilabelEvaluator.merge", "(self, /, other)"),
    ],
)
def test_public_signature_and_docstring(name, signature):
    member = evalrs
    for part in name.split("."):
        member = getattr(member, part)
    assert str(inspect.signature(member)) == signature
    assert inspect.getdoc(member)


def test_public_errors_explain_invalid_inputs():
    with pytest.raises(ValueError, match=r"predictions\[0\].*class ID"):
        evalrs.evaluate(
            predictions=np.array([2], dtype=np.int32),
            references=np.array([0], dtype=np.int64),
            metrics=("accuracy",),
            num_classes=2,
        )
    with pytest.raises(ValueError, match=r"predictions row 0 repeats label 0"):
        evalrs.evaluate_multilabel(
            predictions=((0, 0),),
            references=[[0]],
            metrics=["subset_accuracy"],
            num_classes=2,
        )
    with pytest.raises(ValueError, match=r"prediction offsets must start at zero"):
        evalrs.evaluate_multilabel_sparse(
            prediction_indices=[0],
            prediction_offsets=[1, 1],
            reference_indices=[0],
            reference_offsets=[0, 1],
            metrics=["subset_accuracy"],
            num_classes=2,
        )


def test_readme_python_examples():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    examples = re.findall(r"^```python\n(.*?)^```$", readme.read_text(encoding="utf-8"), re.M | re.S)
    assert examples
    for example in examples:
        exec(compile(example, str(readme), "exec"), {})
