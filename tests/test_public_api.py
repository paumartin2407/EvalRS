import inspect
from pathlib import Path
import re
import sys
import sysconfig

import numpy as np
import pytest

import evalrs


_ONE_SHOT_SIGNATURE = "(predictions, references, metrics, *, num_classes)"
_CONSTRUCTOR_SIGNATURE = "(metrics, *, num_classes)"
_SPARSE_ARGUMENTS = (
    "prediction_indices, prediction_offsets, reference_indices, reference_offsets"
)
_FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
_NUMPY_SUPPORTED = sys.implementation.name == "cpython" and not _FREE_THREADED
_README = Path(__file__).resolve().parents[1] / "README.md"
_README_EXAMPLES = re.findall(
    r"^```python\n(.*?)^```$", _README.read_text(encoding="utf-8"), re.M | re.S
)
assert _README_EXAMPLES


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
            predictions=[2],
            references=(0,),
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


@pytest.mark.skipif(not _FREE_THREADED, reason="requires a free-threaded CPython build")
def test_free_threaded_classification_rejects_arrays_and_accepts_sequences():
    array = np.array([0, 1], dtype=np.int32)
    sequences = [0, 0]
    metrics = ["accuracy"]
    evaluator = evalrs.Evaluator(metrics, num_classes=2)
    for predictions, references in [(array, sequences), (sequences, array)]:
        with pytest.raises(TypeError, match="require a standard GIL-enabled CPython build"):
            evalrs.evaluate(predictions, references, metrics, num_classes=2)
        with pytest.raises(TypeError, match="require a standard GIL-enabled CPython build"):
            evaluator.update(predictions, references)

    assert evaluator.compute() == {"accuracy": 0.0}
    evaluator.update((0, 1), sequences)
    assert evaluator.compute() == evalrs.evaluate((0, 1), sequences, metrics, num_classes=2) == {
        "accuracy": 0.5
    }


@pytest.mark.parametrize("index", range(len(_README_EXAMPLES)), ids=lambda index: f"example-{index + 1}")
def test_readme_python_examples(index):
    example = _README_EXAMPLES[index]
    if "import numpy" in example and not _NUMPY_SUPPORTED:
        pytest.skip("this example requires the standard CPython NumPy adapter")
    exec(compile(example, str(_README), "exec"), {})
