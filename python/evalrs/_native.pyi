from collections.abc import Sequence
from typing import TypeAlias, TypeVar, final

import numpy as np
from numpy.typing import NDArray

__version__: str
__all__ = [
    "__version__",
    "Evaluator",
    "evaluate",
    "evaluate_multilabel_sparse",
    "MultilabelEvaluator",
    "evaluate_multilabel",
]

_LabelSequence: TypeAlias = list[int] | tuple[int, ...]
# Array rank and native byte order are checked at runtime.
_SingleLabelInput: TypeAlias = _LabelSequence | NDArray[np.int32 | np.int64]
_Row = TypeVar("_Row", bound=_LabelSequence)
_PredictionRow = TypeVar("_PredictionRow", bound=_LabelSequence)
_ReferenceRow = TypeVar("_ReferenceRow", bound=_LabelSequence)
_Rows: TypeAlias = list[_Row] | tuple[_Row, ...]

def evaluate(
    predictions: _SingleLabelInput,
    references: _SingleLabelInput,
    metrics: Sequence[str],
    *,
    num_classes: int,
) -> dict[str, float]: ...

@final
class Evaluator:
    def __new__(cls, /, metrics: Sequence[str], *, num_classes: int) -> Evaluator: ...
    def update(
        self, /, predictions: _SingleLabelInput, references: _SingleLabelInput
    ) -> None: ...
    def compute(self, /) -> dict[str, float]: ...
    def merge(self, /, other: Evaluator) -> None: ...

def evaluate_multilabel(
    predictions: _Rows[_PredictionRow],
    references: _Rows[_ReferenceRow],
    metrics: Sequence[str],
    *,
    num_classes: int,
) -> dict[str, float]: ...
def evaluate_multilabel_sparse(
    prediction_indices: _LabelSequence,
    prediction_offsets: _LabelSequence,
    reference_indices: _LabelSequence,
    reference_offsets: _LabelSequence,
    metrics: Sequence[str],
    *,
    num_classes: int,
) -> dict[str, float]: ...

@final
class MultilabelEvaluator:
    def __new__(
        cls, /, metrics: Sequence[str], *, num_classes: int
    ) -> MultilabelEvaluator: ...
    def update(
        self, /, predictions: _Rows[_PredictionRow], references: _Rows[_ReferenceRow]
    ) -> None: ...
    def update_sparse(
        self,
        /,
        prediction_indices: _LabelSequence,
        prediction_offsets: _LabelSequence,
        reference_indices: _LabelSequence,
        reference_offsets: _LabelSequence,
    ) -> None: ...
    def compute(self, /) -> dict[str, float]: ...
    def merge(self, /, other: MultilabelEvaluator) -> None: ...
