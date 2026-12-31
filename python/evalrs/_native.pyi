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
    "RegressionEvaluator",
    "evaluate_regression",
    "ProbabilityEvaluator",
    "evaluate_probabilities",
    "BinaryRankingEvaluator",
    "evaluate_binary_scores",
]

_LabelSequence: TypeAlias = list[int] | tuple[int, ...]
# Array rank and native byte order are checked at runtime.
_IntegerInput: TypeAlias = _LabelSequence | NDArray[np.int32 | np.int64]
_Row = TypeVar("_Row", bound=_LabelSequence)
_PredictionRow = TypeVar("_PredictionRow", bound=_LabelSequence)
_ReferenceRow = TypeVar("_ReferenceRow", bound=_LabelSequence)
_Rows: TypeAlias = list[_Row] | tuple[_Row, ...]
_Real = TypeVar("_Real", bound=float)
_FloatSequence: TypeAlias = list[_Real] | tuple[_Real, ...]
_FloatArray: TypeAlias = NDArray[np.float32 | np.float64]
_FloatInput: TypeAlias = _FloatSequence[_Real] | _FloatArray
_PredictionValue = TypeVar("_PredictionValue", bound=float)
_ReferenceValue = TypeVar("_ReferenceValue", bound=float)
_WeightValue = TypeVar("_WeightValue", bound=float)
_ProbabilityRow = TypeVar(
    "_ProbabilityRow", bound=_FloatSequence[int] | _FloatSequence[float]
)
_ProbabilityInput: TypeAlias = list[_ProbabilityRow] | tuple[_ProbabilityRow, ...] | _FloatArray

def evaluate(
    predictions: _IntegerInput,
    references: _IntegerInput,
    metrics: Sequence[str],
    *,
    num_classes: int,
) -> dict[str, float]: ...

@final
class Evaluator:
    def __new__(cls, /, metrics: Sequence[str], *, num_classes: int) -> Evaluator: ...
    def update(
        self, /, predictions: _IntegerInput, references: _IntegerInput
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
    prediction_indices: _IntegerInput,
    prediction_offsets: _IntegerInput,
    reference_indices: _IntegerInput,
    reference_offsets: _IntegerInput,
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
        prediction_indices: _IntegerInput,
        prediction_offsets: _IntegerInput,
        reference_indices: _IntegerInput,
        reference_offsets: _IntegerInput,
    ) -> None: ...
    def compute(self, /) -> dict[str, float]: ...
    def merge(self, /, other: MultilabelEvaluator) -> None: ...

def evaluate_regression(
    predictions: _FloatInput[_PredictionValue],
    references: _FloatInput[_ReferenceValue],
    metrics: Sequence[str],
    *,
    sample_weight: _FloatInput[_WeightValue] | None = None,
) -> dict[str, float]: ...

@final
class RegressionEvaluator:
    def __new__(
        cls, /, metrics: Sequence[str], *, extended: bool = False
    ) -> RegressionEvaluator: ...
    def update(
        self,
        /,
        predictions: _FloatInput[_PredictionValue],
        references: _FloatInput[_ReferenceValue],
        *,
        sample_weight: _FloatInput[_WeightValue] | None = None,
    ) -> None: ...
    def compute(self, /) -> dict[str, float]: ...
    def merge(self, /, other: RegressionEvaluator) -> None: ...

def evaluate_probabilities(
    probabilities: _ProbabilityInput[_ProbabilityRow],
    references: _IntegerInput,
    metrics: Sequence[str],
    *,
    num_classes: int,
    calibration_bins: int = 15,
    normalization_atol: float = 9.5367431640625e-7,
) -> dict[str, float]: ...

@final
class ProbabilityEvaluator:
    def __new__(
        cls,
        /,
        metrics: Sequence[str],
        *,
        num_classes: int,
        calibration_bins: int = 15,
        normalization_atol: float = 9.5367431640625e-7,
    ) -> ProbabilityEvaluator: ...
    def update(
        self,
        /,
        probabilities: _ProbabilityInput[_ProbabilityRow],
        references: _IntegerInput,
    ) -> None: ...
    def compute(self, /) -> dict[str, float]: ...
    def merge(self, /, other: ProbabilityEvaluator) -> None: ...

def evaluate_binary_scores(
    scores: _FloatInput[_PredictionValue],
    references: _IntegerInput,
    metrics: Sequence[str],
) -> dict[str, float]: ...

@final
class BinaryRankingEvaluator:
    def __new__(cls, /, metrics: Sequence[str]) -> BinaryRankingEvaluator: ...
    def update(
        self, /, scores: _FloatInput[_PredictionValue], references: _IntegerInput
    ) -> None: ...
    def compute(self, /) -> dict[str, float]: ...
    def merge(self, /, other: BinaryRankingEvaluator) -> None: ...
