"""Python interface to the EvalRS engine."""

from ._native import (
    Evaluator as Evaluator,
    MultilabelEvaluator as MultilabelEvaluator,
    __version__ as __version__,
    evaluate as evaluate,
    evaluate_multilabel as evaluate_multilabel,
    evaluate_multilabel_sparse as evaluate_multilabel_sparse,
)
