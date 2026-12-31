"""Python interface to the EvalRS engine."""

from ._native import (
    BinaryRankingEvaluator as BinaryRankingEvaluator,
    Evaluator as Evaluator,
    MultilabelEvaluator as MultilabelEvaluator,
    ProbabilityEvaluator as ProbabilityEvaluator,
    RegressionEvaluator as RegressionEvaluator,
    __version__ as __version__,
    evaluate as evaluate,
    evaluate_binary_scores as evaluate_binary_scores,
    evaluate_multilabel as evaluate_multilabel,
    evaluate_multilabel_sparse as evaluate_multilabel_sparse,
    evaluate_probabilities as evaluate_probabilities,
    evaluate_regression as evaluate_regression,
)
