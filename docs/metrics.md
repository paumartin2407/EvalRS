# Implemented metrics by task

Use the metric names below in the `metrics` argument of the corresponding EvalRS Python API.

## Single-label classification

Use `evaluate` for one-shot evaluation and `Evaluator` for streaming. Each sample has one predicted class ID and one reference class ID.

| Metric | What it measures |
| --- | --- |
| `accuracy` | Fraction of predictions that match their reference class. |
| `balanced_accuracy` | Mean recall across classes present in the references. |
| `precision_macro` | Mean per-class precision across classes observed in either input. |
| `recall_macro` | Mean per-class recall across classes observed in either input. |
| `f1_macro` | Mean per-class F1 across classes observed in either input. |
| `precision_weighted` | Mean per-class precision weighted by reference class counts. |
| `recall_weighted` | Mean per-class recall weighted by reference class counts. Equals accuracy. |
| `f1_weighted` | Mean per-class F1 weighted by reference class counts. |
| `mcc` | Matthews correlation coefficient for the predicted and reference classes. |
| `cohen_kappa` | Agreement adjusted for chance using the predicted and reference class frequencies. |

[Single-label classification formulas and edge cases](metric_semantics.md#single-label-multiclass-metrics)

## Sparse multilabel classification

Use `evaluate_multilabel` for nested label sets, `evaluate_multilabel_sparse` for flat indices and offsets, or `MultilabelEvaluator` for streaming. Each sample can have zero or more labels.

| Metric | What it measures |
| --- | --- |
| `hamming_loss` | Fraction of sample–label decisions that disagree. |
| `jaccard_samples` | Mean intersection-over-union of the predicted and reference label sets. |
| `subset_accuracy` | Fraction of samples whose predicted label set exactly matches the reference set. |
| `f1_micro` | F1 computed from counts pooled across all samples and labels. |
| `f1_macro` | Mean per-label F1 across all configured labels, including unused labels. |
| `f1_samples` | Mean F1 across samples, calculated from each pair of label sets. |

[Sparse multilabel formulas and edge cases](metric_semantics.md#sparse-multilabel-metrics)

## Regression

Use `evaluate_regression` for one-shot evaluation and `RegressionEvaluator` for streaming. Each sample pairs a scalar prediction with a scalar reference. All metrics accept optional sample weights.

| Metric | What it measures |
| --- | --- |
| `mae` | Mean absolute prediction error. |
| `mse` | Mean squared prediction error. |
| `rmse` | Square root of mean squared error. |
| `r2` | Coefficient of determination, based on squared error relative to reference variation. |
| `explained_variance` | One minus the ratio of residual variance to reference variance. |
| `mean_error` | Mean signed error, computed as prediction minus reference. |
| `max_error` | Largest absolute error among samples with positive weight. |
| `mape` | Mean absolute error relative to the reference magnitude, with a denominator floor. A value of `1` represents 100%. |
| `pearson` | Pearson correlation coefficient between predictions and references. |

[Regression formulas and edge cases](regression_contract.md)

## Categorical probability evaluation

Use `evaluate_probabilities` for one-shot evaluation and `ProbabilityEvaluator` for streaming. Each sample has a probability for every class and one reference class ID.

| Metric | What it measures |
| --- | --- |
| `log_loss` | Mean negative natural logarithm of the reference-class probability, with a probability floor. |
| `brier_score` | Mean sum of squared differences between the predicted probabilities and the one-hot reference, across all class columns. |
| `top_k_accuracy_<k>` | Fraction of samples whose reference class ranks among the top `k` predicted probabilities. Use names such as `top_k_accuracy_1`, with `k` from `1` through `num_classes`. Ties favor higher class IDs. |
| `ece` | Top-label expected calibration error, computed as the mean absolute gap between confidence and accuracy across fixed-width bins, weighted by the fraction of samples in each bin. |

[Categorical probability formulas and edge cases](probability_contract.md#scores)

## Binary ranking

Use `evaluate_binary_scores` for one-shot evaluation and `BinaryRankingEvaluator` for streaming. Each sample has a finite score and a binary reference label, with `1` indicating the positive class.

| Metric | What it measures |
| --- | --- |
| `roc_auc` | How often a positive sample scores above a negative sample, with half credit for ties. |
| `average_precision` | Sum of precision at each distinct score threshold weighted by the increase in recall at that threshold. |

[Binary ranking formulas and edge cases](binary_ranking_contract.md#metrics)
