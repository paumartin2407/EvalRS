# EvalRS metric semantics

This page covers hard-label multiclass and sparse multilabel evaluation. The
[regression contract](regression_contract.md) and
[categorical probability contract](probability_contract.md) define their
respective domains. The [binary ranking contract](binary_ranking_contract.md)
covers ROC AUC and average precision over arbitrary finite scores.

### Python inputs for the floating-point domains

Regression accepts prediction and reference vectors and optional sample weights.
Probability evaluation accepts a rectangular
matrix of probability rows and a vector of integer class IDs. Binary ranking
accepts one score vector and its paired binary reference labels. Vectors and
matrix rows supplied as Python sequences must be lists or tuples. A
floating-point sequence accepts Python floats and Python integers that can be
represented exactly as float64. Booleans and complex values raise `TypeError`.
Probability references follow the same signed integer array and integer
sequence rules as hard-label classification.

NumPy floating-point arrays must be native-endian float32 or float64. Aligned,
packed C-contiguous inputs can be borrowed for the duration of a GIL-protected
call. Strided, reversed, Fortran-ordered, or unaligned buffers are copied in
logical order when their layout requires it. These copies preserve the input
width. The binding holds array guards while Rust reads values without Python
callbacks or GIL release. Regression and probability evaluators retain metric
statistics. Binary ranking retains score-label pairs.
Keep each input and all aliases stable during the call, including against
native writers. NumPy inputs require standard GIL-enabled CPython. Free-threaded
CPython accepts the sequence forms.

Unsupported types, byte orders, and array runtimes raise `TypeError`. Shape
mismatches, invalid finite-value or probability constraints, incompatible
merges, and invalid metric names raise `ValueError`. Converting Python integers
outside the range of the receiving index or floating-point type can raise
`OverflowError`. A Python evaluator cannot merge into itself.

## Inputs and label space

Both evaluation modes require an explicit integer `num_classes > 0`. Valid class IDs are integers from `0` through `num_classes - 1`. The caller maps external labels to these IDs and uses the same mapping for all batches and shards.

The sample index pairs a prediction with its reference. The class ID indexes the configured label space and the per-class counts. In a confusion matrix convention with `C[i, j]`, row `i` is the reference class and column `j` is the predicted class. All Python evaluation APIs take predictions first. The examples below use named inputs to make these roles explicit.

| Class set | Definition |
| --- | --- |
| Observed | Classes appearing in either predictions or references |
| Reference-supported | Classes appearing in the references |
| Configured | All IDs from `0` through `num_classes - 1` |

Multiclass input is a pair of equally long, one-dimensional inputs with exactly one class ID per sample in each input. Each input can be a list, tuple, or a supported NumPy array. Multilabel input is a pair of equally long lists or tuples of rows, where each row is a list or tuple of the active class IDs for one sample. Row order is significant for pairing samples. Within a row, ID order is immaterial and duplicate IDs are invalid. An empty row represents the empty set.

Python sequence elements must be integer IDs. Booleans, floats, strings, and malformed nesting raise `TypeError`. Negative IDs and integers outside the Rust index type's range may raise `OverflowError` on conversion. IDs that fit the index type but exceed the configured bounds raise `ValueError`. Unequal input lengths and duplicate IDs within a multilabel row also raise `ValueError`.

### Flat inputs for sparse multilabel

`evalrs.evaluate_multilabel_sparse` and `MultilabelEvaluator.update_sparse` accept separate class indices and row offsets for predictions and references. Each of the four inputs can independently be a list or tuple of Python integers or a one-dimensional NumPy array of native-endian signed `int32` or `int64`. Each offset sequence starts at zero, is nondecreasing, and ends at the length of its indices. Row `j` is the slice from offset `j` up to offset `j + 1`. Repeated offsets represent empty rows, and offsets `[0]` represent a batch with zero rows. The two sides must contain equal numbers of rows. The same label, metric, update, and merge rules apply to both layouts.

Sparse NumPy arrays follow the runtime, dtype, and layout requirements below. EvalRS reads aligned contiguous arrays directly into Rust-owned native-width index buffers without creating Python integers. NumPy prepares contiguous aligned copies for other layouts. Negative array values and values that cannot fit a native index raise `ValueError`. Prevent concurrent mutation of the arrays and their aliases during the call, including mutation by native writers.

For a SciPy CSR indicator matrix, you can pass `indices` and `indptr` directly when every stored entry means a present label and there are no duplicate coordinates. EvalRS reads only the structural arrays, so an explicit stored zero also represents a present label. Normalize the matrix first if your presence semantics depend on its values. Set `num_classes` to the common column count and use inputs with paired rows and the same column mapping. Within each row, sorted and unsorted indices are accepted.

### NumPy inputs for multiclass

`evaluate` and `Evaluator.update` accept one-dimensional NumPy arrays of native-endian signed `int32` or `int64`. Each argument can independently be a supported array or a supported Python sequence, and the two array dtypes can be mixed. Invalid rank raises `ValueError`. Unsupported dtypes, including bool and floats, and non-native byte order raise `TypeError`. Negative and out-of-range array IDs raise `ValueError` without narrowing or unsigned wraparound. Empty arrays are valid when the other input is also empty.

Read-only and writable arrays are accepted. Aligned, C-contiguous arrays can be borrowed directly for the duration of a GIL-protected call on standard CPython. Strided, reversed, or unaligned arrays are copied in logical order using alignment-safe reads. Both arguments are prepared before either is borrowed. The borrowed path retains no buffer beyond the call and runs without Python callbacks or GIL release while the borrow is active.

Callers must prevent concurrent mutation of the input or any alias during the call, including mutation by native writers. The GIL does not synchronize independent native writers. The module declares that it requires the GIL. NumPy inputs require a standard GIL-enabled CPython build. On a free-threaded build, passing an array raises `TypeError`, including when the interpreter has enabled its GIL. Lists and tuples are available on both builds.

## Zero denominators and empty input

Every undefined ratio in the formulas below returns `0.0`, including a mean with no terms. An empty batch is valid. Every metric reports `0.0` on a state with zero samples. An empty multilabel row is a sample and follows the row-level rules below.

## Single-label multiclass metrics

For class `i`, let `r_i` be the reference support, `p_i` the prediction support, and `t_i` the true-positive count. Let `n = Σ_i r_i = Σ_i p_i` be the sample count and `c = Σ_i t_i` the correct count. Per-class precision is `P_i = t_i / p_i`, recall is `R_i = t_i / r_i`, and F1 is `F_i = 2 t_i / (p_i + r_i)`. Apply the zero-denominator rule to each class before averaging.

| Metric | Formula |
| --- | --- |
| `accuracy` | `c / n` |
| `precision_macro` | Mean of `P_i` over observed classes |
| `recall_macro` | Mean of `R_i` over observed classes |
| `f1_macro` | Mean of `F_i` over observed classes |
| `balanced_accuracy` | Mean of `R_i` over reference-supported classes |
| `mcc` | `(c n − Σ_i p_i r_i) / √((n² − Σ_i p_i²)(n² − Σ_i r_i²))` |
| `cohen_kappa` | `(a − e) / (1 − e)`, with observed agreement `a = c / n` and expected agreement `e = Σ_i (p_i / n)(r_i / n)` for `n > 0` |
| `precision_weighted` | `Σ_i r_i P_i / n` |
| `recall_weighted` | `Σ_i r_i R_i / n = c / n` |
| `f1_weighted` | `Σ_i r_i F_i / n` |

Weighted sums use the complete configured class space. Prediction-only classes contribute zero weight and are included in macro averages with zero recall. Balanced accuracy omits them. Reference-only classes contribute zero precision, recall, and F1. Classes absent from both inputs are excluded from the observed and reference-supported means. They have zero support in weighted scores and add zero to the marginal sums in MCC and kappa.

For weighted recall, each positive reference support cancels its own per-class denominator, so `r_i R_i = t_i`. If `r_i = 0`, both the weighted term and `t_i` are zero. Summing over the complete class space therefore gives the correct count divided by total reference support. EvalRS returns the same score for weighted recall and accuracy, including exact equality at `0.0` on empty input.

Undefined MCC and kappa are both `0.0` in EvalRS. MCC is undefined when either marginal has zero variance, as happens with a constant prediction or reference. Kappa is undefined when the expected agreement is one, as happens when both inputs contain only the same class. Scikit-learn may return `NaN` for that kappa. EvalRS also applies its own zero convention to empty datasets. For nonempty multiclass comparisons, pass the observed label set to scikit-learn's macro and weighted metrics with `zero_division=0`, use its unadjusted balanced accuracy, and pass references as `y_true` and predictions as `y_pred`.

MCC and kappa share the numerator `c n − Σ_i p_i r_i`. For kappa, multiplying the numerator and denominator of `(a − e) / (1 − e)` by `n²` gives the denominator `n² − Σ_i p_i r_i`. Both marginal vectors are nonnegative and sum to `n`, so their dot product and each sum of squares are at most `n²`. With a checked 64-bit sample count, these intermediate values fit in 128-bit unsigned integers. EvalRS performs the subtractions in integer arithmetic before converting to floating point, preserving the sign of a small agreement numerator after large shard merges. MCC converts the two denominator factors separately before multiplying them in floating point.

## Sparse multilabel metrics

For each paired row `j`, let `P_j` and `R_j` be the predicted and reference sets. Define `a_j = |P_j|`, `b_j = |R_j|`, and `h_j = |P_j ∩ R_j|`. The union size is `a_j + b_j − h_j` and the symmetric difference size is `a_j + b_j − 2 h_j`. Let `n` be the number of row pairs and `K = num_classes`. For class `i`, `p_i` and `r_i` count rows containing that class on the respective sides, and `t_i` counts rows containing it on both sides.

| Metric | Formula |
| --- | --- |
| `hamming_loss` | `Σ_j (a_j + b_j − 2 h_j) / (n K)` |
| `jaccard_samples` | `Σ_j [h_j / (a_j + b_j − h_j)] / n` |
| `subset_accuracy` | Number of row pairs with `P_j = R_j`, divided by `n` |
| `f1_micro` | `2 Σ_i t_i / (Σ_i p_i + Σ_i r_i)` |
| `f1_macro` | `Σ_i [2 t_i / (p_i + r_i)] / K`, summed over configured classes |
| `f1_samples` | `Σ_j [2 h_j / (a_j + b_j)] / n` |

An unused configured class contributes zero to macro F1 and is included in its denominator. To compare it to scikit-learn's multilabel macro F1, use indicator columns for all configured IDs, including unused IDs, and set `zero_division=0`. A pair of empty sets contributes zero to sample Jaccard, sample F1, and the Hamming loss numerator. It counts as an exact match for subset accuracy and contributes one row to all sample-count denominators.

## Evaluation, updates, and merges

The Python one-shot signatures are `evaluate(predictions, references, metrics, *, num_classes)` and `evaluate_multilabel(predictions, references, metrics, *, num_classes)`. Each returns the same scores as creating the corresponding evaluator, updating it once, and computing the result. For multiclass requests containing only `accuracy`, `recall_weighted`, or both, `evaluate` validates the labels and counts samples and matches. An `Evaluator` accumulates all per-class counts so its observations can be merged into an evaluator with a different metric plan.

```python
from evalrs import evaluate

scores = evaluate(
    predictions=[0, 0, 2, 1],
    references=[0, 1, 2, 2],
    metrics=["accuracy", "recall_weighted"],
    num_classes=3,
)
```

In each mode, a metric request must be nonempty and contain unique, supported names. Results follow request order. An evaluator's `compute()` can run repeatedly and leaves the state ready for further updates.

Updates add each supplied observation. An invalid update leaves the accumulated state intact. A merge adds the supplied state into the receiving state, which keeps its own metric plan. Merges require matching configured class counts and the same caller-defined ID mapping. The source remains reusable. Merging the same source again adds its data again. Callers are responsible for supplying disjoint shards when they want a result equivalent to processing each observation once. Incompatible class counts and counter overflow are rejected before changing the receiving state. The Python API rejects merging an evaluator into itself.

Metrics are derived from merged counts. Multilabel sample-level Jaccard and F1 also merge their per-row score sums and row counts. Those sums use floating-point addition, so update grouping and merge order can change the last digits. Compare those results within a numerical tolerance.

## Reference compatibility check

Rebuild the extension before running the seeded differential checks against scikit-learn.

```sh
uv run --no-sync maturin develop --locked
uv run --with scikit-learn -- pytest tests/compatibility
```

scikit-learn is an optional test dependency. The default suite skips the compatibility module when scikit-learn is absent.
