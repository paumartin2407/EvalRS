# Categorical probability evaluation

## Input and configuration

Each observation pairs one reference class ID with one row of probabilities over the same K mutually exclusive classes. Set `num_classes=K` with K ≥ 1 and use a consistent mapping from class IDs in `0..K` to probability columns across batches and shards. The Rust core takes flat row-major `f32` or `f64` probability values, with the row count inferred from the number of labels. It checks the shape product before comparing it with the input length.

Python takes probability inputs of shape `(N, K)` and reference vectors of length N. An empty nested sequence represents zero rows. Probability inputs can be nested lists or tuples, or two-dimensional arrays of native-endian float32 or float64. Reference IDs can be integer lists or tuples, or one-dimensional arrays of native-endian signed int32 or int64. Aligned, C-contiguous arrays can be borrowed on standard GIL-enabled CPython. Strided, reversed, or unaligned arrays are copied in logical order, and float32 arrays retain their dtype. Keep inputs and aliases stable for the duration of a call. The module requires the GIL, and free-threaded builds support sequence inputs. [NumPy memory and runtime policy](metric_semantics.md#numpy-inputs-for-multiclass)

Every probability must be finite and in the closed interval [0, 1]. Set
`normalization_atol` to a finite absolute tolerance in [0, 1). EvalRS
accepts a row when its absolute compensated deviation from one is at
most that tolerance and scores accepted rows as supplied. The core widens
float32 values to float64 exactly and uses a Kahan-compensated float64
comparison. A tolerance of zero requires the compensated deviation to
round to zero. A tolerance below one keeps all-zero rows invalid.

The default is `9.5367431640625e-7` (2⁻²⁰), the earlier tolerance for
float32 arrays. It applies equally to float32, float64 and Python
sequences. Widening a float32 array to float64 or converting it with
`.tolist()` preserves its represented values and acceptance. Computing
new probabilities in float64 can produce different represented
values. Set `normalization_atol=1.7763568394002505e-15` to recover the
earlier float64 and sequence tolerance. In Rust, `ProbabilityPlan::new`
uses the default and `ProbabilityPlan::new_with_normalization_atol`
takes an explicit value.

Requests are nonempty and contain unique metric names. Results follow request order. Each `top_k_accuracy_<k>` name specifies one integer k between 1 and K, in decimal without leading zeroes. A request can contain multiple values of k. Calibration takes a positive number of fixed-width bins (`calibration_bins`, default 15 in Python). Configuration is fixed when an evaluator is constructed. An empty batch is valid. Every requested score is NaN when the evaluator contains zero observations.

## Scores

Let `p[i,j]` be the probability in column j for observation i, and `y[i]` its reference class. Every observation has equal weight.

| Metric | Definition |
| --- | --- |
| `log_loss` | `−Σᵢ ln(max(p[i,y[i]], epsilon)) / N`, with natural logarithms and `epsilon = 2⁻⁵²` for both dtypes. A zero true-class probability contributes 52 ln 2, and a probability of one contributes zero. The floor is the spacing from one to the next higher binary64 value and keeps every row's loss finite. |
| `brier_score` | `Σᵢ Σⱼ (p[i,j] − 1[j = y[i]])² / N`. The true-class residual is squared directly to retain very small losses near certainty. Use all columns for every class count, including K = 2. |
| `top_k_accuracy_<k>` | Fraction of observations whose reference class ranks in the first k entries when ordered by descending probability, then descending class ID. |
| `ece` | Top-label expected calibration error, defined below. |

On the exact simplex Brier ranges from zero to two. Accepted rounding deviations in row mass can extend the upper bound by at most the row tolerance in real arithmetic. With perfectly complementary binary probabilities the score is twice the customary one-column binary Brier. Log loss ranges from zero to 52 ln 2. Top-k accuracy and ECE range from zero to one, up to float64 output rounding.

For ECE, choose the argmax using the same higher-class-ID tie rule as top-k. Record the confidence as its probability, and correctness when the predicted class equals the reference ID. With B bins, the interior edges are `j / B` rounded to float64 for j from 1 through B − 1. Each bin includes its lower edge and excludes its upper edge. Confidence zero belongs to the first bin, and confidence one belongs to the last. For a nonempty bin, let `n` be its count, `s` its confidence sum, and `q` its correct count. Its contribution is `(n / N) × abs(q / n − s / n)`. Sum the contributions across nonempty bins.

For comparisons with scikit-learn, supply the whole ordered label space. Its top-k tie convention agrees with EvalRS. Explicitly use the sum across all probability columns when comparing Brier scores. The logarithmic loss conventions can differ at the endpoints and for float32 clipping. For exact contract comparisons, apply the same float64 lower clipping and leave a true-class probability of one unchanged. Compare ECE with a reference using the bins and tie-breaking rules above.

## Streaming and complexity

The selected plan stores a checked 64-bit total, compensated log loss and Brier totals when requested, calibration bin counts, confidence sums and correct counts when requested, and integer counts keyed by the first requested top-k threshold that a row qualifies for. Prefix sums recover all requested top-k counts. Class counts, metric sets, active ECE bin settings and normalization tolerances must match to merge. Positive and negative zero count as the same tolerance. Requests with differing order can merge, and a bin setting is irrelevant when ECE is absent. The source remains available after merging. Each merge adds every source observation once for that operation.

A single row traversal validates and sums probabilities while deriving requested squared residuals, confidence and true-class rank. Rank requires counting how many classes precede the reference under the tie rule. The input matrix, a one-hot matrix and sorted class rankings are never stored. A binary search maps each rank to the first qualifying threshold among T selected top-k values. This takes O(log(T + 1)) per row, which is bounded by the O(K) validation pass since T ≤ K. Nonempty updates take O(NK + B + T) time and O(B + T + 1) working memory in the Rust core, with B = 0 when ECE is absent. The additional bin and threshold state holds a batch delta that is committed only after validation and count checks succeed. Merge and score computation each take O(B + T + 1) time. Retained state is O(B + T + 1) regardless of sample count.

An eligible wide row can pass the mass check using an ordinary sum and a conservative rounding-error bound. Rows whose acceptance needs the compensated decision receive a second mass pass. Both paths apply the same tolerance and range checks.

All arithmetic uses float64 after widening inputs. Brier uses summation of nonnegative squared residuals within a row, and log loss, Brier and confidence totals across rows use Neumaier compensation. Count and class comparisons are exact. No finite value in a valid row can cause floating overflow for a checked 64-bit count. Terms below the float64 representable range can underflow to zero. Evaluation after valid merges should agree with one-shot results within normal float64 tolerances, for example `rtol=1e-12` and `atol=1e-14` for like inputs. Comparing separately rounded float32 and float64 data requires a looser tolerance and care near ties, bin edges and the clipping boundary.
