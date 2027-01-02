# Regression metric contract

Each observation is a pair of finite scalar values `(prediction, reference)`
with an optional finite, nonnegative sample weight. Input vectors must be
one-dimensional and have equal lengths. Each Rust input can independently
use binary32 or binary64 floats. Values are widened to binary64 before
subtraction and accumulation. Python accepts lists, tuples and native-endian
NumPy float32 or float64 vectors, subject to the shared [adapter rules](metric_semantics.md#python-inputs-for-the-floating-point-domains).

Let `pᵢ` be the prediction, `yᵢ` the reference and `eᵢ = pᵢ − yᵢ` the
binary64 residual. Set `wᵢ = 1` when weights are omitted. Let `W = Σwᵢ`,
`S = {i | wᵢ > 0}`, and `μₓ = Σwᵢ xᵢ / W`. Write `Cₓ = Σwᵢ(xᵢ − μₓ)²`
and `Cₚᵧ = Σwᵢ(pᵢ − μₚ)(yᵢ − μᵧ)`.

| Metric | Definition |
| --- | --- |
| `mae` | `Σwᵢ abs(eᵢ) / W` |
| `mse` | `Σwᵢ eᵢ² / W` |
| `rmse` | `sqrt(Σwᵢ eᵢ² / W)` |
| `r2` | `1 − Σwᵢ eᵢ² / Cᵧ` |
| `explained_variance` | `1 − Cₑ / Cᵧ` |
| `mean_error` | `Σwᵢ eᵢ / W`, positive for aggregate overprediction |
| `max_error` | `max(abs(eᵢ) for i in S)` |
| `mape` | `Σ(wᵢ abs(eᵢ) / max(abs(yᵢ), 2⁻⁵²)) / W` |
| `pearson` | `Cₚᵧ / (sqrt(Cₚ) sqrt(Cᵧ))` |

MAPE uses binary64 epsilon, `2**-52`, for every input dtype. Negative
references use their absolute value. Zero and near-zero references divide
by epsilon. A score of 1 represents a relative absolute error of 100%.
These conventions match scikit-learn on binary64 inputs.
[scikit-learn MAPE](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html)

The weighted maximum uses the support of the weights. Magnitudes of
positive weights do not affect that score. Pearson reports only the
coefficient. Degenerate Pearson scores are NaN for fewer than two
positive-weight observations or a constant prediction or reference.
A moment that rounds to zero through underflow also yields NaN. Computed
correlations are clamped to `[-1, 1]`.
[SciPy Pearson coefficient](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html)

## Degenerate data and validation

Metrics are returned in request order. An empty metric list, unknown metric
or duplicate metric is an error. Empty inputs, empty states and all-zero
weights produce NaN for every requested metric. Empty and all-zero-weight
updates with valid inputs are no-ops. The R² sample count is the number of
positive-weight observations, so one such observation gives NaN regardless
of its weight. A singleton with positive weight gives explained variance 1.

When the reference is constant on the positive-weight support and the
variance-ratio metric is otherwise defined, a zero numerator gives 1 and
a nonzero numerator gives 0. A constant nonzero residual therefore gives
explained variance 1 and R² 0 for constant references with at least two
positive-weight observations. Positive weight defines support for both
constancy and exact-zero checks.

Every prediction, reference and binary64 residual is checked, including
at zero-weight positions. Zero weights make no statistical contribution
after validation. A nonfinite or negative weight, a weight length
mismatch or a nonfinite prediction, reference or residual is an error.
Failed updates and merges leave the receiver unchanged.

## State and merges

One-shot plans collect only the statistics they require. Unweighted plans
using the original six metrics use the legacy accumulator. Unweighted
streaming evaluators with a legacy request retain all six metrics'
statistics and can merge across these plans as before. Requesting any of
`max_error`, `mape` or `pearson`, or constructing an evaluator with
`extended=True`, enables all nine statistics for unweighted streaming.

An extended evaluator accepts unweighted sources with all nine statistics.
A legacy evaluator can merge the legacy statistics from an extended
unweighted source. An extended evaluator receiving a nonempty legacy source
raises an error because the source lacks the maximum, percentage sum and
covariance statistics. Configure legacy-metric shards with `extended=True`
when they will feed an extended receiver.

A weighted update with positive support opts an empty accumulator into
weighted mode. Weighted streaming retains all nine statistics and supports
cross-plan merges. A populated weighted accumulator requires weights on
later nonempty updates. A populated unweighted accumulator cannot add
positive-weight batches or merge a nonempty weighted state. An empty
receiver can adopt the mode of a compatible nonempty source, and empty
sources are no-ops. Merges preserve the source.

Rust callers use `RegressionPlan::evaluate` or `evaluate_weighted`
for a batch and `RegressionAccumulator::new(&plan, extended)` for a
stream. The existing `RegressionStats` supports the six legacy metrics.
Extended values are unavailable when scoring that legacy type directly.

## Numerical range and accumulation

The legacy unweighted accumulator uses a checked `u64` count, compensated
absolute, squared and signed sums, and anchored reference and residual
moments. Centering first on an observed anchor keeps the mean offset small
with large common offsets. Full-statistics batches and selected R² and
explained-variance plans use 256-observation two-pass blocks for large
batches. Smaller batches, other partial moment plans and boundary-scale
inputs use the observation-order Welford path. Narrow one-shot error
requests use dedicated reductions. Compensated error sums follow
observation order within a batch.

Extended plans share the same residual and absolute residual across relevant
metrics. MSE, RMSE and R² share squared error. R², explained variance and
Pearson share the centered reference moment. Pearson also stores the
prediction moment and a compensated prediction-reference covariance. Its
two norm divisions avoid forming a potentially overflowing product of norms.
Unweighted batches that request Pearson use the same 256-row block size
when large enough. Their centered squares and covariance share block
means, with a scalar replay for range-sensitive moments. Large weighted
batches with ordinary-scale moment inputs can also use 256-row blocks.
They retain observation-order compensated raw errors and weight sums,
combine compensated covariance and grouped centered-square terms, and
replay the scalar weighted recurrence for range-sensitive inputs. Small
weighted batches use that scalar recurrence directly.

Weighted reductions maintain a compensated total weight and raw
weighted sufficient statistics. For centered moments, the pairwise term
uses `Wₐ Wᵦ / (Wₐ + Wᵦ)` computed as the smaller weight times the larger
weight's share. The more influential group supplies the anchor for weighted
merges. The raw MAPE ratio is formed before multiplying by weight. A
nonrepresentable ratio therefore fails even if the weighted product could
fit. Weighted squares multiply one factor by weight before the second
factor to avoid forming an unnecessary unweighted square. Raw weighted
products, sums and moments, including the total weight, must be
representable even when a normalized result would fit. A one-shot plan
can therefore accept inputs rejected by a streaming state that retains
additional statistics.
An anchor or mean difference can also overflow before applying a small
weight.

All intermediates use binary64. Very small weights or products can
underflow, including the unnormalized centered moments and pair correction.
Normalizing by a weight sum below one can overflow to infinity when the
final score exceeds the binary64 range. R² and explained variance can
produce negative infinity when their ratio overflows. A nonconstant
reference whose centered sum rounds to zero produces NaN for a variance
ratio with a nonzero numerator, and 1 for an exact-zero numerator. MSE
can underflow before taking its square root, and weighted RMSE also
inherits overflow of the normalized MSE.

Input traversal takes O(N) time and uses fixed native working storage.
Compatible state merges take O(1) time and retained memory. Updates and
merges retain no input or residual arrays. Finalization takes O(M) for M
requested metrics. Strided, reversed and unaligned NumPy arrays may require
an adapter copy, as documented in the shared input rules.

Reductions depend on floating-point grouping. For ordinary-scale data and
well-conditioned scores, compare groupings with `rtol=1e-10` and
`atol=1e-12` and account for matching NaNs. Near overflow, underflow or
strong cancellation, use tolerances appropriate to the inputs and score.
Counts above 2⁵³ remain exact in the integer state, with rounded binary64
conversions during finalization and moment weighting.
