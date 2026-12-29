# Exact binary ranking

Each observation pairs one finite real score with an integer reference label.
The positive class is 1 and the negative class is 0. Higher scores indicate
stronger evidence for the positive class. Scores can be any finite
floating-point values, including values outside [0, 1]. Ranking uses their
order and groups equal scores into one threshold. Positive and negative zero
share a threshold. A strictly increasing transformation preserves both
metrics when it preserves the represented order and ties.

Python takes one-dimensional lists, tuples or native-endian NumPy arrays.
Scores in arrays have dtype float32 or float64, and labels in arrays have
dtype signed int32 or int64. The core widens float32 scores to float64
exactly. Score sequences accept Python floats and integers that are exactly
representable as float64. Reference sequences accept Python integers.
Neither sequence accepts booleans. Scores and labels require equal lengths.
NaN, infinite scores, and labels outside {0, 1} raise errors.

NumPy inputs require standard GIL-enabled CPython. Aligned, packed arrays
can be borrowed during the call. Strided, reversed, or unaligned arrays are
copied in logical order. Keep the inputs and aliases stable for the duration
of the call. Free-threaded CPython supports the sequence forms.

## Metrics

| Metric | Definition |
| --- | --- |
| `roc_auc` | Fraction of positive-negative pairs for which the positive has the higher score, with half credit when the scores tie. |
| `average_precision` | Across distinct descending score thresholds, sum the precision at each threshold weighted by that threshold's increase in recall. All observations tied at the threshold enter the numerator and denominator before computing precision. |

Average precision uses the precision at the current threshold over each
increase in recall. Trapezoidal integration would average the two adjacent
precisions instead. All defined scores are in [0, 1].

| References | ROC AUC | Average precision |
| --- | --- | --- |
| Empty | NaN | NaN |
| All negative | NaN | 0 |
| All positive | NaN | 1 |
| Both labels, all scores equal | 0.5 | Positive fraction |

On nonempty input, the conventions agree with scikit-learn versions that
return NaN for single-class ROC AUC. EvalRS returns these values directly
without emitting metric warnings. Empty input has defined API behavior
even though the reference library rejects it.
Widen float32 scores to float64 before reference comparisons. Widening
preserves order and ties, and matches EvalRS's float64 reduction precision.
Reference libraries may use float32 arithmetic when supplied float32 scores.

## Shared ranking reduction

One-shot evaluation validates and constructs one owned record per pair,
sorts the records once, and traverses equal-score groups once. The records
hold a monotonic 64-bit key of the exact float64 score after canonicalizing
signed zero, and a binary label. Standard Rust unstable sorting orders the
keys. Both metrics are invariant to order within a group.

For a descending score group with `p` positives and `n` negatives, let
`n_lower` be the number of negatives in later groups. ROC AUC adds
`p × (2 × n_lower + n)` to its exact, doubled pair count. The denominator
is `2 × total_positives × total_negatives`. For a checked total count
`N ≤ 2⁶⁴ − 1`, the maximum doubled denominator is at most `N² / 2`,
so the intermediate and accumulated counts fit in `u128`. The conversion
to float64 occurs only for the final ratio. For average precision the
group adds `p × positives_seen / observations_seen` after updating
both cumulative counts. The engine compensates the floating-point sum
and divides by the total positive count at the end.

Validation, record preparation and tie grouping each use O(N) time.
Sorting takes O(N log N) time in the worst case. The one-shot path uses
O(N) working memory for pair records, without a second full record copy.
Degenerate states can return scores without sorting.

## Streaming and merges

`evaluate_binary_scores(scores, references, metrics)` returns a
`dict[str, float]` in metric request order. `BinaryRankingEvaluator(metrics)`
adds rows through `update(scores, references)`. A plan must contain one
or both unique, supported metric names.

The evaluator validates and packs a batch before appending its records to
an unsorted growable buffer. An empty evaluator takes ownership of that
batch directly. An update takes amortized O(batch size) time and uses
O(batch size) scratch for staging. A rejected update leaves the accumulated
observations, counts and retained record buffer intact.
Exact streaming state takes O(N) retained memory, including states with
many repeated scores.

`compute()` sorts a temporary copy and leaves the original state available
for subsequent operations. Repeated computes repeat that work. The
temporary copy also uses O(N) memory. `merge(other)` appends the source's
observations and counts, keeps the receiver's request order, and leaves
the source available. Plans requesting different metric subsets can
merge. Copying appended records takes time proportional to the source
size, with occasional growth of the receiver's allocation. Ties across
updates and shards are grouped together during final evaluation.
Python rejects merging an evaluator into itself.

The NumPy reader holds the GIL and buffer guards while it consumes
borrowed inputs. Packed, aligned arrays can be borrowed during a call.
Strided, reversed or unaligned inputs can require a copy. Keep the
inputs and all aliases stable during a call. Free-threaded CPython
supports sequence inputs under the existing runtime policy.
