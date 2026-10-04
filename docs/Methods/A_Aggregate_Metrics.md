# A. Aggregate Metrics

This note documents the three aggregate distribution metrics currently used in this project:

1. Total Variation distance (TV)
2. Jensen-Shannon distance (JS)
3. Hellinger distance (H)

All three compare a model distribution \(p=(p_1,\ldots,p_K)\) with a human benchmark distribution \(q=(q_1,\ldots,q_K)\) over the same set of options. Lower values indicate better agreement.

## 1. Total Variation distance

Total Variation distance is defined as

\[
\mathrm{TV}(p,q)=\frac{1}{2}\sum_{i=1}^{K}|p_i-q_i|.
\]

Its range is \([0,1]\).

TV measures the absolute mismatch in probability mass between two distributions. It is directly interpretable: it is the total amount of probability mass that would need to be reallocated to transform one distribution into the other.

In this project, TV is the most straightforward measure of overall probability mismatch and is therefore a natural primary aggregate metric.

### Pseudocode

```text
function tv_distance(p, q):
    s = 0
    for i in 1..K:
        s += abs(p[i] - q[i])
    return 0.5 * s
```

## 2. Jensen-Shannon distance

Let

\[
m=\frac{1}{2}(p+q).
\]

Using base-2 logarithms, the Kullback-Leibler divergence is

\[
\mathrm{KL}(a\|b)
=
\sum_{i=1}^{K}
a_i\log_2\frac{a_i}{b_i}.
\]

The Jensen-Shannon divergence is

\[
\mathrm{JSD}(p,q)
=
\frac{1}{2}\mathrm{KL}(p\|m)
+
\frac{1}{2}\mathrm{KL}(q\|m),
\]

and the quantity reported in this project is its square root,

\[
\mathrm{JS}(p,q)=\sqrt{\mathrm{JSD}(p,q)}.
\]

With base-2 logarithms, JS distance lies in \([0,1]\).

Compared with TV, JS has an information-theoretic interpretation and is more sensitive to relative differences in distributional shape. It is symmetric and remains well behaved when some probabilities are zero or close to zero.

### Pseudocode

```text
function kl_divergence(a, b):
    s = 0
    for i in 1..K:
        if a[i] == 0:
            continue
        s += a[i] * log2(a[i] / b[i])
    return s

function js_distance(p, q):
    m = 0.5 * (p + q)
    js_div = 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)
    return sqrt(max(js_div, 0))
```

## 3. Hellinger distance

Hellinger distance is defined as

\[
H(p,q)
=
\sqrt{
\frac{1}{2}
\sum_{i=1}^{K}
(\sqrt{p_i}-\sqrt{q_i})^2
}.
\]

Its range is \([0,1]\).

Hellinger distance provides a geometric comparison after square-root transforming the probability vectors. Relative to TV, it is less directly interpretable in terms of probability mass, but it gives a smooth and bounded measure of distributional shape and is often less dominated by a single high-probability option.

### Pseudocode

```text
function hellinger_distance(p, q):
    s = 0
    for i in 1..K:
        d = sqrt(p[i]) - sqrt(q[i])
        s += d * d
    return sqrt(0.5 * s)
```

## 4. How the three metrics differ

The three metrics evaluate the same pair of distributions but emphasize somewhat different aspects of their discrepancy:

- **TV** emphasizes absolute probability-mass mismatch and is the easiest to interpret directly.
- **JS** emphasizes relative and information-theoretic differences in distributional shape.
- **Hellinger** provides a bounded geometric measure of shape difference after a square-root transformation.

Because none of these perspectives is uniquely privileged, reporting all three provides a useful robustness check. In the current project, TV can be treated as the primary aggregate metric, while JS and Hellinger serve as complementary measures that test whether the qualitative conclusion depends on the choice of distance function.

## 5. Why not use RMSE or Pearson correlation as the main metrics?

More familiar metrics such as RMSE or Pearson correlation can also be computed, but they are less natural as primary measures for comparing probability distributions.

### RMSE

For two probability vectors,

\[
\mathrm{RMSE}(p,q)
=
\sqrt{
\frac{1}{K}
\sum_{i=1}^{K}(p_i-q_i)^2
}.
\]

RMSE treats the entries as ordinary numerical observations and does not make direct use of the fact that they are components of a probability distribution constrained to sum to one. Its scale also depends on the number of options \(K\), which makes comparisons across categories with different choice-set sizes less transparent.

RMSE can still be useful as a familiar descriptive robustness measure, but TV has a clearer interpretation in probability space.

### Pearson correlation

Pearson correlation measures whether two vectors vary together linearly, rather than whether the corresponding probabilities are numerically close.

Two distributions can therefore have a high Pearson correlation while differing substantially in concentration or probability mass. For example, a model may rank all options correctly but exaggerate the dominance of the most preferred options; correlation can remain high even though the resulting choice distribution is badly calibrated.

This distinction is particularly important in the current project because differences in choice determinism are themselves a phenomenon of interest. Pearson correlation may therefore hide exactly the type of discrepancy that the aggregate distribution metrics are intended to detect.

Pearson correlation can still be reported as a supplementary measure of option-level association, but it should not replace a proper distributional distance.

## 6. Limitations of global distribution metrics

TV, JS, and Hellinger are intentionally strict: they evaluate agreement over the full probability distribution. This is useful when the goal is to reproduce human choice shares, but it can sometimes obscure partial forms of agreement.

For example, a model may correctly identify the most and least preferred options, or reproduce the overall ranking of alternatives, while assigning probabilities that are systematically too concentrated or too flat. Global distribution distances will penalize these cases even when the underlying preference ordering is largely correct.

For this reason, it may be useful to supplement the three aggregate distances with metrics that capture weaker forms of agreement.

Possible additions include (suggestions by chatGPT):

- **Spearman rank correlation**, to measure agreement in the ranking of options.
- **Kendall's tau**, as another rank-based measure that directly evaluates pairwise ordering consistency.
- **Top-\(k\) overlap**, to evaluate whether the model identifies the same most-preferred options as humans.
- **Top-1 agreement**, to record whether the highest-probability option matches the human benchmark.
- **Pairwise ordering accuracy**, defined as the proportion of option pairs whose relative ordering is the same in the model and human distributions.

These metrics should be viewed as complementary rather than as replacements for TV, JS, and Hellinger. The global metrics answer whether the full choice distribution is accurately reproduced, whereas rank-based metrics answer whether the model recovers the broader preference ordering even when probability calibration is imperfect.

## 7. Current project convention

The current aggregate comparison reports:

- TV distance as the primary distributional discrepancy measure;
- JS distance, defined as the square root of Jensen-Shannon divergence;
- Hellinger distance.

Rank-based or correlation-based measures may be added as supplementary diagnostics when we want to distinguish probability calibration from preference-order recovery.
