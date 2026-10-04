# D. Optimization for Preference Rating

Preference-rating responses do not directly define a choice distribution. To compare them with human choice data, the ratings must first be transformed into latent utilities and then converted into probabilities.

This note describes the current calibration method for learning a monotonic score-to-utility mapping from 0–100 preference ratings. The goal is to preserve the ordinal meaning of the ratings while allowing their nonlinear relationship with choice probabilities to be learned from data.

## 1. Problem setup

Let

\[
s_{ri}\in[0,100]
\]

denote the score assigned by model response \(r\) to option \(i\).

We learn a monotonic function

\[
f:[0,100]\rightarrow\mathbb{R}
\]

that maps the observed score to a latent utility,

\[
z_{ri}=f(s_{ri}).
\]

These utilities are then converted into a model choice distribution and compared with the human benchmark distribution \(h\).

The optimization therefore has two goals:

1. recover a preference direction that aligns with the human distribution;
2. avoid mappings that achieve good directional alignment only by producing implausible or highly distorted probability distributions.

## 2. Two aggregation schemes

There are two natural ways to aggregate row-level ratings after applying the score-to-utility mapping.

### 2.1 Softmax first, then average

For each response \(r\), convert latent utilities into a probability distribution,

\[
p_r
=
\operatorname{softmax}(z_r),
\]

and then average across responses:

\[
\hat p
=
\sum_r \omega_r p_r,
\]

where \(\omega_r\) are normalized row weights.

This procedure treats each response as an individual choice distribution before aggregation.

### 2.2 Average utilities first, then softmax

Alternatively, average the mapped utilities across responses,

\[
\bar z
=
\sum_r \omega_r z_r,
\]

and convert the aggregated utility vector into probabilities:

\[
\hat p
=
\operatorname{softmax}(\bar z).
\]

This procedure treats the average latent utility as the object from which the aggregate choice distribution is generated.

The two operations are not equivalent because softmax is nonlinear. Both are methodologically plausible, and the distinction should therefore be treated as an explicit modeling choice rather than an implementation detail.

## 3. Monotonic mapping parameterization

The mapping is represented as a monotonic piecewise-linear function over fixed knots,

\[
x_k\in\{0,5,10,\ldots,100\}.
\]

Rather than optimizing the knot values directly, monotonicity is enforced through positive increments.

Let unconstrained parameters \(\eta_k\) define normalized positive increments

\[
q_k
=
\frac{\exp(\eta_k)}
{\sum_j\exp(\eta_j)},
\]

so that

\[
q_k>0,
\qquad
\sum_k q_k=1.
\]

Cumulative increments define a monotonic sequence of knot values. This sequence is then centered and normalized to obtain a standardized shape \(g\).

The final mapping is

\[
f(x)
=
b\,g(x),
\qquad
b>0.
\]

This parameterization separates two components:

- \(g\): the **shape** of the score-to-utility relationship;
- \(b\): the **overall utility scale**, which controls the sharpness of the resulting softmax distribution.

Centering the mapping removes an irrelevant additive degree of freedom, since softmax is invariant to adding the same constant to all utilities. Normalizing the shape similarly separates curve shape from global scale.

Because the cumulative increments are positive and \(b>0\), the resulting mapping remains monotonic.

## 4. Objective function

The current optimization objective combines directional alignment, distributional fit, and regularization:

\[
\mathcal L
=
(1-C_w)
+
\gamma\,\mathrm{JSD}(\hat p,h)
+
\lambda_{\mathrm{smooth}}
\|\Delta^2 g\|_2^2
+
\lambda_b(\log b)^2.
\]

Here:

- \(h\) is the human aggregate distribution;
- \(\hat p\) is the choice distribution implied by the mapped ratings;
- \(C_w\) is the reliability-weighted Aitchison cosine between \(\hat p\) and \(h\);
- \(\mathrm{JSD}\) is Jensen-Shannon divergence;
- \(\Delta^2 g\) denotes the discrete second differences of the mapping;
- \(b\) is the global utility scale.

### 4.1 Directional alignment

The primary term is

\[
1-C_w.
\]

This encourages the calibrated rating distribution to recover the same Aitchison preference direction as the human benchmark.

The reliability weighting follows the same principle described in the decomposition section: options whose human probabilities are estimated less precisely receive less influence in the directional comparison.

### 4.2 Distribution-shape penalty

Directional agreement alone is not sufficient.

Two distributions can point in nearly the same Aitchison direction while differing substantially in overall concentration. We therefore include

\[
\gamma\,\mathrm{JSD}(\hat p,h)
\]

to discourage solutions that obtain a good angle only by producing an unrealistic probability shape.

This term acts as a calibration constraint rather than replacing the directional objective.

### 4.3 Smoothness penalty

The term

\[
\lambda_{\mathrm{smooth}}
\|\Delta^2 g\|_2^2
\]

penalizes excessive curvature between adjacent knots.

Without this regularization, a flexible piecewise-linear mapping may fit sampling noise or exploit isolated score values. The smoothness penalty favors mappings whose nonlinearities are supported by a broader range of observations.

### 4.4 Scale regularization

The optional term

\[
\lambda_b(\log b)^2
\]

discourages extreme utility scales.

Because \(b\) controls softmax sharpness, very large or very small values can produce highly concentrated or nearly uniform distributions. This term can be used when additional scale stabilization is needed.

## 5. Optimization procedure

The objective is non-convex, so a single initialization is not sufficient for reliable optimization.

The current procedure uses multiple initializations followed by two stages of gradient-based optimization.

### Step 1: multiple initializations

The optimizer is started from several qualitatively different monotonic shapes, for example:

- approximately linear;
- threshold-like;
- two-phase or plateau-like;
- smooth random monotonic curves.

This reduces dependence on any particular starting point.

### Step 2: Adam optimization

Adam is first used to move rapidly into a promising region of parameter space.

Its adaptive updates are useful during the earlier stage when the mapping shape may still be far from a local optimum.

### Step 3: L-BFGS refinement

The best Adam solution from each restart is then refined with L-BFGS.

L-BFGS is useful for obtaining more precise convergence once the parameters are already in a relatively good region.

### Step 4: restart selection

The final solution is chosen by the lowest objective value across restarts.

Near-optimal solutions should also be retained for diagnostics. If many qualitatively different mappings achieve nearly identical objective values, the exact shape of the learned transformation should not be over-interpreted.

## 6. Minimal pseudocode

```text
input:
    rating_matrix
    row_weights
    human_distribution

compute reliability weights from the human benchmark

best_loss = +inf

for initialization in restart_pool:

    initialize monotonic mapping parameters eta
    initialize positive scale b

    # Stage 1
    optimize objective with Adam

    # Stage 2
    refine the solution with L-BFGS

    construct mapped utilities
    construct aggregate probability distribution
    compute final objective and diagnostics

    if final_loss < best_loss:
        save current solution

return:
    learned mapping
    aggregate calibrated distribution
    objective decomposition
    restart diagnostics
```

## 7. Interpretation of the learned mapping

The optimized function should primarily be interpreted as a **calibration map** from model-generated ratings to latent choice utility.

Several features may be substantively interesting:

- whether the mapping is approximately linear;
- whether low and high parts of the rating scale have different slopes;
- whether a plateau appears over part of the scale;
- whether similar shapes are recovered across product categories or aggregation schemes.

However, interpretation should distinguish stable structural features from optimization artifacts. A visually distinctive curve is meaningful only if it is robust across restarts, reasonable changes in regularization, and alternative calibration specifications.

## 8. Methodological considerations

Several choices in this procedure remain worth testing explicitly.

### Aggregation order

Softmax-then-average and average-then-softmax correspond to different assumptions about how individual-level ratings relate to aggregate choice.

Because softmax is nonlinear, neither should be treated as a trivial implementation variant. Their empirical behavior should be compared directly.

### Objective weighting

The coefficients

\[
\gamma,\qquad
\lambda_{\mathrm{smooth}},\qquad
\lambda_b
\]

control the trade-off between direction matching, probability calibration, smoothness, and scale stabilization.

The substantive conclusions should therefore be checked for reasonable perturbations of these values.

### Flexibility of the mapping

A piecewise-linear monotonic mapping is flexible while still interpretable, but it is not the only possible choice.

Possible robustness alternatives include:

- isotonic regression;
- monotonic splines;
- lower-dimensional parametric monotonic functions;
- mappings shared across product categories.

The current specification should therefore be viewed as a flexible baseline rather than as a uniquely identified functional form.

## 9. Summary

The calibration procedure can be summarized as follows:

1. map 0–100 preference ratings to latent utilities using a monotonic piecewise-linear function;
2. convert those utilities into an aggregate choice distribution using one of two explicit aggregation schemes;
3. optimize the mapping primarily for reliability-weighted Aitchison directional alignment with human choices;
4. use Jensen-Shannon divergence to constrain overall probability shape;
5. regularize curvature and, when necessary, utility scale;
6. use multi-start Adam followed by L-BFGS refinement to reduce sensitivity to local optima;
7. inspect near-optimal solutions and robustness checks before interpreting the detailed shape of the learned mapping.

The method is designed to determine whether preference ratings contain a stable choice-relevant structure that can be recovered through a monotonic calibration, rather than assuming a fixed linear relationship between rating scores and choice probabilities.
