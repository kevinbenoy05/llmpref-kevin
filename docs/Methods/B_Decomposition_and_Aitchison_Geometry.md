# B. Decomposition and Aitchison Geometry

This note documents the geometric decomposition used to separate two distinct sources of model-human discrepancy:

1. **Preference structure mismatch**: the model favors a different pattern of options than humans.
2. **Preference strength mismatch**: the model expresses a similar pattern, but with preferences that are globally sharper or flatter.

A single aggregate distributional distance mixes these two effects. The purpose of the decomposition is therefore diagnostic: it asks whether disagreement comes mainly from the **direction** of preference or from its **overall strength**.

## 1. Aitchison representation

For a probability vector

\[
p=(p_1,\ldots,p_D),
\]

with strictly positive entries, define its centered log-ratio (CLR) representation as

\[
\operatorname{clr}(p)_i
=
\log p_i
-
\frac{1}{D}\sum_{j=1}^{D}\log p_j.
\]

CLR coordinates represent a composition through log-ratios rather than raw probabilities. This is useful because probability vectors live on the simplex, where the components are constrained to sum to one.

Let

\[
x=\operatorname{clr}(h)
\]

for the human distribution and

\[
y=\operatorname{clr}(m)
\]

for the model distribution.

Euclidean geometry in CLR space corresponds to the standard Aitchison geometry on the simplex.

## 2. Direction and scale

A nonzero CLR vector has both a direction and a magnitude.

- **Direction** represents the relative pattern of preferences across options.
- **Magnitude** represents how strongly differentiated those preferences are.

If two CLR vectors differ only by a positive scalar,

\[
v \sim c v,\qquad c>0,
\]

they lie on the same ray from the origin. They therefore represent the same preference direction at different overall strengths.

This gives the basic interpretation used throughout the project:

- angular differences measure **preference-structure disagreement**;
- radial differences measure **preference-strength disagreement**.

## 3. Baseline decomposition

Under the ordinary Aitchison inner product, define

\[
\cos\theta
=
\frac{\langle x,y\rangle}
{\|x\|\,\|y\|},
\]

and

\[
R_s
=
\frac{\|y\|}{\|x\|}.
\]

Here:

- \(\theta\) measures directional disagreement;
- \(R_s>1\) means the model distribution is sharper than the human distribution;
- \(R_s<1\) means it is flatter.

We can also ask how well the model vector can be explained by a global rescaling of the human vector. The least-squares scaling coefficient is

\[
\hat\beta
=
\frac{\langle x,y\rangle}
{\langle x,x\rangle},
\]

with residual

\[
r
=
y-\hat\beta x.
\]

A normalized structural residual can then be defined as

\[
E_{\mathrm{struct}}
=
\frac{\|r\|}{\|y\|}.
\]

The four main quantities therefore have distinct interpretations:

- **Angle / cosine**: directional agreement.
- **Relative scale \(R_s\)**: overall sharpness or flatness.
- **Best scaling coefficient \(\hat\beta\)**: global amplification or compression of the human structure.
- **Structural residual \(E_{\mathrm{struct}}\)**: model variation that cannot be explained by a single global rescaling of the human structure.

## 4. Reliability weighting

The unweighted construction is geometrically natural, but it treats all options as equally reliable. This is undesirable when the human benchmark is estimated from a finite sample.

Low-probability options typically have larger sampling uncertainty in relative terms. Because CLR coordinates involve logarithms, noisy tail probabilities can exert disproportionate influence on angular comparisons. We therefore use a reliability-weighted version of the geometry, where the weights are determined by uncertainty in the human benchmark.

### 4.1 Human sampling covariance

Let \(h\) denote the estimated human choice distribution based on sample size \(N\). Under multinomial asymptotics,

\[
\Sigma_h
=
\frac{1}{N}
\left(
\operatorname{diag}(h)-hh^\top
\right).
\]

Let

\[
g(h)=\operatorname{clr}(h)
\]

and let \(J\) be the Jacobian of the CLR transformation. By the delta method,

\[
V_{\mathrm{clr}}
\approx
J\Sigma_hJ^\top.
\]

If

\[
v_i=(V_{\mathrm{clr}})_{ii}
\]

is the estimated variance of CLR coordinate \(i\), define inverse-variance weights

\[
w_i^*
=
\frac{1}{v_i},
\qquad
w_i
=
\frac{w_i^*}{\sum_j w_j^*}.
\]

These weights depend only on uncertainty in the human benchmark and are reused for all model comparisons.

### 4.2 Weighted geometry

Using these weights, define the weighted CLR transform

\[
\operatorname{clr}_w(p)_i
=
\log p_i
-
\sum_j w_j\log p_j.
\]

The weighted inner product and norm are

\[
\langle a,b\rangle_w
=
\sum_i w_i a_i b_i,
\]

and

\[
\|a\|_w
=
\sqrt{\langle a,a\rangle_w}.
\]

The same decomposition is then computed in this weighted geometry:

\[
\cos\theta_w
=
\frac{\langle x,y\rangle_w}
{\|x\|_w\|y\|_w},
\]

\[
R_{s,w}
=
\frac{\|y\|_w}{\|x\|_w},
\]

\[
\hat\beta_w
=
\frac{\langle x,y\rangle_w}
{\langle x,x\rangle_w},
\]

and

\[
E_{\mathrm{struct},w}
=
\frac{\|y-\hat\beta_w x\|_w}
{\|y\|_w}.
\]

The weighted version is the primary reported decomposition in the current analysis because it preserves the direction-versus-strength interpretation while reducing sensitivity to noisy human tail estimates.

## 5. Practical implementation notes

The current implementation uses the following safeguards:

1. Human probabilities are smoothed with a small pseudocount before taking logarithms.
2. Model probabilities are stabilized in the same way.
3. A variance floor is applied before inverse-variance weighting to prevent extreme weights.
4. Reliability weights are estimated from the human benchmark only and are fixed across model comparisons.

The main reported outputs are:

- weighted cosine or angle;
- weighted relative scale;
- weighted best scaling coefficient;
- weighted structural residual.

The unweighted version remains useful as a baseline or robustness check, but it is not the main reported specification.

## 6. Minimal pseudocode

```text
function weighted_decomposition(model_probs, human_counts):
    # 1) Smooth and normalize
    h = normalize(human_counts + pseudocount)
    m = normalize(model_probs * sum(human_counts) + pseudocount)

    # 2) Estimate human reliability
    Sigma_h = (diag(h) - outer(h, h)) / N
    J = jacobian_of_clr_at(h)
    V_clr = J @ Sigma_h @ J.T
    var = clip(diag(V_clr), variance_floor, +inf)
    w = normalize(1 / var)

    # 3) Weighted CLR representation
    x = log(h) - dot(w, log(h))
    y = log(m) - dot(w, log(m))

    # 4) Weighted geometry
    dot_w(a, b) = sum_i w[i] * a[i] * b[i]
    norm_w(a) = sqrt(dot_w(a, a))

    cosine = dot_w(x, y) / (norm_w(x) * norm_w(y))
    angle = arccos(clamp(cosine, -1, 1))
    relative_scale = norm_w(y) / norm_w(x)

    beta = dot_w(x, y) / dot_w(x, x)
    residual = y - beta * x
    structural_error = norm_w(residual) / norm_w(y)

    return {
        cosine,
        angle,
        relative_scale,
        beta,
        structural_error
    }
```
