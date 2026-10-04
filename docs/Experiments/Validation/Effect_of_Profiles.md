# Effect of Profiles

This note explains why profile effects are difficult to evaluate with individual-level scoring, and why we instead analyze profile effects at the demographic-group level.

## 1. Why Individual-Level Evaluation Is Problematic

A common idea is to score each simulated profile individually and then aggregate the scores. If we do this, the scoring rule should satisfy two principles.

1. Properness at the individual level.
A simulated agent should maximize expected score by reporting its true predictive belief. Otherwise, a model can gain by strategic misreporting (greedy gaming), which makes the evaluation unreliable.

2. Linearity under within-condition mixing.
Under the same condition, suppose a model chooses A with probability 0.7 and B with probability 0.3. Then:
- a stochastic simulator that always reports 0.7A/0.3B, and
- a deterministic mixture that reports A in 70% of runs and B in 30% of runs
should receive the same expected score.

We consider this equality desirable, because the second behavior encourages more individualized, profile-specific decisions rather than collapsing everything into one average probabilistic answer.

### Core Tension

These two principles are incompatible.

- Standard proper scoring rules are nonlinear in probabilities and therefore violate the linearity requirement above.
- Linear losses (such as 0-1 style linear aggregation targets) can satisfy the linearity idea but cannot be proper in the strict individual-level sense.

So there is a theoretical impossibility: there is no individual-level scoring rule that is simultaneously well-behaved for truthful probability elicitation and linear under the within-condition mixing requirement.

### Intuition for the Impossibility

Let S(p, y) be a score for reported distribution p and outcome y.

- Properness requires that the expected score E_{y~q}[S(p, y)] is uniquely optimized at p = q.
- The linearity requirement implies that expected score must be affine in p under same-condition randomization.
- But strict properness requires curvature (strict concavity/convex dual form, depending on sign convention) in the expected score as a function of p.
- Affine and strictly curved objectives cannot hold at the same time.

Hence, no individual-level rule can satisfy both principles simultaneously.

## 2. Group-Level Analysis of Profile Effects

Given this limitation, we shift the analysis from individuals to demographic profile groups.

We ask whether adding profiles improves alignment with human behavior at the group level, including whether it improves Aitchison direction alignment.

### Empirical Finding

- The effect is modest.
- Overall, we observe a small but consistent improvement in alignment when profiles are used, including slight gains in Aitchison-direction alignment.

This pattern is consistent with the data structure in our setting: between-group variance across demographic groups is a relatively small share of total variance. Therefore, only limited headroom is available for profile-conditioned improvements, and the observed gains are expected to be subtle rather than large.

## Takeaway

- Individual-level profile scoring faces a fundamental theoretical conflict between properness and linearity.
- Group-level evaluation is therefore the more coherent target in this context.
- In practice, profile information provides weak but directionally positive improvements, consistent with low between-group variance in the underlying demographic structure.
