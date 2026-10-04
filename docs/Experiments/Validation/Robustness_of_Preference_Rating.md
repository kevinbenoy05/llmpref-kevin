# Robustness of Preference Rating

This note summarizes the robustness of preference rating under two key setting changes:

1. Softmax temperature variation
2. Scoring range variation

Overall, the main preference rating results are stable and do not depend on a single hyperparameter choice.

## Test 1: Effect of Softmax Temperature

We systematically tested how different softmax temperatures affect distribution-matching performance, focusing on two metric groups:

- Distribution-distance metrics: JS, TV, and Hellinger
- Compositional-geometry direction metric: Aitchison angle

Main findings:

- For JS, TV, and Hellinger, there is a similar favorable temperature range where performance is consistently better.
- When temperature moves away from that range, JS/TV/Hellinger metrics show visible degradation.
- In contrast, temperature changes have a smaller effect on the Aitchison angle, and directional consistency in Aitchison geometry remains relatively stable.

This suggests that temperature is more sensitive to probability smoothing effects, while its influence on compositional directional structure is limited.

## Test 2: Effect of Scoring Range

We compared two scoring-range settings:

- 1-10
- 0-100

Main findings:

- Across overall metrics, the difference between 1-10 and 0-100 has a small impact on final outcomes, and conclusions are highly consistent.
- Under the 0-100 setting, a clear numeric sparsity pattern appears: scores are mostly concentrated at multiples of 5.

This indicates that expanding the scoring range does not substantially change the overall behavior of preference rating, but it does produce a more discretized scoring usage pattern.

## Takeaway

Together, the two tests support the following conclusions:

- preference rating is robust to changes in both softmax temperature and scoring range.
- Temperature mainly affects distribution-distance metrics (JS/TV/Hellinger), with a weaker effect on the Aitchison angle.
- Expanding the scoring range from 1-10 to 0-100 does not materially change the overall conclusions, but 0-100 more readily produces a sparsity pattern with concentration at multiples of 5.
