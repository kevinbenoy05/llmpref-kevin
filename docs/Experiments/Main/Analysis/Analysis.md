# Analysis

This file is about the analysis of current experiments.

## Phase 0: Basic Treatment

We use openai api to call gpt-4 and get collect the responses.

For 'Direct Choice', each response is a name of brand. We collect all response and take the frequencies as the distribution we need.

For 'Probability Elicitation', each response is a distribution in JSON format, assigning a probability for each option. We than take average to get the distribution we need.

For 'Preference Rating', each response is a list of preference rating in JSON format. We follow the tradition of Random Utility Theory and apply a softmax function to the ratings. **Note that there could be two different treatment for this elicitation. One applies softmax to each response and then takes average to get the distribution we need. The other takes average of the ratings from each response and then applies softmax and get the distribution. The results could be different.** Also, results could vary if we specify different temperature in softmax function or specify different numerical range for scores. For related discussion, see /Experiments/Validation/Robustness_of_Preference_Rating.

## Phase 1: Aggregate analysis

Phase 1 is demonstrated in Figure 1. In this phase, we derive distributions for each elicitation and human grount truth from LLM responses and human datas. 

These distributions can be concluded as a N-dimentional vector where N is the number of options for each category. Thus, naturally, we can compute similarity and distance between these distributions in a linear-algebraic sence.

Here we use 3 different metrics to decide how far is a distribution from human distribution: TV distance, Jensen-Shannon distance and Hellinger distance. All of them range from 0-1, and as the terminology 'distance' implies, lower value indicates more similarity with human distribution.

For details regarding the 3 metrics, see 'Methods/A'.

## Phase 2: Decomposition

In Phase 1 we compared performance of different elicitations. However, we cannot distinguish different failure mode with only universal metrics. To do this, we introduce a decomposition which separates choice determinism with preference structure.

The intuition behind this decomposition is that, some of the elicitations give result with high determinism and low entropy, some are the opposite. But the determinism of the choice is not necessarily related to the preference structure. For example, one can be a apple-bee zeelot, another person can slightly prefer apple-bee. Their choice determinsm vary, but preference are similar. With this decomposition, we can figure out where does LLM make mistakes and where does LLM performs better.

And there's geometric sense in this: when distributions are placed in a proper linear space, the scale of the corresponding vector can be viewed as choice determinism while direction can be viewed as preference structure. 

The space we chose is the Aitchison space, a tool from compositional data analysis. We did some adaptation to tackle with sampling error. For details regarding the geometric technique, see Methods/B

The result shows that different elicitations can vary greatly when it comes to scale (choice determinism). So for the following analysis, we shall adapt to Aitchison direction space, where only preference structure are considered.

## Phase 2.5: the optimized mapping

Accross phase 1&2 we treat preference rating as a realization of utility in random utility theory, and directly apply softmax function on them.

However, we can also apply a monotone map to the preference rating scores, and use the output as utilities. This could make the preference rating elicitation more flexible and more reasonable by loosening the hypothesis that LLM can output utilities directly.

To attain the mapping, we use optimization algorithm (see Methods/D) to learn a map that optimizes the resulted distribution to be closer to human distribution. 

We noticed that the learned maps are strikingly similar for different categories. This could indicate LLM has a underlying correspondence between preference and realized choice.

The optimized mapping realizes the potential of the preference rating elicitation. We shall use it in phase 3.

## Phase 3: Coherence

Now we use the results above and examine coherence between different elicitations. Note that here we use Aitchison direction space. Note that the resulted distribution of preference rating elicitation are processed by the optimized mapping in Phase 2.5

We use consistency, that is to say, similarity across different distributions to show coherence. For the detailed methodology, see Methods/C.

Note that methodology still needs further consideration and may still have room for improvement. See Methods/C