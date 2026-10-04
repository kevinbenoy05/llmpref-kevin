# Plan for Extended Experiments

**Note that this file is a draft for future plans. The details of 
workstreams are written by chatGPT. They are not the final working plans. Details still need to be discussed**

## Goal

This plan extends the current experiments along three directions:

1. Improve population representativeness of the data.
2. Expand the number of product/service categories.
3. Reduce contamination concerns by adding attribute-bundle experiments.

The purpose is to strengthen external validity, improve generalization claims, and make causal interpretation of profile effects more convincing.

## Workstream 1: Population-Representative Data Collection

### Motivation

Current data are not aligned to national or regional population composition. This creates a gap between observed preference distributions and real-world demographic structure.

### Plan

1. Define target populations:
- National-level population benchmark.
- Regional benchmark(s), such as major census regions or selected provinces/states.

2. Build a sampling frame:
- Collect target marginals for key demographics (age, gender, income, education, region, possibly ethnicity where appropriate and compliant).
- Choose quota sampling or post-stratification weighting (raking / MRP-style adjustments) to align the collected sample to the benchmark.

3. Field expanded survey/profile data:
- Keep core question format consistent with existing experiments for comparability.
- Add data quality checks (attention checks, consistency checks, minimum completion thresholds).

4. Create aligned analysis sets:
- Produce both unweighted and population-weighted versions.
- Run the same evaluation pipeline on both versions to quantify robustness.

### Deliverables

1. Population benchmark specification file.
2. Weighted and unweighted datasets.
3. Comparison report: whether model-human alignment changes under representative weighting.

## Workstream 2: Category Expansion

### Motivation

Current experiments only include three categories. This limits confidence in cross-domain generalization.

### Plan

1. Category selection principles:
- Mix of low-involvement and high-involvement decisions.
- Mix of frequent and infrequent purchases.
- Mix of utilitarian and hedonic dimensions.

2. Candidate expansion set (example):
- Consumer packaged goods (e.g., snacks, beverages).
- Durable goods (e.g., appliances, electronics accessories).
- Services/subscriptions (e.g., telecom plans, delivery services).
- Health/fitness related choices.

3. Standardize category setup:
- Keep option-set size within a controlled range.
- Maintain comparable prompt structure and profile injection format.
- Pre-register category-specific exclusion and canonicalization rules.

4. Run and compare:
- Replicate all key metrics used in current analysis.
- Report within-category variance and cross-category pooled effects.

### Deliverables

1. Expanded category list with inclusion rationale.
2. Harmonized data dictionary across categories.
3. Cross-category robustness report.

## Workstream 3: Attribute-Bundle Experiments (Contamination Mitigation)

### Motivation

Using existing real-world brands may raise contamination concerns (pretrained brand priors, memorized associations, exposure frequency effects).

### Plan

1. Construct attribute bundles:
- Replace brand names with synthetic options defined only by attributes (e.g., price, quality, convenience, sustainability, delivery speed, interface quality).
- Use orthogonal or near-orthogonal experimental design so attributes vary independently.

2. Parallel experiment design:
- Matched condition A: real-brand choice tasks.
- Matched condition B: attribute-bundle choice tasks with equivalent latent trade-offs.
- Keep profile prompts and scoring settings consistent between A and B.

3. Evaluation focus:
- Compare alignment metrics between brand and attribute-bundle settings.
- Test whether profile-conditioned improvements persist when brand priors are removed.
- Quantify direction alignment changes (including Aitchison direction metrics).

4. Contamination diagnostics:
- Measure concentration/collapse behavior under both settings.
- Check whether option-frequency or name-recognition effects weaken in bundle tasks.

### Deliverables

1. Attribute schema and experimental design table.
2. Matched brand vs bundle experiment outputs.
3. Contamination-focused diagnostic report.

## Suggested Execution Timeline

1. Phase 1 (Design, 2-3 weeks):
- Finalize benchmark demographics, expanded categories, and attribute schema.

2. Phase 2 (Data and setup, 3-5 weeks):
- Collect/assemble representative data and prepare category/bundle datasets.

3. Phase 3 (Runs and analysis, 2-4 weeks):
- Execute model runs and produce unified analysis outputs.

4. Phase 4 (Synthesis, 1-2 weeks):
- Integrate findings into a single robustness narrative.

## Success Criteria

1. Representative-aligned datasets are available and reproducible.
2. Results hold across a broader category set with no major reversals.
3. Attribute-bundle results clarify how much alignment depends on brand contamination.
4. Profile effects remain interpretable at group level, with consistent directional evidence even if effect sizes are small.

## Risks and Mitigation

1. Risk: hard-to-reach demographic strata.
- Mitigation: use weighting and targeted top-up sampling.

2. Risk: category expansion introduces uncontrolled difficulty differences.
- Mitigation: control option-set size and prompt template, and report normalized metrics.

3. Risk: attribute bundles become unrealistic.
- Mitigation: pilot-test attribute realism and revise ranges before full runs.

4. Risk: higher compute and annotation burden.
- Mitigation: stage experiments with a prioritized subset, then scale after interim checks.
