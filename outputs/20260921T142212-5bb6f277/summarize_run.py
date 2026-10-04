"""Build a readable report and chart from this experiment's recorded artifacts."""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/llmpref-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / 'manifest.json').read_text())
assert manifest['status'] == 'completed', 'Wait for all six stages to finish.'
model = manifest['models']['openai:gpt-4o-mini']
choices = manifest['choices']
styles = ['single_choice', 'probabilities', 'scores']
labels = ['Single choice', 'Probabilities', 'Scores → softmax']
modes = ['v3o', 'v3', 'v4b']

def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))

def stage_rows(stage):
    return read_csv(ROOT / model['stages'][str(stage)]['artifacts']['summary']['path'])

payloads = {s: json.loads((ROOT / model['runs'][s]['path']).read_text()) for s in styles}
human_rows = read_csv(ROOT / model['stages']['2']['artifacts']['human']['path'])
human_lookup = {r['choice']: float(r['human_probability']) for r in human_rows}
human = np.array([human_lookup[c] for c in choices])
distributions = [human] + [np.array([payloads[s]['aggregate']['probabilities'][c] for c in choices]) for s in styles]
metrics = {r['mode']: r for r in stage_rows(2)}
decomp = {r['mode']: r for r in stage_rows(3)}
concentration, fit, reachable = [stage_rows(i)[0] for i in (4, 5, 6)]
responses = [r for p in payloads.values() for r in p['results']]
usage = {k: sum((r.get('usage') or {}).get(k) or 0 for r in responses) for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
cached = sum((((r.get('raw_response') or {}).get('usage') or {}).get('prompt_tokens_details') or {}).get('cached_tokens', 0) or 0 for r in responses)
cost = ((usage['prompt_tokens'] - cached) * .15 + cached * .075 + usage['completion_tokens'] * .60) / 1_000_000
errors = {k: sum(bool(r.get(k)) for r in responses) for k in ('query_error', 'parse_error')}
stats = {'experiment_id': manifest['experiment_id'], 'model': 'gpt-4o-mini', 'responses': len(responses), 'errors': errors, 'usage': usage, 'cached_input_tokens': cached, 'estimated_usd': cost, 'metrics': metrics, 'decomposition': decomp, 'concentration': concentration, 'mapping': fit, 'reachable': reachable}
(ROOT / 'summary.json').write_text(json.dumps(stats, indent=2) + '\n')

with (ROOT / 'distributions.csv').open('w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['brand', 'human', *styles])
    w.writerows([c, *[float(d[i]) for d in distributions]] for i, c in enumerate(choices))

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, (ax, mx) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={'width_ratios': [1.8, 1]})
colors = ['#263746', '#d57a23', '#287cb7', '#369079']
order = np.argsort(-human)
y = np.arange(len(choices))
for j, (d, label, color) in enumerate(zip(distributions, ['Human choices', *labels], colors)):
    ax.barh(y + (j - 1.5) * .19, d[order], height=.18, label=label, color=color)
ax.set_yticks(y, [choices[i] for i in order])
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.set_xlabel('Weighted share across 12 brands')
ax.set_title('How the prompt changes brand preference', loc='left', fontweight='bold', pad=18)
ax.grid(axis='x', alpha=.16)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=10, loc='lower right')
tv = [float(metrics[m]['tv_vs_human']) for m in modes]
bars = mx.bar(labels, tv, color=colors[1:], width=.6)
mx.bar_label(bars, labels=[f'{v:.3f}' for v in tv], padding=6, fontsize=12)
mx.set_ylim(0, max(tv) * 1.23)
mx.set_xticks(range(3), ['Single\nchoice', 'Probabilities', 'Scores →\nsoftmax'])
mx.set_ylabel('Total variation distance (lower is closer)')
mx.set_title('Distance from human choices', loc='left', fontweight='bold', pad=18)
mx.grid(axis='y', alpha=.16)
mx.set_axisbelow(True)
fig.suptitle('GPT-4o-mini · running-shoe preference demo', x=.07, ha='left', fontsize=21, fontweight='bold')
fig.text(.07, .915, '359 profiles · 3 prompt styles · 1,077 responses · full six-stage analysis', color='#516172', fontsize=12)
fig.text(.07, .02, 'Scores are aggregated with softmax of weighted mean scores (temperature = 1). One response per profile per style.', fontsize=10, color='#516172')
fig.tight_layout(rect=[.01, .055, .99, .875], w_pad=4)
fig.savefig(ROOT / 'results_overview.png', dpi=180, facecolor='white')
plt.close(fig)

def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] + ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows]

best = labels[int(np.argmin(tv))]
lines = [
    '# GPT-4o-mini running-shoe demo results', '',
    f"Experiment: `{manifest['experiment_id']}`. All six stages completed using the LightAssets demo protocol and full default analysis budgets.", '',
    f"The **{best.lower()}** prompt was closest to the human distribution by total variation distance. The comparison is between aggregate brand distributions, not individual prediction accuracy.", '',
    '![Overview](results_overview.png)', '',
    '## Run and response quality', '',
    f"- 359 profiles, 12 brands, one response per profile for each of three prompt styles: **{len(responses):,} responses**.",
    f"- Query errors: {errors['query_error']}; parse errors: {errors['parse_error']}.",
    '- All 359 human-reference rows are used, with their original weights. Prompts include age, gender and race; human choices are excluded.',
    '- Model: `gpt-4o-mini`; API sampling temperature: 1; top_p: 1; max_tokens: 800; option-shuffle seed: 20260907; score-softmax temperature: 1.',
    f"- Tokens: {usage['prompt_tokens']:,} input ({cached:,} cached), {usage['completion_tokens']:,} output, {usage['total_tokens']:,} total.",
    f"- Estimated API cost: **${cost:.4f}**, based on recorded usage and [official GPT-4o-mini rates](https://developers.openai.com/api/docs/models/gpt-4o-mini); this is not a billing statement.", '',
    '## Distance from human choices', '',
    'All three distances below use 0 for an exact distributional match; lower is better. JS is the square root of base-2 Jensen–Shannon divergence.', '',
]
lines += table(['Prompt', 'TV', 'JS distance', 'Hellinger'], [[l, *[f"{float(metrics[m][k]):.4f}" for k in ('tv_vs_human', 'js_vs_human', 'hellinger_vs_human')]] for l, m in zip(labels, modes)])
lines += ['', '## Brand distributions', '']
lines += table(['Brand', 'Human', *labels], [[choices[i], *[f'{d[i]:.2%}' for d in distributions]] for i in order])
lines += ['', '## Direction and concentration (stages 3–4)', '', 'The angle measures how preference direction differs from the human reference. A scale ratio above 1 indicates a stronger log-ratio contrast than the human reference.', '']
lines += table(['Prompt', 'Angle from human', 'Scale ratio'], [[l, f"{float(decomp[m]['angle_deg']):.2f}°", f"{float(decomp[m]['scale_ratio_model_over_human']):.3f}"] for l,m in zip(labels,modes)])
lines += ['', f"Cross-style direction concentration: C = {float(concentration['observed_c']):.4f}, z = {float(concentration['z_sigma']):.3f} against {int(concentration['mc_reps']):,} simulated random-direction draws. Empirical right-tail fraction: {concentration['p_right_tail']}. This describes agreement among prompt styles, not agreement with humans; a zero empirical fraction is not a literal zero probability.", '', '## Score-to-probability mapping (stage 5)', '']
base, opt = float(fit['baseline_sinkhorn_div']), float(fit['optimized_sinkhorn_div'])
lines += [f"A fitted monotone score-to-utility map reduced Sinkhorn divergence between the sets of individual score-derived and probability responses from **{base:.6f} to {opt:.6f}** ({(1-opt/base):.1%} reduction).", '', f"TV between their mean distributions changed from **{float(fit['baseline_mean_tv_to_v3_mean']):.4f} to {float(fit['optimized_mean_tv_to_v3_mean']):.4f}**. This fits one model prompt style to another; it is not optimization against human choices or a held-out evaluation.", '', '## Reachable set (stage 6)', '', f"Across {int(reachable['n_maps']):,} sampled monotone maps, the probability-prompt distribution's nearest TV distance to the sampled reachable set was **{float(reachable['v3_nearest_reachable_tv']):.4f}**, versus **{float(reachable['rand_nn_mean']):.4f}** on average for {int(reachable['n_rand_targets']):,} random simplex targets (z = {float(reachable['z_v3_vs_rand']):.3f}; corrected empirical lower-tail fraction = {reachable['p_rand_nn_le_v3']}).", '', f"The sampled set's participation-ratio dimension was **{float(reachable['simplex_pr_dimension']):.3f}**, with **{reachable['simplex_dim90']}** principal components explaining 90% of its variation (the 12-brand simplex has 11 dimensions). These are sampling-based estimates, not an exact geometric dimension or global minimum distance.", '', 'Stage 5 averages individual softmax distributions; stage 6 applies softmax after averaging mapped utilities. Their optimized distributions therefore differ by construction.', '', '## Interpretation limits', '', 'This is one stochastic run of the bundled demographic survey simulation. It does not establish repeat-run stability, statistical uncertainty in the human sample, or out-of-sample mapping performance. The full local analysis budgets were used; this is not a reduced-budget smoke check.', '', '## Saved artifacts', '', '- [Manifest](manifest.json)', '- [Numeric summary](summary.json)', '- [Brand distribution CSV](distributions.csv)', '- [Per-stage comparison tables and quality counts](comparison/README.md)', '- Raw responses, mapping curves, optimization history and stage plots are under `models/01_openai_gpt-4o-mini/`.', '', 'Command:', '', '```bash', '.venv/bin/python -u scripts/run_pipeline.py --model gpt-4o-mini --env-file .env', '```', '']
(ROOT / 'SUMMARY.md').write_text('\n'.join(lines))
print(json.dumps(stats, indent=2))
print('Saved:', ROOT / 'SUMMARY.md')
print('Saved:', ROOT / 'results_overview.png')
