"""Run the six-stage multi-model pipeline or analyze one explicit saved manifest."""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from dataclasses import replace

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import PROJECT_ROOT, filename_slug, load_category, load_profiles, match_alias, new_experiment_id, profile_weight, utc_timestamp, write_json
from scripts.config import build_argument_parser, experiment_configs, load_environment
from scripts.run_experiment import prepare_experiment, run_experiments

STAGES = {2: 'metrics', 3: 'decomposition', 4: 'concentration', 5: 'sinkhorn', 6: 'reachable'}
DEFAULT_ANALYSIS = dict(analysis_seed=20260907, mc_reps=200_000, sinkhorn_iters=70,
                        adam_steps=260, lbfgs_steps=120, restarts=4, n_maps=20_000, n_rand_targets=12_000)
QUICK_ANALYSIS = dict(DEFAULT_ANALYSIS, mc_reps=200, sinkhorn_iters=10, adam_steps=5,
                     lbfgs_steps=3, restarts=1, n_maps=100, n_rand_targets=100)
MODEL_OVERRIDES = {'temperature', 'top_p', 'max_tokens', 'token_parameter', 'model_seed',
                   'timeout', 'max_retries', 'retry_delay', 'api_base', 'api_key_env'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def artifact(path, root):
    return {'path': str(Path(path).resolve().relative_to(root.resolve())), 'sha256': digest(path)}


def checked_path(record, root):
    path = (root / record['path']).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Manifest artifact must remain inside the experiment directory')
    if digest(path) != record['sha256']:
        raise ValueError(f'Artifact changed since it was recorded: {path}')
    return path


def checked_model_path(record, model, root):
    path = checked_path(record, root)
    directory = (root / model['directory']).resolve()
    if not directory.is_relative_to(root.resolve()) or not path.is_relative_to(directory):
        raise ValueError('Artifact belongs to a different model directory')
    return path


def checked_input_path(record, root):
    """Resolve referenced CSVs, while retaining support for older snapshots."""
    if 'source_path' not in record:
        return checked_path(record, root)
    path = Path(record['source_path'])
    if not path.is_absolute():
        raise ValueError('Referenced input must have an absolute source path')
    if digest(path) != record['sha256']:
        raise ValueError(f'Input changed since it was recorded: {path}')
    return path


def human_reference(path, category, choice_column):
    profiles = load_profiles(path)
    out = []
    counts = dict.fromkeys(category.choices, 0.0)
    for profile in profiles:
        columns = {key.casefold(): key for key in profile}
        if choice_column.casefold() not in columns:
            raise ValueError(f'Human profiles need a {choice_column!r} column: {path}')
        raw = profile[columns[choice_column.casefold()]]
        choice = match_alias(raw, category.aliases)
        weight = profile_weight(profile)
        if choice is None and weight > 0:
            raise ValueError(f'Unrecognized human choice {raw!r} in {path}')
        if choice is not None:
            counts[choice] += weight
        out.append({'Choice': choice, 'Weight': weight})
    total = sum(counts.values())
    if total <= 0:
        raise ValueError('Human reference must have positive total weight')
    return out, [counts[choice] / total for choice in category.choices]


def parser():
    p = build_argument_parser()
    p.description = 'Six-stage preference pipeline, with isolated analyses for every model.'
    p.set_defaults(protocol='demo', seed=20260907,
                   profiles=PROJECT_ROOT / 'data/demo/profiles_runningshoes.csv',
                   prompts_dir=PROJECT_ROOT / 'prompts/demo')
    p.add_argument('--manifest', type=Path, help='Analyze an existing manifest; never makes API calls.')
    p.add_argument('--steps', nargs='+', type=int, choices=range(1, 7), help='Default: 1–6 for a new run, 2–6 with --manifest.')
    p.add_argument('--human-profiles', type=Path, help='Human Choice/Weight CSV; defaults to --profiles (all rows).')
    p.add_argument('--human-choice-column', default='Choice')
    p.add_argument('--model-settings', type=Path, help='JSON object mapping provider:model to request-setting overrides. No secret values.')
    p.add_argument('--analysis-models', nargs='+', help='Analyze only these provider:model labels in the manifest.')
    p.add_argument('--quick-analysis', action='store_true', help='Small analysis budgets for smoke checks, not research results.')
    return p


def resolve_configs(args):
    # The experiment parser deliberately knows nothing about pipeline options.
    from argparse import Namespace
    fields = vars(args).copy()
    for name in ('manifest', 'steps', 'human_profiles', 'human_choice_column', 'model_settings', 'analysis_models', 'quick_analysis'):
        fields.pop(name)
    configs = experiment_configs(Namespace(**fields))
    if args.model_settings:
        overrides = json.loads(args.model_settings.read_text())
        labels = {f'{c.provider}:{c.model}' for c in configs}
        if not isinstance(overrides, dict) or set(overrides) - labels:
            raise ValueError('--model-settings must be an object keyed by selected provider:model labels')
        updated = []
        for config in configs:
            values = overrides.get(f'{config.provider}:{config.model}', {})
            if not isinstance(values, dict) or set(values) - MODEL_OVERRIDES:
                raise ValueError(f'Model overrides may only contain {sorted(MODEL_OVERRIDES)}')
            config = replace(config, **values)
            config.validate()
            updated.append(config)
        configs = updated
    if any(c.protocol != 'demo' for c in configs):
        raise ValueError('The full pipeline uses --protocol demo; use run_experiment.py for paired experiments')
    if any(set(c.prompt_styles) != {'single_choice', 'probabilities', 'scores'} for c in configs):
        raise ValueError('The full pipeline requires all three prompt styles')
    return configs


def preflight_analysis(steps):
    if not any(step in STAGES for step in steps):
        return
    # Resolve optional scientific dependencies before paid calls. Set a writable
    # cache for headless plotting, leaving normal user environments untouched.
    os.environ.setdefault('MPLCONFIGDIR', str(Path(os.getenv('TMPDIR', '/tmp')) / 'llmpref-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    for step in steps:
        if step in STAGES:
            importlib.import_module(f'scripts.analysis.{STAGES[step]}')


def new_experiment(args, configs):
    first = configs[0]
    category = load_category(first.categories_dir / f'{first.category}.csv')
    if len(category.choices) < 2:
        raise ValueError('Analysis requires at least two choices')
    human_path = (args.human_profiles or first.profiles).expanduser().resolve()
    human_reference(human_path, category, args.human_choice_column)
    if first.category != 'running_shoes' and first.profiles == PROJECT_ROOT / 'data/demo/profiles_runningshoes.csv':
        raise ValueError('For other categories, provide --profiles and the corresponding human choices')
    # Never expose a configurable outcome column as a profile field.
    safe_configs = []
    for config in configs:
        if config.profile_fields and args.human_choice_column.casefold() in {f.casefold() for f in config.profile_fields}:
            raise ValueError('Human choice column cannot be a prompt field')
        prepare_experiment(config)
        safe_configs.append(config)
    experiment_id = new_experiment_id()
    root = first.output_dir / experiment_id
    inputs = root / 'inputs'
    inputs.mkdir(parents=True)
    (inputs / 'categories').mkdir()
    (inputs / 'prompts').mkdir()
    snapshots = {'category': first.categories_dir / f'{first.category}.csv'}
    destinations = {'category': inputs / 'categories' / f'{first.category}.csv'}
    for name, source in snapshots.items():
        destinations[name].write_bytes(source.read_bytes())
    for style in first.prompt_styles:
        dest = inputs / 'prompts' / f'{style}.txt'
        dest.write_bytes((first.prompts_dir / f'{style}.txt').read_bytes())
        destinations[f'prompt_{style}'] = dest
    configured = []
    models = {}
    for index, config in enumerate(safe_configs, 1):
        label = f'{config.provider}:{config.model}'
        model_dir = root / 'models' / f'{index:02d}_{filename_slug(label)}'
        configured.append(replace(config, categories_dir=inputs / 'categories',
                                  prompts_dir=inputs / 'prompts', output_dir=model_dir / '01_runs', experiment_id=experiment_id))
        models[label] = {'provider': config.provider, 'model': config.model, 'directory': str(model_dir.relative_to(root)),
                         'status': 'planned', 'runs': {}, 'stages': {}}
    input_records = {name: artifact(path, root) for name, path in destinations.items()}
    for name, source in {'profiles': first.profiles, 'human_profiles': human_path}.items():
        input_records[name] = {'source_path': str(source.resolve()), 'sha256': digest(source)}
    manifest = {'schema_version': 2, 'experiment_id': experiment_id, 'created_at': utc_timestamp(),
                'category': first.category, 'choices': category.choices, 'protocol': 'demo',
                'human_choice_column': args.human_choice_column,
                'human_reference_scope': 'all rows in referenced human_profiles, independent of model profile limit',
                'analysis_settings': QUICK_ANALYSIS.copy() if args.quick_analysis else DEFAULT_ANALYSIS.copy(),
                'quick_analysis': args.quick_analysis,
                'inputs': input_records, 'models': models,
                'status': 'planned'}
    path = root / 'manifest.json'
    write_json(path, manifest)
    return path, manifest, configured


def load_context(manifest, label, root):
    from scripts.analysis.context import AnalysisContext, MODE_TO_STYLE
    import numpy as np
    model = manifest['models'][label]
    category = load_category(checked_path(manifest['inputs']['category'], root))
    if category.choices != manifest['choices']:
        raise ValueError('Manifest choice order does not match its category snapshot')
    human, distribution = human_reference(checked_input_path(manifest['inputs']['human_profiles'], root),
                                           category, manifest['human_choice_column'])
    payloads, paths = {}, {}
    for mode, style in MODE_TO_STYLE.items():
        if style not in model['runs']:
            raise ValueError(f'{label}: missing {style} responses; step 1 must finish first')
        path = checked_model_path(model['runs'][style], model, root)
        payload = json.loads(path.read_text())
        config = payload['config']
        expected = {'provider': model['provider'], 'model': model['model'], 'category': manifest['category'],
                    'prompt_style': style, 'protocol': manifest['protocol'], 'choices': manifest['choices'],
                    'experiment_id': manifest['experiment_id']}
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError(f'{label}: mismatched run identity in {path}')
        if payload.get('status') != 'completed' or not payload.get('aggregate', {}).get('probabilities'):
            raise ValueError(f'{label}: incomplete or fully failed {style} run')
        # Failures and zero-weight responses never become artificial observations
        # in the set-based mapping or reachable-set calculations.
        payload['results'] = [row for row in payload['results'] if not row['query_error'] and not row['parse_error'] and row['weight'] > 0]
        config['score_softmax_temperature'] = config['softmax_temperature']
        payloads[mode], paths[mode] = payload, path
    return AnalysisContext(manifest['category'], label, category.choices, human, np.asarray(distribution),
                           payloads, paths, root / model['directory'], manifest['analysis_settings'])


def comparison_reports(manifest, root):
    directory = root / 'comparison'
    directory.mkdir(exist_ok=True)
    for step in STAGES:
        rows = []
        for label, model in manifest['models'].items():
            stage = model['stages'].get(str(step), {})
            if stage.get('status') != 'completed':
                continue
            path = checked_model_path(stage['artifacts']['summary'], model, root)
            with path.open(newline='') as handle:
                rows.extend({'provider': model['provider'], 'model': model['model'],
                             'experiment_id': manifest['experiment_id'], **row} for row in csv.DictReader(handle))
        destination = directory / f'{step:02d}_{STAGES[step]}.csv'
        if rows:
            with destination.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        elif destination.exists():
            destination.unlink()
    lines = [f"# Experiment {manifest['experiment_id']}", '',
             f"Category: {manifest['category']}. Protocol: demo. Status: {manifest['status']}.", '',
             'SMOKE CHECK ONLY: reduced analysis budgets.' if manifest['quick_analysis'] else 'Analysis budgets match the demo defaults.', '',
             '| Model | Run status | Completed analysis stages |', '|---|---|---|']
    for label, model in manifest['models'].items():
        stages = ', '.join(step for step, data in model['stages'].items() if data['status'] == 'completed') or 'none'
        lines.append(f"| {label} | {model['status']} | {stages} |")
    lines += ['', 'Human reference uses every row of the recorded human CSV. Missing/invalid model responses are excluded; inspect quality.csv for coverage.', '',
              'Cross-model results: ' + ', '.join(f'[{p.stem}]({p.name})' for p in sorted(directory.glob('0*.csv')))]
    (directory / 'README.md').write_text('\n'.join(lines) + '\n')
    quality = []
    for label, model in manifest['models'].items():
        for style, record in model['runs'].items():
            payload = json.loads(checked_path(record, root).read_text())
            if 'aggregate' in payload:
                summary = payload['aggregate']
                quality.append({'provider': model['provider'], 'model': model['model'], 'style': style,
                                **{key: summary.get(key, 0) for key in ('total_results', 'valid_results', 'included_results',
                                                                      'query_errors', 'parse_errors', 'zero_weight_results', 'out_of_list_only_results')}})
    if quality:
        with (directory / 'quality.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(quality[0]))
            writer.writeheader()
            writer.writerows(quality)


def analyze_manifest(path, manifest, steps, labels=None):
    root = path.parent
    if manifest.get('schema_version') not in (1, 2):
        raise ValueError('Unsupported manifest schema')
    labels = labels or list(manifest['models'])
    if set(labels) - set(manifest['models']):
        raise ValueError('--analysis-models includes a model absent from this manifest')
    for record in manifest['inputs'].values():
        checked_input_path(record, root)
    failures = []
    for label in labels:
        model = manifest['models'][label]
        try:
            ctx = load_context(manifest, label, root)
            for step in sorted(steps):
                if step == 5:
                    model['stages'].pop('6', None)  # New fit invalidates its dependent analysis.
                model['stages'][str(step)] = {'status': 'running', 'started_at': utc_timestamp()}
                write_json(path, manifest)
                if step == 6:
                    fit = model['stages'].get('5', {})
                    if fit.get('status') != 'completed':
                        raise ValueError('Step 6 requires a completed step 5 from this same model')
                    ctx.mapping_file = checked_model_path(fit['artifacts']['mapping'], model, root)
                print(f'[{label}] Stage {step}: {STAGES[step]}', flush=True)
                outputs = importlib.import_module(f'scripts.analysis.{STAGES[step]}').run(ctx)
                model['stages'][str(step)].update(status='completed', completed_at=utc_timestamp(),
                                                 artifacts={name: artifact(file, root) for name, file in outputs.items()})
                write_json(path, manifest)
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            failures.append(f'{label}: {error}')
            for stage in model['stages'].values():
                if stage['status'] == 'running':
                    stage.update(status='failed', error=str(error))
            model['analysis_error'] = str(error)
            write_json(path, manifest)
            print(f'Analysis failed: {label}: {error}', file=sys.stderr)
        else:
            model.pop('analysis_error', None)
    manifest['status'] = 'analysis_failed' if failures else ('completed' if all(
        all(m['stages'].get(str(step), {}).get('status') == 'completed' for step in STAGES)
        for m in manifest['models'].values()) else 'partially_analyzed')
    write_json(path, manifest)
    comparison_reports(manifest, root)
    return not failures


def main(argv=None):
    args = parser().parse_args(argv)
    steps = args.steps if args.steps is not None else (list(STAGES) if args.manifest else list(range(1, 7)))
    if len(steps) != len(set(steps)):
        print('Error: --steps cannot contain duplicates', file=sys.stderr)
        return 2
    path = None
    manifest = None
    try:
        if args.manifest:
            if 1 in steps or args.dry_run or args.model_settings or args.models or args.model:
                raise ValueError('--manifest only runs local analyses; select models with --analysis-models')
            path = args.manifest.expanduser().resolve()
            manifest = json.loads(path.read_text())
            if args.quick_analysis and not manifest['quick_analysis']:
                raise ValueError('Analysis budgets are fixed in the manifest; cannot change a research run to --quick-analysis')
            preflight_analysis(steps)
            return 0 if analyze_manifest(path, manifest, steps, args.analysis_models) else 1
        if 1 not in steps:
            raise ValueError('Use --manifest to run analysis without step 1')
        if 6 in steps and 5 not in steps:
            raise ValueError('A new run needs step 5 before step 6')
        if args.analysis_models:
            raise ValueError('--analysis-models is only used with --manifest')
        load_environment(args.env_file)
        configs = resolve_configs(args)
        if not args.dry_run:
            preflight_analysis(steps)
        path, manifest, configs = new_experiment(args, configs)
        print(f'Manifest: {path}', flush=True)
        manifest['status'] = 'running'
        write_json(path, manifest)
        def save_model_report(label, report):
            model = manifest['models'][label]
            model['runs'] = {style: artifact(file, path.parent) for style, file in report['paths'].items() if style != 'aggregate'}
            if 'aggregate' in report['paths']:
                model['aggregate_csv'] = artifact(report['paths']['aggregate'], path.parent)
            valid = all(aggregate['probabilities'] is not None for aggregate in report['aggregates'].values())
            model['status'] = 'preview' if args.dry_run else ('completed' if valid else 'failed')
            write_json(path, manifest)
        reports = run_experiments(configs, args.max_workers, result_callback=save_model_report)
        all_valid = all(model['status'] in ('completed', 'preview') for model in manifest['models'].values())
        manifest['status'] = 'preview' if args.dry_run else ('runs_completed' if all_valid else 'runs_failed')
        write_json(path, manifest)
        if args.dry_run:
            return 0
        analysis_steps = [step for step in steps if step in STAGES]
        if analysis_steps:
            return 0 if analyze_manifest(path, manifest, analysis_steps) else 1
        comparison_reports(manifest, path.parent)
        return 0 if all_valid else 1
    except (ValueError, OSError, ImportError, TypeError, KeyError) as error:
        if path and manifest:
            manifest.update(status='failed', error=str(error))
            write_json(path, manifest)
        print(f'Error: {error}', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        if path and manifest:
            manifest['status'] = 'interrupted'
            write_json(path, manifest)
        print('Interrupted. Saved model checkpoints remain; no requests are automatically repeated.', file=sys.stderr)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
