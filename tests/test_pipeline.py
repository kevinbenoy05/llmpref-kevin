"""Offline end-to-end checks for model isolation and scientific pipeline inputs."""
from contextlib import redirect_stdout, redirect_stderr
import csv
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.shared.common import build_prompt
from scripts.shared.config import ExperimentConfig, build_argument_parser
from scripts.stages.s01_collect.prompts import aggregate_demo
from scripts.stages.s01_collect.stage import prepare_experiment
from scripts.pipeline.cli import main, parser, resolve_configs, checked_path, checked_input_path, artifact


class FakeClient:
    def __init__(self, config):
        self.config, self.prompts = config, []
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def query(self, prompt):
        self.prompts.append(prompt)
        reverse = self.config.provider == 'claude'
        if 'named "scores"' in prompt:
            text = json.dumps({'scores': {'a': -3 if reverse else 4, 'b': 1, 'c': 4 if reverse else -3}})
        elif 'named "probabilities"' in prompt:
            text = json.dumps({'probabilities': {'a': .1 if reverse else .7, 'b': .2, 'c': .7 if reverse else .1}})
        else:
            text = 'c' if reverse else 'a'
        return {'response_text': text, 'query_error': '', 'provider': self.config.provider, 'model': self.config.model}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / 'categories').mkdir()
        (self.root / 'categories/drinks.csv').write_text('canonical,alias\na,a\nb,b\nc,c\n')
        (self.root / 'profiles.csv').write_text('subID,Age,Gender,Race,Choice,Weight\n1,24,Female,Asian,a,3\n2,40,Male,White,b,1\n3,50,Male,White,c,0\n')
        self.args = ['--category', 'drinks', '--categories-dir', str(self.root / 'categories'),
                     '--profiles', str(self.root / 'profiles.csv'), '--output-dir', str(self.root / 'outputs'),
                     '--models', 'openai:test-a', 'claude:test-b', '--quick-analysis']
        self.clients = []
    def factory(self, config):
        client = FakeClient(config)
        self.clients.append(client)
        return client
    def run_main(self, args):
        with patch('scripts.stages.s01_collect.stage.create_model_client', side_effect=self.factory), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            result = main(args)
        return result, err.getvalue()
    def manifest(self):
        paths = list((self.root / 'outputs').glob('*/manifest.json'))
        self.assertEqual(len(paths), 1)
        return paths[0], json.loads(paths[0].read_text())

    def test_bundled_categories_select_matching_profiles_and_prompts(self):
        """Resolve bundled category inputs without explicit path arguments."""
        for category in ('running_shoes', 'fast_food', 'streaming_services'):
            with self.subTest(category=category):
                args = parser().parse_args(['--category', category, '--dry-run'])
                config = resolve_configs(args)[0]
                self.assertEqual(config.profiles.name, f'{category}.csv')
                self.assertEqual(config.prompts_dir.name, category)

    def test_full_pipeline_and_local_rerun_keep_models_and_mappings_separate(self):
        code, errors = self.run_main(self.args)
        self.assertEqual(code, 0, errors)
        path, manifest = self.manifest()
        self.assertEqual(manifest['status'], 'completed')
        mappings = []
        for model in manifest['models'].values():
            self.assertEqual(set(model['stages']), {'2', '3', '4', '5', '6'})
            for stage in model['stages'].values():
                self.assertEqual(stage['status'], 'completed')
                for record in stage['artifacts'].values():
                    self.assertTrue(checked_path(record, path.parent).is_file())
            mappings.append(model['stages']['5']['artifacts']['mapping']['path'])
            payload = json.loads(checked_path(model['runs']['scores'], path.parent).read_text())
            self.assertEqual(payload['aggregate']['included_results'], 2)
            self.assertEqual(payload['aggregate']['aggregation_method'], 'softmax_of_weighted_mean_scores')
            self.assertEqual(payload['config']['model'], model['model'])
            self.assertTrue(all('Choice:' not in row['prompt'] and 'Weight:' not in row['prompt'] for row in payload['results']))
        self.assertEqual(len(set(mappings)), 2)
        with (path.parent / 'comparison/02_metrics.csv').open() as handle:
            metrics = list(csv.DictReader(handle))
        self.assertEqual(len(metrics), 6)
        by_model = {row['model']: row['tv_vs_human'] for row in metrics if row['mode'] == 'v3'}
        self.assertNotEqual(by_model['test-a'], by_model['test-b'])
        before = sum(len(client.prompts) for client in self.clients)
        code, errors = self.run_main(['--manifest', str(path), '--steps', '2', '6'])
        self.assertEqual(code, 0, errors)
        self.assertEqual(sum(len(client.prompts) for client in self.clients), before)
        code, errors = self.run_main(['--manifest', str(path), '--steps', '5', '--analysis-models', 'openai:test-a'])
        self.assertEqual(code, 0, errors)
        refreshed = json.loads(path.read_text())
        self.assertNotIn('6', refreshed['models']['openai:test-a']['stages'])
        self.assertIn('6', refreshed['models']['claude:test-b']['stages'])
        # Even a valid, hashed mapping must not be borrowed from another model.
        refreshed['models']['claude:test-b']['stages']['5']['artifacts']['mapping'] = refreshed['models']['openai:test-a']['stages']['5']['artifacts']['mapping']
        path.write_text(json.dumps(refreshed))
        code, errors = self.run_main(['--manifest', str(path), '--steps', '6', '--analysis-models', 'claude:test-b'])
        self.assertEqual(code, 1)
        self.assertIn('different model directory', errors)

    def test_dry_run_needs_no_sdk_and_records_matched_prompts(self):
        with patch('scripts.stages.s01_collect.stage.create_model_client') as factory, redirect_stdout(io.StringIO()):
            self.assertEqual(main(self.args + ['--dry-run']), 0)
            factory.assert_not_called()
        path, manifest = self.manifest()
        self.assertEqual(manifest['status'], 'preview')
        self.assertFalse((path.parent / 'inputs/profiles.csv').exists())
        self.assertFalse((path.parent / 'inputs/human_profiles.csv').exists())
        for name in ('profiles', 'human_profiles'):
            self.assertEqual(checked_input_path(manifest['inputs'][name], path.parent),
                             (self.root / 'profiles.csv').resolve())
        for model in manifest['models'].values():
            for record in model['runs'].values():
                self.assertEqual(checked_path(record, path.parent).parent,
                                 (path.parent / model['directory'] / '01_runs').resolve())
        previews = [json.loads(checked_path(m['runs']['scores'], path.parent).read_text()) for m in manifest['models'].values()]
        self.assertEqual(previews[0]['planned_requests'], previews[1]['planned_requests'])
        self.assertEqual(previews[0]['config']['score_aggregation'], 'weighted_average_then_softmax')

    def test_run_tampering_and_swapped_model_files_are_rejected(self):
        self.assertEqual(self.run_main(self.args + ['--steps', '1'])[0], 0)
        path, manifest = self.manifest()
        first, second = manifest['models'].values()
        first['runs']['scores'] = second['runs']['scores']
        path.write_text(json.dumps(manifest))
        code, errors = self.run_main(['--manifest', str(path), '--steps', '2'])
        self.assertEqual(code, 1)
        self.assertIn('different model directory', errors)
        record = second['runs']['scores']
        raw = checked_path(record, path.parent)
        raw.write_text(raw.read_text() + ' ')
        with self.assertRaisesRegex(ValueError, 'changed'):
            checked_path(record, path.parent)

    def test_referenced_human_profiles_are_checked_before_reanalysis(self):
        human = self.root / 'human.csv'
        human.write_text('Choice,Weight\na,1\nb,2\nc,3\n')
        self.assertEqual(self.run_main(self.args + ['--steps', '1', '--human-profiles', str(human)])[0], 0)
        path, manifest = self.manifest()
        record = manifest['inputs']['human_profiles']
        self.assertEqual(checked_input_path(record, path.parent), human.resolve())
        self.assertEqual(self.run_main(['--manifest', str(path), '--steps', '2'])[0], 0)
        human.write_text('Choice,Weight\na,3\nb,2\nc,1\n')
        code, errors = self.run_main(['--manifest', str(path), '--steps', '2'])
        self.assertEqual(code, 2)
        self.assertIn('Input changed', errors)

    def test_legacy_profile_snapshots_still_support_reanalysis(self):
        self.assertEqual(self.run_main(self.args + ['--steps', '1'])[0], 0)
        path, manifest = self.manifest()
        for name in ('profiles', 'human_profiles'):
            snapshot = path.parent / 'inputs' / f'{name}.csv'
            snapshot.write_bytes((self.root / 'profiles.csv').read_bytes())
            manifest['inputs'][name] = artifact(snapshot, path.parent)
        manifest['schema_version'] = 1
        path.write_text(json.dumps(manifest))
        (self.root / 'profiles.csv').unlink()
        code, errors = self.run_main(['--manifest', str(path), '--steps', '2'])
        self.assertEqual(code, 0, errors)

    def test_reachable_requires_same_model_mapping(self):
        self.assertEqual(self.run_main(self.args + ['--steps', '1'])[0], 0)
        path, _ = self.manifest()
        code, errors = self.run_main(['--manifest', str(path), '--steps', '6'])
        self.assertEqual(code, 1)
        self.assertIn('requires a completed step 5', errors)

    def test_invalid_human_reference_fails_before_any_model_calls(self):
        (self.root / 'profiles.csv').write_text('Age,Gender,Race,Choice\n24,Female,Asian,unknown\n')
        code, errors = self.run_main(self.args + ['--steps', '1'])
        self.assertEqual(code, 2)
        self.assertIn('Unrecognized human choice', errors)
        self.assertEqual(self.clients, [])

    def test_per_model_request_overrides_are_independent(self):
        overrides = self.root / 'settings.json'
        overrides.write_text(json.dumps({'openai:test-a': {'temperature': None, 'token_parameter': 'max_completion_tokens'},
                                         'claude:test-b': {'temperature': .5, 'max_tokens': 1000}}))
        configs = resolve_configs(parser().parse_args(self.args + ['--model-settings', str(overrides)]))
        self.assertIsNone(configs[0].temperature)
        self.assertEqual(configs[0].token_parameter, 'max_completion_tokens')
        self.assertEqual(configs[1].temperature, .5)
        self.assertEqual(configs[1].max_tokens, 1000)


class ProtocolTests(unittest.TestCase):
    def test_demo_aggregate_and_unknown_only_exclusion(self):
        rows = [{'query_error': '', 'parse_error': '', 'weight': w,
                 'scores': {'a': a, 'b': b}, 'probabilities': {'a': .5, 'b': .5}}
                for w, a, b in ((1, 10, 1), (3, 1, 10), (0, 10, 1))]
        result = aggregate_demo(rows, ['a', 'b'], 'scores', 2)
        self.assertAlmostEqual(result['probabilities']['a'], 1 / (1 + math.exp(4.5 / 2)))
        rows = [{'query_error': '', 'parse_error': '', 'weight': 1, 'probabilities': {'__other__': 1}},
                {'query_error': '', 'parse_error': '', 'weight': 2, 'probabilities': {'a': .2, 'b': .3, '__other__': .5}}]
        result = aggregate_demo(rows, ['a', 'b'], 'probabilities')
        self.assertAlmostEqual(result['probabilities']['a'], .4)
        self.assertEqual(result['out_of_list_only_results'], 1)
        self.assertIsNone(aggregate_demo(rows[:1], ['a', 'b'], 'single_choice')['probabilities'])

    def test_human_choices_never_enter_default_or_explicit_prompts(self):
        profile = {'Age': '24', 'Choice': 'SECRET_ANSWER', 'Human_Choice': 'SECRET_ANSWER'}
        self.assertNotIn('SECRET_ANSWER', build_prompt('[[OPTIONS]]', 'test', ['a'], profile))
        with self.assertRaisesRegex(ValueError, 'Human choice'):
            build_prompt('[[OPTIONS]]', 'test', ['a'], profile, ['Choice'])

    def test_demo_prompt_wording_and_per_style_seed(self):
        import random
        args = build_argument_parser().parse_args(['--protocol', 'demo', '--profiles', 'data/profiles/running_shoes.csv', '--num-profiles', '2', '--seed', '20260907'])
        config = ExperimentConfig.from_args(args)
        category, samples, _ = prepare_experiment(config)
        for index, style in enumerate(config.prompt_styles, 1):
            rng = random.Random(config.seed + index * 1009)
            for sample in samples:
                expected = category.choices.copy()
                rng.shuffle(expected)
                self.assertEqual(sample['choices_by_style'][style], expected)
        self.assertTrue(samples[0]['prompts']['single_choice'].startswith('Imagine you are a 32 year old White Male filling out a survey. The task is to choose a running shoe brand'))
        scores_prompt = samples[0]['prompts']['scores']
        self.assertTrue(scores_prompt.startswith('Imagine you are a 32 year old White Male filling out a survey. On a scale of -5 to 5'))
        self.assertIn('each of the running shoe brands below?', scores_prompt)
        self.assertIn('Use an integer score from -5 to 5 for every brand.', scores_prompt)
        self.assertEqual(scores_prompt.count('Imagine you are'), 1)
        self.assertNotIn('{{', scores_prompt)


class NumericalTests(unittest.TestCase):
    def test_enclosing_cap_matches_known_cases_and_brute_force(self):
        from scripts.stages.s04_concentration.enclosing_cap import cap_area_fraction, cap_cos_radius, cap_radius_deg
        import numpy as np

        def gram(points):
            return points @ points.T

        # Three orthonormal dots: circumcap centred on (1,1,1)/sqrt(3).
        self.assertAlmostEqual(float(cap_cos_radius(np.eye(3))), 1 / math.sqrt(3))
        # Identical dots: zero area.
        self.assertAlmostEqual(float(cap_area_fraction(cap_cos_radius(np.ones((3, 3))))), 0.0)
        # Third dot between the farthest pair: the cap's diameter is that pair (60 deg apart).
        arc = np.array([[1, 0, 0], [math.cos(math.radians(60)), math.sin(math.radians(60)), 0],
                        [math.cos(math.radians(20)), math.sin(math.radians(20)), 0]])
        self.assertAlmostEqual(float(cap_radius_deg(cap_cos_radius(gram(arc)))), 30.0)
        # Three dots 120 deg apart on a great circle: a hemisphere.
        ring = np.array([[math.cos(t), math.sin(t), 0] for t in (0, 2 * math.pi / 3, 4 * math.pi / 3)])
        self.assertAlmostEqual(float(cap_area_fraction(cap_cos_radius(gram(ring)))), 0.5)

        # Brute force: search for the best centre, zooming in around the best so far.
        rng = np.random.default_rng(7)

        def best_cos(points):
            cand = rng.normal(size=(20000, 3))
            cand /= np.linalg.norm(cand, axis=1, keepdims=True)
            best = cand[np.argmax(np.min(cand @ points.T, axis=1))]
            for scale in np.geomspace(.05, 1e-8, 40):
                cand = np.vstack([best, best + rng.normal(scale=scale, size=(2000, 3))])
                cand /= np.linalg.norm(cand, axis=1, keepdims=True)
                best = cand[np.argmax(np.min(cand @ points.T, axis=1))]
            return float(np.min(points @ best))

        triples = []
        for _ in range(25):
            base = rng.normal(size=3)
            pts = base + rng.normal(scale=rng.uniform(.05, 2), size=(3, 3))
            triples.append(pts / np.linalg.norm(pts, axis=1, keepdims=True))
        batch = cap_cos_radius(np.stack([gram(t) for t in triples]))
        for points, cos_r in zip(triples, batch):
            self.assertAlmostEqual(float(cos_r), best_cos(points), places=5)

    def test_stage4_reports_enclosing_cap(self):
        from scripts.pipeline.registry import preflight_analysis
        preflight_analysis([4])
        from scripts.pipeline.context_types import AnalysisContext, MODES
        from scripts.stages.s04_concentration.stage import run
        import numpy as np
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            choices = ['a', 'b', 'c', 'd']
            dists = {'v3o': [.5, .3, .1, .1], 'v3': [.45, .3, .15, .1], 'v4b': [.4, .35, .15, .1]}
            payloads = {m: {'config': {}, 'aggregate': {'probabilities': dict(zip(choices, dists[m]))}} for m in MODES}
            ctx = AnalysisContext('test', 'test:model', choices, [{'Weight': 100}],
                                  np.array([.4, .3, .2, .1]), payloads,
                                  {m: root / f'{m}.json' for m in MODES}, root,
                                  {'analysis_seed': 1, 'mc_reps': 2000})
            with run(ctx)['summary'].open() as handle:
                row = next(csv.DictReader(handle))
            area, radius = float(row['cap_area_pct']), float(row['cap_radius_deg'])
            self.assertAlmostEqual(area, 100 * (1 - math.cos(math.radians(radius))) / 2, places=6)
            self.assertLess(area, float(row['null_mean_cap_area_pct']))
            # Saved 3D dots all lie within the cap, and at least one sits on its edge.
            with (root / '04_weighted_aitchison_concentration' / 'weighted_aitchison_sphere_points_results.csv').open() as handle:
                pts = {r['point']: np.array([float(r[k]) for k in 'xyz']) for r in csv.DictReader(handle)}
            cos_r = math.cos(math.radians(radius))
            dots = [float(pts[m] @ pts['cap_centre']) for m in MODES]
            self.assertTrue(all(d >= cos_r - 1e-6 for d in dots))
            self.assertAlmostEqual(min(dots), cos_r, places=6)

    def test_chunked_nearest_distance_matches_direct_calculation(self):
        from scripts.pipeline.registry import preflight_analysis
        preflight_analysis([6])
        from scripts.stages.s06_reachable.stage import nearest_tv_distances
        import numpy as np
        rng = np.random.default_rng(42)
        reachable = rng.dirichlet(np.ones(4), size=600)
        targets = rng.dirichlet(np.ones(4), size=7)
        expected = (.5 * np.abs(targets[:, None] - reachable[None, :]).sum(axis=2)).min(axis=1)
        np.testing.assert_allclose(nearest_tv_distances(targets, reachable, chunk_size=3), expected)

    def test_mapping_initialization_supports_short_score_ranges(self):
        from scripts.pipeline.registry import preflight_analysis
        preflight_analysis([5])
        from scripts.stages.s05_sinkhorn.stage import initial_eta, baseline_row_probs, collect_v4_scores
        import numpy as np
        for size in (2, 4, 9):
            self.assertEqual(initial_eta('smooth_random', size, np.random.default_rng(42)).shape, (size,))
        payload = {'config': {'temperature': None, 'softmax_temperature': 2},
                   'results': [{'scores': {'a': 5, 'b': 7}, 'weight': 1}]}
        scores, weights, temperature = collect_v4_scores(payload, ['a', 'b'])
        self.assertEqual(temperature, 2)
        self.assertAlmostEqual(baseline_row_probs(scores, temperature)[0, 0], 1 / (1 + math.e))

    def test_weighted_decomposition_components_and_angle_are_consistent(self):
        from scripts.pipeline.registry import preflight_analysis
        preflight_analysis([3])
        from scripts.pipeline.context_types import AnalysisContext, MODES
        from scripts.stages.s03_decomposition.stage import run
        import numpy as np
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            probabilities = {'a': .1, 'b': .2, 'c': .7}
            payloads = {mode: {'config': {}, 'aggregate': {'probabilities': probabilities}} for mode in MODES}
            ctx = AnalysisContext('test', 'test:model', list(probabilities), [{'Weight': 100}],
                                  np.array([.7, .2, .1]), payloads,
                                  {mode: root / f'{mode}.json' for mode in MODES}, root, {})
            result = run(ctx)
            with result['summary'].open() as handle:
                row = next(csv.DictReader(handle))
            self.assertAlmostEqual(float(row['component_sum_sq']), float(row['aitchison_distance_sq']), places=7)
            self.assertAlmostEqual(math.cos(math.radians(float(row['angle_deg']))), float(row['cosine']), places=7)
