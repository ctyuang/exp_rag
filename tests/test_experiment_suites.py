from __future__ import annotations

import json
import sqlite3
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from raglab.artifacts import Artifacts, pinned_encoder
from raglab.config import dumps_toml, load_config, merge, read_config, validate_config
from raglab.data import Chunk
from raglab.encoders import HashEncoder
from raglab.evaluation.performance import performance_report
from raglab.experiments.report import report
from raglab.experiments.suite import plan_suite, run_suite
from raglab.io import fingerprint
from raglab.progress import Progress
from raglab.runner import run

ROOT = Path(__file__).resolve().parents[1]


class CompositionTests(unittest.TestCase):
    def test_include_paths_belong_to_declaring_file_and_overrides_win(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'components').mkdir()
            (root / 'components/base.toml').write_text('[dataset]\ncorpus="corpus.jsonl"\n[encoder]\nmodel="first"\n')
            (root / 'experiment.toml').write_text('include=["components/base.toml"]\n[encoder]\nmodel="second"\n')
            config = load_config(root / 'experiment.toml')
            self.assertEqual(config['dataset']['corpus'], str(root / 'components/corpus.jsonl'))
            self.assertEqual(config['encoder']['model'], 'second')
            self.assertEqual(tomllib.loads(dumps_toml(config)), config)

    def test_cycles_fail_before_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cycle.toml'
            path.write_text('include=["cycle.toml"]')
            with self.assertRaisesRegex(ValueError, 'cycle'):
                load_config(path)

    def test_suite_keeps_fixed_controls(self):
        plan = plan_suite(ROOT / 'configs/suites/legalbench-methods-v1.toml')
        self.assertEqual([e['method'] for e in plan['entries']], ['dense', 'bm25', 'hybrid'])
        for entry in plan['entries']:
            config = entry['config']
            self.assertEqual(config['generation']['context_max_chars'], 12000)
            self.assertEqual(config['retrieval']['ks'], [5, 10, 20])
            self.assertEqual(config['retrieval']['context_top_k'], 10)
            self.assertEqual(config['chunking']['size_tokens'], 256)
            self.assertEqual(config['chunking']['tokenizer']['model'], 'BAAI/bge-small-en-v1.5')

    def test_invalid_cost_rates_are_rejected(self):
        config = read_config(ROOT / 'configs/demo.toml')
        for cost in ({'currency': 'USD', 'compute_per_hour': -1}, {'compute_per_hour': 1}, {'currency': 'USD', 'bogus': 4}):
            with self.assertRaises(ValueError):
                validate_config(merge(config, {'cost': cost}))

    def test_cached_revision_is_pinned_without_loading_model(self):
        config = {'provider': 'sentence_transformers', 'model': 'org/model'}
        with patch.dict('sys.modules', {'huggingface_hub': type('Hub', (), {'try_to_load_from_cache': staticmethod(lambda *a, **kw: '/cache/models--org--model/snapshots/' + 'a'*40 + '/config.json')})}):
            self.assertEqual(pinned_encoder(config)['revision'], 'a'*40)
        self.assertNotIn('revision', config)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = {'artifacts': {'enabled': True, 'root': self.tmp.name, 'checkpoint_chunks': 2}}
        self.encoder_config = {'provider': 'hash', 'dimension': 8}
        self.chunks = [Chunk(str(i), 'd', f'clause number {i}', i, i+1) for i in range(5)]

    def cache(self):
        return Artifacts(self.config, Progress())

    def test_interrupted_checkpoint_resumes_only_missing_vectors(self):
        encoder = HashEncoder(8)
        original = encoder.encode_documents
        calls = []
        def interrupt(texts):
            calls.append(texts)
            if len(calls) == 2:
                raise KeyboardInterrupt()
            return original(texts)
        cache = self.cache()
        with patch.object(encoder, 'encode_documents', side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                cache.embeddings(self.chunks, 'chunks', self.encoder_config, encoder)
        cache = self.cache()
        with patch.object(encoder, 'encode_documents', wraps=original) as encode:
            values = cache.embeddings(self.chunks, 'chunks', self.encoder_config, encoder)
            self.assertEqual(sum(len(c.args[0]) for c in encode.call_args_list), 3)
        self.assertEqual(values, original([c.text for c in self.chunks]))
        self.assertEqual(cache.records['embeddings']['resumed_chunks'], 2)
        with patch.object(encoder, 'encode_documents', side_effect=AssertionError('warm run reencoded documents')):
            self.assertEqual(self.cache().embeddings(self.chunks, 'chunks', self.encoder_config, encoder), values)

    def test_corrupt_vector_checkpoint_is_rejected(self):
        cache = self.cache()
        encoder = HashEncoder(8)
        cache.embeddings(self.chunks, 'chunks', self.encoder_config, encoder)
        database = Path(cache.records['embeddings']['path']) / 'vectors.sqlite3'
        with sqlite3.connect(database) as db:
            db.execute("UPDATE vectors SET vector=? WHERE position=0", (b'corrupt',))
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            self.cache().embeddings(self.chunks, 'chunks', self.encoder_config, encoder)

    def test_encoder_and_chunk_changes_invalidate_cache(self):
        cache = self.cache()
        cache.embeddings(self.chunks, 'first', self.encoder_config, HashEncoder(8))
        first = cache.records['embeddings']['key']
        cache.embeddings(self.chunks, 'second', self.encoder_config, HashEncoder(8))
        second = cache.records['embeddings']['key']
        cache.embeddings(self.chunks, 'second', {'provider': 'hash', 'dimension': 9}, HashEncoder(9))
        self.assertEqual(len({first, second, cache.records['embeddings']['key']}), 3)

    def test_floating_revision_cannot_reuse_persistent_vectors(self):
        cache = self.cache()
        cache.embeddings(self.chunks, 'chunks', {'provider': 'sentence_transformers', 'model': 'mutable'}, HashEncoder(8))
        self.assertFalse(cache.records['embeddings']['persisted'])
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])

    def test_bad_encoder_batch_never_commits_partial_block(self):
        encoder = HashEncoder(8)
        with patch.object(encoder, 'encode_documents', return_value=[[1.]]) :
            with self.assertRaisesRegex(ValueError, 'incorrect number'):
                self.cache().embeddings(self.chunks, 'chunks', self.encoder_config, encoder)
        cache = self.cache()
        cache.embeddings(self.chunks, 'chunks', self.encoder_config, encoder)
        self.assertEqual(cache.records['embeddings']['resumed_chunks'], 0)


class SuiteExecutionTests(unittest.TestCase):
    def test_suite_freezes_queries_reuses_embeddings_and_retains_quality(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = load_config(ROOT / 'configs/profiles/offline-v1.toml')
            profile['artifacts']['root'] = str(root / 'cache')
            (root / 'profile.toml').write_text(dumps_toml(profile))
            suite = {'suite': {'id': 'test', 'profile': 'profile.toml', 'repetitions': 2,
                              'corpora': [str(ROOT / 'configs/corpora/enterprise-fixture.toml')],
                              'encoders': [str(ROOT / 'configs/encoders/hash-fixture.toml')],
                              'methods': [str(ROOT / f'configs/methods/{m}.toml') for m in ('dense','hybrid')]}}
            (root / 'suite.toml').write_text(dumps_toml(suite))
            with patch('raglab.experiments.runner.ChatGenerator', side_effect=AssertionError('offline API call')):
                plan = run_suite(root / 'suite.toml', root / 'output')
            self.assertEqual(plan['status'], 'complete')
            manifests = [json.loads(p.read_text()) for p in sorted((root/'output/runs').glob('*/manifest.json'))]
            self.assertEqual(len(manifests), 4)
            self.assertTrue(all(m['selected_query_ids'] == manifests[0]['selected_query_ids'] for m in manifests))
            self.assertFalse(manifests[0]['artifacts']['embeddings']['reused'])
            self.assertTrue(all(m['artifacts']['embeddings']['reused'] for m in manifests[1:]))
            quality = [json.loads(p.read_text()) for p in sorted((root/'output/runs').glob('*/quality.json'))]
            self.assertEqual(quality[0], quality[1])
            self.assertEqual(quality[2], quality[3])
            comparison = json.loads((root/'output/comparison/comparison.json').read_text())
            self.assertTrue(all(r['generation_api_cost'] == 0 for r in comparison))
            self.assertTrue(all(r['online_compute_cost_estimate'] is None for r in comparison))
            self.assertTrue(all(r['seconds/query_encoding/p50'] > 0 for r in comparison))
            self.assertTrue(all(r['seconds/end_to_end/p95'] >= r['seconds/query_encoding/p95'] for r in comparison))
            with self.assertRaises(FileExistsError):
                run_suite(root/'suite.toml', root/'output')

    def test_prepare_never_constructs_generation_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = read_config(ROOT / 'configs/demo.toml')
            config['generation'].update(enabled=True, model='fixture', base_url='https://invalid.example', require_api_key=True)
            (root/'config.toml').write_text(dumps_toml(config))
            with patch('raglab.experiments.runner.ChatGenerator', side_effect=AssertionError('prepare contacted LLM')):
                result = run(root/'config.toml', root/'prepared', prepare_only=True)
            self.assertEqual(result['records'], 0)
            self.assertEqual(json.loads((root/'prepared/manifest.json').read_text())['kind'], 'preparation')

    def test_cli_report_command(self):
        from raglab.cli import main
        import sys
        with patch.object(sys, 'argv', ['raglab', 'report', '--runs', 'a', '--output', 'b']), patch('raglab.cli.report', return_value=[] ) as compare, patch('builtins.print'):
            main()
        compare.assert_called_once_with([Path('a')], Path('b'))

    def test_pricing_uses_actual_usage_and_unknown_is_null(self):
        config = {'generation': {'enabled': True}}
        rows = [{'method':'dense', 'language':'en', 'timing_seconds':{'end_to_end': 2},
                 'response': {'usage': {'prompt_tokens': 100, 'completion_tokens': 20}}}]
        result = performance_report(rows, config, 1, {})
        self.assertIsNone(result['groups']['dense|en']['generation_api_cost'])
        config['cost'] = {'currency': 'USD', 'input_per_million_tokens': 1, 'output_per_million_tokens': 2, 'compute_per_hour': 1}
        result = performance_report(rows, config, 1, {})
        self.assertAlmostEqual(result['groups']['dense|en']['generation_api_cost'], .00014)
        self.assertAlmostEqual(result['setup_compute_cost_estimate'], 1/3600)


if __name__ == '__main__':
    unittest.main()
