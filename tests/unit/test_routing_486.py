"""Exercise production functions without starting any scheduler or paid adapter."""
import ast
import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import model_registry


def isolate(path, *names, **deps):
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(nodes, []), path, 'exec'), deps)
    return deps


class Routing(unittest.TestCase):
    def test_studio(self):
        adapter, log = Mock(), Mock()
        scope = isolate('app_v3.py', '_pinned_caller', 'resolve_picker_spec', 'call_llm',
                        'call_llm_stream', model_registry=model_registry, PICKER_DEFAULT_MODEL='x',
                        PICKER_MODEL_BY_KEY={'x': {'model': 'claude-opus-4-6'}},
                        _LLM_ADAPTERS={'anthropic': adapter}, record_llm_usage=log,
                        MODEL_TIERS={}, _get_api_keys=lambda *args: {})
        pick = scope['_pinned_caller']
        with self.assertRaises(ValueError):
            pick('unknown', {})
        with self.assertRaises(ValueError):
            pick('x', {})
        with self.assertRaises(ValueError):
            scope['call_llm'](messages=[], tier='unknown')
        with self.assertRaises(ValueError):
            list(scope['call_llm_stream'](messages=[], tier='unknown'))
        adapter.assert_not_called()
        tree = ast.parse(Path('app_v3.py').read_text())
        features = set()
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
            for p in calls:
                if p.func.id != '_pinned_caller' or not p.keywords:
                    continue
                label = p.keywords[0].value.value
                func = pick('x', {'anthropic': 'fixture'}, feature=label)
                for call in calls:
                    if call.func.id == '_llm':
                        func(**{kw.arg: 'fixture' for kw in call.keywords})
                        self.assertEqual(log.call_args.args[0], label)
                        self.assertEqual(adapter.call_args.kwargs['model'], 'claude-opus-4-6')
                        features.add(label)
        self.assertEqual(len(features), 7)

    def test_cleanup_never_rewrites_transcript(self):
        tree = ast.parse(Path('app_v3.py').read_text())
        fn = next(n for n in tree.body if getattr(n, 'name', '') == '_run_transcription')
        gate = next(n for n in ast.walk(fn) if isinstance(n, ast.If) and 'cleanup_final' in ast.unparse(n.test))
        original = 'ACME did not cut by 15%. 매출 삼억 원'
        for text, reason, status in [(original, 'end_turn', 'unchanged'),
                                    (original[:-3], 'max_tokens', 'incomplete'),
                                    (original.replace('not', ''), 'end_turn', 'review'),
                                    (original.replace('억','조'), 'end_turn', 'review')]:
            job = {}
            env = dict(transcript_text=original, cleaned=text, cleanup_final=SimpleNamespace(stop_reason=reason),
                       _transcription_jobs={1: job}, job_id=1)
            exec(compile(ast.Module([gate], []), 'cleanup', 'exec'), env)
            self.assertEqual(env['transcript_text'], original)
            self.assertEqual(job['cleanupStatus'], status)
            self.assertEqual(job.get('cleanupSuggestion'), text if status == 'review' else None)

    def test_media(self):
        app = Mock()
        judge = isolate('media_trackers/material.py', '_judge_material', app_v3=app, re=re,
                        json=json, MATERIAL_JUDGE_PROMPT='x')['_judge_material']
        for value, expected in [('false', False), ('true', True), ('"false"', None), ('bad', None)]:
            app.call_llm.return_value = dict(text='{"material":'+value+'}')
            self.assertIs(judge('fixture'), expected)
        e = isolate('media_trackers/extractor.py', '_points', '_parse_json', '_call_haiku',
                    app_v3=app, json=json, EXTRACTION_PROMPT='x')
        app.call_llm.return_value = dict(text='{"points":[]}')
        self.assertEqual(e['_points'](e['_call_haiku']('x'*30000+'TAIL')), [])
        self.assertTrue(app.call_llm.call_args.kwargs['messages'][0]['content'].endswith('TAIL'))
        for bad in [{}, {'points':[None]}, {'points':[{'text':'x','tickers':'A'}]}]:
            with self.assertRaises(ValueError):
                e['_points'](bad)
        with self.assertRaises(ValueError):
            e['_parse_json']('{"points":[')

    def test_compaction(self):
        render = isolate('summary_lab.py', '_source_records', json=json)['_source_records']
        p = dict(id='P1', record='r', passages=['이익 \n 15%', 'no change'], issues=['A','B'])
        state = dict(parts={'1':p})
        legacy = render(state)
        state['recordEncoding'] = 'compact-v1'
        self.assertLess(len(render(state)), len(legacy))
        self.assertEqual(json.loads(render(state).splitlines()[1].split(': ',1)[1]), p['passages'])
        p['issues'] = []
        for data in ['\u202eA', '이'*3000, '이'*15000]:
            p['passages'] = [data]
            self.assertEqual(render(state), render(dict(parts=state['parts'])))

        p['passages'] = ['매출'*100]
        p['record'] += 'x' * (15990 - len(render(dict(parts=state['parts']))))
        self.assertEqual(len(render(state)), 15990)
