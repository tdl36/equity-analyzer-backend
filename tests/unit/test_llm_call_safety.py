"""Hermetic paid-call boundaries: no real database or provider calls."""
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import unittest
import model_registry
import llm_call_safety as safety

TREE=ast.parse(Path('app_v3.py').read_text())
def function(name,**scope):
    node=next(x for x in TREE.body if isinstance(x,ast.FunctionDef) and x.name==name)
    node=copy.deepcopy(node);node.decorator_list=[]
    scope.update(llm_call_safety=safety,model_registry=model_registry)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'safe_fixture','exec'),scope)
    return scope[name]

class SafetyTests(unittest.TestCase):
    def test_tier_stops_after_ambiguous_failure(self):
        paid=Mock(side_effect=TimeoutError('provider details'))
        other=Mock();ledger=Mock()
        fn=function('call_llm',_get_api_keys=lambda *a:{'anthropic':'synthetic','openai':'synthetic'},
            MODEL_TIERS={'standard':[('anthropic','chosen'),('openai','other')]},
            _LLM_ADAPTERS={'anthropic':paid,'openai':other},record_llm_usage=ledger,
            _is_retryable=function('_is_retryable'),LLMError=lambda errors:RuntimeError('stopped'))
        with self.assertRaises(RuntimeError):fn(messages=[],system='')
        self.assertEqual(paid.call_count,1);other.assert_not_called()
        receipt=ledger.call_args.args[1];self.assertTrue(receipt['usage_unknown']);self.assertEqual(receipt['outcome'],'unknown')
    def test_outer_retry_does_not_repeat_an_interrupted_stream(self):
        calls=[]
        def stream(**kwargs):
            calls.append(kwargs);yield ' ';raise TimeoutError('interrupted')
        fn=function('_call_llm_stream_with_retry',call_llm_stream=stream,_is_transient_llm_error=function('_is_transient_llm_error'))
        with self.assertRaises(TimeoutError):fn(messages=[],system='',tier='standard',max_tokens=100,api_key='synthetic')
        self.assertEqual(len(calls),1)
    def test_pinned_missing_key_never_falls_back(self):
        fn=function('_call_pinned_long',resolve_picker_spec=lambda _:dict(provider='anthropic',model='chosen'),_get_api_keys=lambda _: {})
        with self.assertRaisesRegex(ValueError,'not changed'):fn(messages=[],system='',model_key='x',max_tokens=10,api_key='')
    def test_pinned_failure_never_changes_model_or_retries(self):
        call=Mock(side_effect=TimeoutError());ledger=Mock()
        fn=function('_call_pinned_long',resolve_picker_spec=lambda _:dict(provider='anthropic',model='chosen'),_get_api_keys=lambda _: {'anthropic':'synthetic'},_call_anthropic_stream=call,record_llm_usage=ledger)
        with self.assertRaisesRegex(RuntimeError,'No automatic retry'):fn(messages=[],system='',model_key='x',max_tokens=10,api_key='synthetic')
        self.assertEqual(call.call_count,1);self.assertEqual(ledger.call_args.args[1]['model'],'chosen')
    def test_retired_gemini_is_rejected_before_client_construction(self):
        client=Mock()
        fn=function('_call_gemini',genai=SimpleNamespace(Client=client))
        with self.assertRaisesRegex(ValueError,'retired'):
            fn(messages=[],system='',model='gemini-2.5-flash',max_tokens=10,timeout=1,api_key='synthetic')
        client.assert_not_called()

    def test_unknown_picker_is_not_defaulted(self):
        fn=function('resolve_picker_spec',PICKER_DEFAULT_MODEL='ok',PICKER_MODEL_BY_KEY={'ok':{'model':'claude-opus-4-6'}})
        with self.assertRaisesRegex(ValueError,'no substitution'):fn('misspelled')
        self.assertEqual(fn(None)['model'],'claude-opus-4-6')
    def test_gemini_thinking_is_billed_and_cached_input_not_double_counted(self):
        u=safety.gemini_usage(SimpleNamespace(usage_metadata=SimpleNamespace(prompt_token_count=1000,candidates_token_count=100,thoughts_token_count=50,cached_content_token_count=500)))
        self.assertEqual(u['output_tokens'],150)
        self.assertAlmostEqual(model_registry.estimate('gemini-3.5-flash-lite',u),.00054)
    def test_future_price_schedule_is_not_left_at_promotional_rates(self):
        from datetime import date
        usage={'input_tokens':1000000,'output_tokens':1000000}
        self.assertEqual(model_registry.estimate('gemini-3.8-flash',usage,date(2026,12,31)),4.5)
        self.assertEqual(model_registry.estimate('gemini-3.8-flash',usage,date(2027,1,1)),9)
    def test_unknown_usage_saved_as_null_not_free(self):
        from contextlib import contextmanager
        cur=Mock()
        @contextmanager
        def db(**kw):yield None,cur
        fn=function('record_llm_usage',get_db=db,json=json,llm_cost_usd=Mock())
        fn('test',safety.failure_receipt('anthropic','chosen',TimeoutError()))
        params=cur.execute.call_args.args[1]
        self.assertIsNone(params[6]);self.assertEqual(json.loads(params[8])['outcome'],'unknown')
    def test_poster_failure_does_not_submit_another_aspect_ratio(self):
        call=Mock(side_effect=TimeoutError())
        client=SimpleNamespace(models=SimpleNamespace(generate_content=call))
        config=lambda **kw: kw
        types=SimpleNamespace(HttpOptions=config,HttpRetryOptions=config,GenerateContentConfig=config,ImageConfig=config)
        fn=function('_onepager_poster_image',ONEPAGER_IMAGE_BY_KEY={'gemini':{'model':'gemini-3-pro-image'}},genai=SimpleNamespace(Client=lambda **kw:client),genai_types=types)
        image,error=fn('synthetic','gemini',{'gemini':'synthetic'})
        self.assertIsNone(image);self.assertTrue(error);self.assertEqual(call.call_count,1)

    def test_retired_poster_excluded_and_no_default_substitution(self):
        fn=function('list_onepager_poster_models',ONEPAGER_IMAGE_MODELS=[dict(key='openai',model='gpt-image-1'),dict(key='gemini',model='gemini-3-pro-image')],jsonify=lambda x:x)
        result=fn();self.assertEqual([x['key'] for x in result['models']],['gemini']);self.assertIsNone(result['default']);self.assertEqual(result['unavailable'][0]['key'],'openai')

if __name__=='__main__':unittest.main()
