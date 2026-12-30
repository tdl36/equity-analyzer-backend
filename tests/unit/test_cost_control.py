"""No provider calls. Optional pgserver runs a disposable, socket-only cluster."""
import ast
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
from flask import Flask, jsonify, request
import cost_control as meter
import model_registry
import llm_call_safety

MODEL = 'claude-opus-4-6'


class Policy(unittest.TestCase):
    def test_clear_must_be_explicit(self):
        for value in (None, False, True, -1, 'NaN', 'inf', '', '1.001', [], 10**10):
            with self.assertRaises(ValueError):
                meter.parse_cap(value)
        self.assertEqual(meter.parse_cap(0), 0)
        self.assertEqual(str(meter.parse_cap('100.01')), '100.01')

    def test_db_failure_does_not_call_provider(self):
        submit = Mock()
        with patch.object(meter, '_db', side_effect=ConnectionError):
            with self.assertRaises(meter.Blocked):
                meter.adapter('anthropic')(submit)(model=MODEL, messages=[], max_tokens=10)
        submit.assert_not_called()


@contextmanager
def db(commit=False):
    import psycopg2
    from psycopg2.extras import RealDictCursor
    with closing(psycopg2.connect(server.get_uri())) as conn, conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        yield conn, cur


class Reservations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global server
        try:
            import pgserver
        except ImportError:
            raise unittest.SkipTest('install pgserver for disposable database tests')
        cls.tmp = tempfile.TemporaryDirectory()
        server = pgserver.get_server(Path(cls.tmp.name)/'pg')
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.addClassCleanup(server._cleanup)
        cls.binding = patch.object(meter, '_db', db)
        cls.binding.start()
        cls.addClassCleanup(cls.binding.stop)
        with db() as (_, cur):
            cur.execute("""CREATE TABLE app_settings(key text PRIMARY KEY,value text,updated_at timestamp);
                CREATE TABLE llm_usage(id bigserial PRIMARY KEY,created_at timestamp DEFAULT now(),
                feature varchar(60), ticker varchar(20), provider varchar(20), model varchar(60),
                input_tokens int DEFAULT 0, output_tokens int DEFAULT 0, cost_usd numeric(10,4),
                attempt int DEFAULT 1, detail jsonb DEFAULT '{}')""")
        # Exercise actual routes without importing production startup code.
        src = ast.parse(Path('app_v3.py').read_text())
        names = {'record_llm_usage','llm_usage_summary','llm_budget','set_monthly_budget','budget_status'}
        funcs = [n for n in src.body if isinstance(n,ast.FunctionDef) and n.name in names]
        app = Flask('test-cost')
        app.testing = True
        scope = dict(app=app, get_db=db, request=request, jsonify=jsonify, json=json, CHARLIE_PASSWORD='fixture',
                     cost_control=meter, BUDGET_KEY=meter.KEY, LLM_PRICES=model_registry.PRICES,
                     model_registry=model_registry,llm_call_safety=llm_call_safety)
        exec(compile(ast.Module(body=funcs,type_ignores=[]),'fixture','exec'),scope)
        cls.client = app.test_client()
        cls.record = staticmethod(scope['record_llm_usage'])

    def setUp(self):
        with db() as (_,cur):
            cur.execute('DELETE FROM app_settings; DELETE FROM llm_usage')

    def post(self, data):
        return self.client.post('/api/usage/budget',json=data,headers={'Authorization':'Bearer fixture'})

    def test_intelligence_new_cohort_privacy_and_cost(self):
        import lab_costs
        payload = ['secret system',[{'role':'user','content':[
            {'type':'text','text':'licensed text','cache_control':{'type':'ephemeral'}},
            {'type':'text','text':'variable'}]}]]
        trace = lab_costs.trace('a',MODEL,payload,True)
        self.assertNotIn('secret',json.dumps(trace))
        self.assertNotEqual(trace['prefix'],lab_costs.trace('b',MODEL,payload,True)['prefix'])
        self.assertNotEqual(trace['prefix'],lab_costs.trace('a','other',payload,True)['prefix'])
        # Temporary experiment table exists only on this disposable connection.
        with db() as (_,cur):
            cur.execute("""CREATE TEMP TABLE summary_lab_experiments
                (id text,status text,state jsonb,created_at timestamp default now());
                INSERT INTO summary_lab_experiments(id,status,state) VALUES
                ('a','complete','{"reviewStatus":"ready_for_review","integrity":{"decisions":[]}}'),
                ('b','failed','{}'),('c','needs_review','{}')""")
            for job,age,cost in [('a',500,1),('a',100,2),('a',10,3),('b',0,4),('c',0,5)]:
                meta = dict(experiment=job,labTrace=lab_costs.trace(job,MODEL,payload,True),
                            step='check: secret',usage=dict(cache_read_input_tokens=12))
                cur.execute("""INSERT INTO llm_usage(feature,model,cost_usd,detail,created_at)
                    VALUES ('summary_lab',%s,%s,%s,now()-%s*interval '1 second')""",
                    (MODEL,cost,json.dumps(meta),age))
            r=lab_costs.report(cur,7)
            self.assertEqual(r['cohort']['notReadyCost'],9)
            self.assertEqual((r['cohort']['ready'],r['cohort']['perReady']),(1,15))
            self.assertEqual((r['total']['near'],r['total']['repeats'],r['total']['reads']),(1,2,60))
            self.assertNotIn('secret',json.dumps(r))
            self.assertNotIn(trace['prefix'],json.dumps(r))
            cur.execute("UPDATE llm_usage SET cost_usd=NULL WHERE cost_usd=4")
            self.assertIsNone(lab_costs.report(cur,7)['cohort']['perReady'])

    def test_lab_cache_cost_uses_write_premium(self):
        for reads, writes, expected in [(0,1000,-.00125),(1000,0,.0045)]:
            with meter.charge('summary_lab','anthropic',MODEL,['fixture',[]],10,
                              experiment='job'+str(reads),lab_section=True) as finish:
                finish(dict(model=MODEL, usage=dict(input_tokens=10,output_tokens=2,
                    cache_read_input_tokens=reads,cache_creation_input_tokens=writes)))
            rows = self.client.get('/api/usage').json['labJobs']
            self.assertEqual(next(r['cacheDelta'] for r in rows if r['id']=='job'+str(reads)),expected)

    def test_intelligence_reservation(self):
        with meter.charge('summary_lab','anthropic',MODEL,['private',[]],10,
                          experiment='sample',lab_section=True) as finish:
            finish(dict(model=MODEL,usage=dict(input_tokens=42,output_tokens=2)))
        result = self.client.get('/api/usage').json
        self.assertEqual(result['labIntelligence']['total']['measured'],1)
        self.assertEqual(result['labIntelligence']['total']['split'],1)
        self.assertGreater(result['labIntelligence']['total']['outputCost'],0)
        self.assertNotIn('private',json.dumps(result))
        self.assertIsNone(result['labIntelligence']['cohort']['perReady'])
        self.assertFalse(result['budget']['capped'])

    def test_job_rollup_and_read_only_activity(self):
        with db() as (_, cur):
            cur.execute("""INSERT INTO llm_usage(feature,cost_usd,detail,created_at) VALUES
                ('summary_lab',6,'{"experiment":"abc","usage":{"cache_read_input_tokens":4000}}',now()),
                ('summary_lab',NULL,'{"experiment":"abc","outcome":"unknown"}',now()),
                ('other',7,'{}',now()-interval '2 days'),
                ('summary_lab',1,'{"experiment":"abc"}',now()-interval '10 days')""")
        data = self.client.get('/api/usage?days=7').json
        self.assertEqual(data['activity'], dict(recent=6,daily=1))
        job, = data['labJobs']
        self.assertEqual((job['id'],job['calls'],job['reads'],job['cost'],job['unresolved']),('abc',2,4000,6,1))
        self.assertFalse(data['budget']['capped'])

    def test_trends(self):
        import usage_trends
        with db() as (_, cur):
            cur.execute("""CREATE TEMP TABLE summary_lab_experiments
                (id text, version text, output_mode text, state jsonb, status text, created_at timestamptz)""")
            def note(i, age, cost, chars=1000, status='complete', model=MODEL):
                state = dict(totalParts=1, sourceCharacters=chars, integrity={}, reviewStatus='ready_for_review',
                             sections={'body':'private sentence'})
                cur.execute("""INSERT INTO summary_lab_experiments VALUES
                    (%s,'v7','english',%s,%s,now()-%s*interval '1 day')""",
                    (str(i),json.dumps(state),status,age))
                detail = dict(experiment=str(i), pricingStatus='estimated',labTrace=dict(version=1,section=True))
                cur.execute("""INSERT INTO llm_usage(feature,provider,model,cost_usd,detail,created_at)
                    VALUES ('summary_lab','anthropic',%s,%s,%s,now()-%s*interval '1 day')""",
                    (model,cost,json.dumps(detail),age))
            for i in range(3):
                note(i, 10, 4)
                note(i+3, 2, 3)
            note(6, 1, 90, 2000)
            note(7, 1, 5, status='needs_review')
            note(8, 1, 6, model='claude-sonnet-5-5')
            note(9, 98, 99)
            report = lambda: usage_trends.lab(cur,7,model_registry.PRICES)
            r = report()
            self.assertEqual((r['actual'],r['expected'],r['difference']), (9,12,3))
            self.assertEqual((r['ready'],r['prior'],r['matched'],r['baseline']), (5,3,3,3))
            self.assertNotIn('private',json.dumps(r))
            trend = usage_trends.spending(cur,7,model_registry.PRICES)
            self.assertEqual(trend['claude']['delta'],98)
            cur.execute("UPDATE llm_usage SET cost_usd=5 WHERE cost_usd=3")
            self.assertEqual(report()['difference'],-3)
            cur.execute("UPDATE llm_usage SET cost_usd=NULL WHERE detail->>'experiment'='3'")
            self.assertIsNone(report()['difference'])
            self.assertEqual(report()['excluded'],1)
            self.assertIsNone(usage_trends.spending(cur,7,model_registry.PRICES)['all']['delta'])
            cur.execute("UPDATE llm_usage SET created_at=now() WHERE detail->>'experiment'='1'")
            self.assertEqual(report()['matched'],0)

    def test_empty_trends(self):
        data = self.client.get('/api/usage?days=7').json
        self.assertIsNone(data['spendingTrend']['lab']['delta'])
        self.assertIsNone(data['noteTrend']['difference'])
        self.assertFalse(data['budget']['capped'])

    def test_lab_submission_race(self):
        import summary_lab
        import uuid
        app = Flask('test-submission')
        app.register_blueprint(summary_lab.create_blueprint(db))
        with db() as (_,cur):
            cur.execute("""CREATE TABLE meeting_summaries(id text, title text,raw_notes text,brief text,
                summary text,questions text,assessment text,meeting_summary text,meeting_notes text,korean_takeaways text);
                INSERT INTO meeting_summaries(id,title,raw_notes) VALUES ('sample','Fixture','Sample source')""")
        def submit(payload):
            with app.test_client() as client:
                return client.post('/api/summary-lab',json=payload)
        with patch('provider_credentials.get',return_value='fixture'), patch.object(summary_lab,'threading') as threads:
            for source in [dict(source='Sample source'),dict(summaryId='sample')]:
                payload = dict(source,requestId=str(uuid.uuid4()))
                with ThreadPoolExecutor(4) as pool:
                    results=list(pool.map(submit,[payload]*6))
                self.assertTrue(all(r.status_code in (200,202) and r.json['id']==payload['requestId'] for r in results))
                self.assertEqual(submit(dict(payload,focus='changed')).status_code,409)
                self.assertEqual(submit(dict(payload,requestId=str(uuid.uuid4()))).status_code,202)
            self.assertEqual(threads.Thread.return_value.start.call_count,4)

    def test_routes(self):
        self.assertEqual(self.client.post('/api/usage/budget',json={'cap':1}).status_code,403)
        self.assertEqual(self.post({'cap':10.25}).json['cap'],10.25)
        for data in ({},{'cap':-1},{'cap':'NaN'},{'cap':False}):
            self.assertEqual(self.post(data).status_code,400)
        self.assertEqual(meter.status()['cap'],10.25)
        self.assertEqual(self.post({'cap':0}).json['capped'],False)

    def test_concurrent_admission_and_unknown_hold(self):
        bound = meter.estimate(MODEL, [], 1000)
        cap = float(bound.quantize(meter.Decimal('.01'),rounding=meter.ROUND_CEILING))
        self.post({'cap':cap})
        def run(_):
            try:
                with meter.charge('lab','anthropic',MODEL,[],1000):
                    raise TimeoutError()
            except TimeoutError:
                return 1
            except meter.Blocked:
                return 0
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(sum(pool.map(run,range(16))),1)
        status = meter.status()
        self.assertEqual(status['holds'],1)
        self.assertEqual(status['held'],float(bound))
        report=self.client.get('/api/usage?days=90').json
        self.assertEqual(report['unknownOutcomes'],1,report)
        self.assertEqual(report['calls'],1)

    def test_relabel_settle_once_and_rollover(self):
        result=dict(model=MODEL,provider='anthropic',usage=dict(input_tokens=200, output_tokens=40,
                    cache_read_input_tokens=100, cache_creation_input_tokens=500))
        wrapped=meter.adapter('anthropic')(lambda **kw:result)
        r=wrapped(model=MODEL,messages=['private'],max_tokens=1000)
        self.record('summary_lab',r,attempt=2,detail={'step':'source'})
        self.record('summary_lab',r,attempt=2,detail={'step':'source'})
        data=self.client.get('/api/usage?days=90').json
        self.assertEqual(data['calls'],1,data)
        self.assertEqual(data['byStage'][0]['step'],'source')
        self.assertEqual(data['byProvider'][0]['provider'],'anthropic')
        self.assertEqual(data['cacheReads'],100)
        self.assertEqual(data['cacheWrites'],500)
        self.assertEqual(data['retryCost'],data['total'])
        self.assertGreater(data['total'],0)
        self.assertEqual(data['budget']['holds'],0)
        with db() as (_,cur):
            cur.execute("UPDATE llm_usage SET created_at=now()-interval '1 month' RETURNING detail")
            self.assertNotIn('private',str(cur.fetchone()))
        self.assertEqual(meter.status()['spent'],0)

    def test_unpriced_block_and_rejection(self):
        self.post({'cap':10})
        fn=Mock()
        with self.assertRaises(meter.Blocked):
            meter.image(fn,model='unknown')
        fn.assert_not_called()
        error=ValueError()
        error.status_code=429
        with self.assertRaises(ValueError):
            with meter.charge('lab','anthropic',MODEL,[],20):
                raise error
        self.assertEqual(meter.status()['holds'],0)

    def test_stream(self):
        msg=SimpleNamespace(usage=SimpleNamespace(input_tokens=100, output_tokens=10),model=MODEL)
        @contextmanager
        def stream(**kw):
            yield SimpleNamespace(get_final_message=lambda:msg)
        client=SimpleNamespace(messages=SimpleNamespace(stream=stream))
        with meter.stream('summary_lab',client,model=MODEL,messages=[],max_tokens=50,attempt=2) as s:
            self.assertIs(s.get_final_message(),msg)
        self.assertGreater(self.client.get('/api/usage').json['retryCost'],0)

    def test_split_events_and_interruption(self):
        payload=dict(model=MODEL,max_tokens=64000)
        start=dict(type='message_start',message=dict(model=MODEL,usage=dict(input_tokens=50,output_tokens=1)))
        delta=dict(type='message_delta',usage=dict(output_tokens=200))
        for events in [[start,delta,dict(type='message_stop')],[start]]:
            reader=meter.ProxyUsage(payload)
            for event in events:
                for byte in ('data: '+json.dumps(event)+'\r\n\r\n').encode():
                    reader.feed(bytes([byte]))
            reader.close()
            reader.close()
        report=self.client.get('/api/usage').json
        self.assertEqual(report['calls'],2)
        self.assertEqual(report['outputTokens'],200)
        self.assertEqual(report['budget']['holds'],1)
        self.assertEqual(report['unknownOutcomes'],1)

    def test_audio_and_image(self):
        meta=SimpleNamespace(prompt_token_count=100,candidates_token_count=50,thoughts_token_count=5)
        client=Mock()
        client.models.generate_content.return_value=SimpleNamespace(usage_metadata=meta)
        _, receipt=meter.audio(client,'transcription',None,'example',None,1,'audio')
        self.record('transcription',receipt)
        meter.image(lambda **kw:'image',model='unknown')
        report=self.client.get('/api/usage').json
        self.assertEqual(report['calls'],2)
        self.assertEqual(report['outputTokens'],55)
        self.assertEqual(report['unpricedCalls'],1)
