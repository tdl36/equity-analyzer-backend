"""Offline safety/coverage tests; no provider, network, or application database."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
import meeting_terminology as t
import meeting_api as a
import consolidated_notes as c
import controlled_meeting as w
import subscription_agent as agent
from test_consolidated_notes import SOURCE,responses

class TerminologyTests(unittest.TestCase):
 def test_context_correction_preserves_original_and_allows_replay(self):
  source='The speaker discussed Kitruda uptake.';state={'meetingEdition':'meetings-v2'}
  ask=Mock(return_value=json.dumps({'corrections':[{'original':'Kitruda','replacement':'Keytruda','anchor':source,'reason':'Unambiguous phonetic reading in context','confidence':'high'}],'unresolved':['Person name unclear']}))
  t.prepare(source,state,ask,lambda s:None);t.prepare(source,state,ask,lambda s:None)
  self.assertEqual(ask.call_count,1);self.assertIn('Keytruda',state['terminologyReadingSource']);self.assertIn('Kitruda',source)
  self.assertFalse(state['terminologyReview']['audioVerified'])
 def test_numbers_uncertain_names_and_negations_remain_unapplied(self):
  source='Margin not 15. Name unclear.'
  result={'corrections':[{'original':'not 15','replacement':'15','anchor':source,'reason':'guess','confidence':'high'},{'original':'Name','replacement':'Smith','anchor':source,'reason':'guess','confidence':'uncertain'}],'unresolved':[]}
  self.assertEqual(t.validate(source,result)['corrections'],[])
 def test_unbound_correction_fails_closed(self):
  with self.assertRaises(ValueError):t.validate('original',{'corrections':[dict(original='a',replacement='b',anchor='elsewhere',reason='guess',confidence='high')],'unresolved':[]})

class RoutingTests(unittest.TestCase):
 def test_all_views_route_privately_without_deleting_an_answer(self):
  entries=[dict(id=k,question='question '+k,concise='short '+k,detailed='full '+k,working='notes '+k) for k in ['Q1','Q2','Q3']]
  state={'sections':{},'qaEntries':copy.deepcopy(entries),'inventory':{'exchanges':[{'id':'Q1','visibility':'public'},{'id':'Q2','visibility':'private'},{'id':'Q3'}]}}
  c.route_private_qa(state)
  for key in ['qa_concise','qa_detailed','qa_working']:
   self.assertIn('Q1',state['sections'][key]);self.assertNotIn('Q2',state['sections'][key]);self.assertNotIn('Q3',state['sections'][key])
  for e in entries[1:]:
   for view in ['concise','detailed','working']:self.assertIn(e[view],state['sections']['qa_private'])
  self.assertEqual(state['qaEntries'],entries)
 def test_missing_exchange_blocks_routing(self):
  with self.assertRaises(ValueError):c.route_private_qa({'inventory':{'exchanges':[{'id':'Q1'}]},'qaEntries':[]})
 def test_batched_supporting_preserves_required_views(self):
  data=responses();data[1]['corrected_inventory']['exchanges'][0]['visibility']='public'
  combined={k:v for x in data[2:5] for k,v in x['sections'].items() if k in w.KEYS}
  review={'issues':[], 'exchange_updates':data[1]['corrected_inventory']['exchanges'],'exchange_additions':[],'fact_updates':data[1]['corrected_inventory']['facts'],'fact_additions':[],'source_issues':[],'broker_names':[]}
  calls=[data[0],review,{'sections':combined,'fact_coverage':{}},data[5],data[6]]
  state={'meetingEdition':'meetings-v2'};ask=Mock(side_effect=[json.dumps(x) for x in calls])
  c.generate(SOURCE,state,ask,lambda s:None,packets=w.PACKETS)
  self.assertEqual(ask.call_count,5);self.assertIn('meeting_assessment',state['sections']);self.assertEqual(len(state['qaEntries']),len(data[5]['exchanges']))
  self.assertIn('rough-edged',ask.call_args_list[2].args[1])

class BudgetTests(unittest.TestCase):
 def test_no_submission_when_cap_is_too_small_or_usage_unknown(self):
  state={'apiBudget':{'maxUsd':.01}}
  with self.assertRaises(ValueError):a.reserve(state,'claude-opus-4-6','s','p',40000)
  with self.assertRaises(ValueError):a.reserve({'apiBudget':{'maxUsd':100},'callUsage':[{'costUsd':None}]},'claude-opus-4-6','s','p',10)
 def test_quote_bound_to_source_and_pricing_and_reservation(self):
  x=a.quote('first','claude-opus-4-6');self.assertNotEqual(x['quoteId'],a.quote('second','claude-opus-4-6')['quoteId'])
  state={'apiBudget':{'maxUsd':100},'callUsage':[{'costUsd':1}]};a.reserve(state,'claude-opus-4-6','system','prompt',100)
  self.assertEqual(state['apiBudgetStatus']['spentUsd'],1)

class SlotsTests(unittest.TestCase):
 def test_two_slots_have_distinct_persistent_owners(self):
  class Thread:
   def __init__(self,target,**kw):self.target=target
   def start(self):self.target()
  with tempfile.TemporaryDirectory() as tmp,patch.object(agent,'ROOT',Path(tmp)),patch.object(agent.threading,'Thread',Thread),patch.object(agent.requests,'post') as post:
   post.return_value.json.return_value={'job':None};agent.poll('base',{})
   owners=[x.kwargs['json']['agentId'] for x in post.call_args_list]
   self.assertEqual(len(owners),2);self.assertNotEqual(*owners)
   agent.poll('base',{});self.assertEqual(owners,[x.kwargs['json']['agentId'] for x in post.call_args_list[2:]])

class AudioApprovalTests(unittest.TestCase):
 def test_cloud_quote_and_guard_bound_calls_and_freeze_model(self):
  import meeting_audio as audio
  model='gemini-3.5-flash-lite';q=audio.estimate(5078,81000000,model)
  self.assertEqual(q['maxCalls'],6);self.assertGreater(q['maximumUsd'],0)
  job={'meetingAudioApproval':q}
  for _ in range(6):audio.guard(job,model)
  with self.assertRaises(ValueError):audio.guard(job,model)
  with self.assertRaises(ValueError):audio.guard({'meetingAudioApproval':q},'another-model')
 def test_unknown_duration_never_approved(self):
  import meeting_audio as audio
  for n in [0,-1,float('nan'),float('inf'),21601]:
   with self.assertRaises(ValueError):audio.estimate(n,100,'gemini-3.5-flash-lite')

class ApiRouteTests(unittest.TestCase):
 def setup_route(self,pending):
  from contextlib import contextmanager
  from flask import Flask,Blueprint
  statements=[];stored=set()
  class Cursor:
   def execute(self,sql,args):
    self.sql=sql;self.args=args;statements.append((sql,args))
    if 'INSERT INTO summary_lab_experiments' in sql:stored.add(args[0])
   def fetchone(self):
    if 'FROM meeting_summaries' in self.sql:return {'title':'Meeting','raw_notes':'Complete frozen source'}
    if 'SELECT id FROM summary_lab_experiments' in self.sql:return {'id':self.args[0]} if self.args[0] in stored else None
   def fetchall(self):return pending
  @contextmanager
  def db(commit=False):yield None,Cursor()
  app=Flask(__name__);bp=Blueprint('api_test',__name__);dispatch=Mock()
  a.register(bp,db,lambda:None,'version','claude-opus-4-6',lambda:'test-only-key',dispatch);app.register_blueprint(bp)
  client=app.test_client();url='/api/meetings/parent/api';q=client.get(url).json
  body={'quoteId':q['quoteId'],'requestId':'00000000-0000-4000-8000-000000000001','maxUsd':100,'approvePaidApi':True}
  return client,url,body,dispatch,statements
 def test_cost_approval_and_idempotent_separate_version(self):
  client,url,body,dispatch,sql=self.setup_route([])
  self.assertEqual(client.post(url,json={**body,'approvePaidApi':False}).status_code,400);dispatch.assert_not_called()
  first=client.post(url,json=body);self.assertEqual(first.status_code,202)
  again=client.post(url,json=body);self.assertTrue(again.json['reused']);dispatch.assert_called_once()
  self.assertFalse(any('UPDATE meeting_summaries' in x for x,_ in sql))
 def test_active_and_ambiguous_work_never_spends_or_cancels_queued_work(self):
  for pending in [[{'id':'q','status':'queued','state':{}},{'id':'r','status':'running','state':{}}],[{'id':'f','status':'failed','state':{'calls':{'s':{'status':'submitted'}}}}]]:
   client,url,body,dispatch,sql=self.setup_route(pending)
   self.assertEqual(client.post(url,json={**body,'replaceQueued':True}).status_code,409);dispatch.assert_not_called()
   self.assertFalse(any(x.startswith('UPDATE ') for x,_ in sql))
 def test_queued_replacement_requires_explicit_choice(self):
  client,url,body,dispatch,sql=self.setup_route([{'id':'q','status':'queued','state':{}}])
  self.assertEqual(client.post(url,json=body).status_code,409);dispatch.assert_not_called()
  self.assertEqual(client.post(url,json={**body,'replaceQueued':True}).status_code,202);dispatch.assert_called_once()

class CloudAudioRouteTests(unittest.TestCase):
 def test_prepare_costs_nothing_and_duplicate_start_is_idempotent(self):
  import io
  from contextlib import contextmanager
  from flask import Flask
  import meeting_audio as audio
  rows={}
  class Cursor:
   def execute(self,sql,args=()):
    self.sql=sql;self.args=args
    if sql.startswith('INSERT INTO meeting_audio_uploads'):
     rows[args[0]]={'id':args[0],'filename':args[1],'file_hash':args[2],'quote':json.loads(args[3]),'status':'prepared'}
    if sql.startswith("UPDATE meeting_audio_uploads SET status='running'"):rows[args[0]]['status']='running'
   def fetchone(self):return rows.get(self.args[0])
  @contextmanager
  def db(commit=False):yield None,Cursor()
  with tempfile.TemporaryDirectory() as tmp,patch.object(audio,'ROOT',Path(tmp)),patch.object(audio.threading,'Thread') as thread:
   app=Flask(__name__);transcribe=Mock();audio.register(app,db,{},transcribe,lambda path:120,lambda:'test-only-key');client=app.test_client()
   r=client.post('/api/meetings/audio/prepare',data={'file':(io.BytesIO(b'fake audio'),'meeting.m4a')});self.assertEqual(r.status_code,200)
   q=r.json;transcribe.assert_not_called();thread.assert_not_called();url='/api/meetings/audio/'+q['id']
   self.assertEqual(client.post(url,json={'maximumUsd':q['maximumUsd']}).status_code,400)
   self.assertEqual(client.post(url,json={'maximumUsd':q['maximumUsd'],'approvePaidTranscription':True}).status_code,202)
   again=client.post(url,json={'maximumUsd':q['maximumUsd'],'approvePaidTranscription':True});self.assertTrue(again.json['reused']);thread.assert_called_once();transcribe.assert_not_called()

class InventoryDeltaTests(unittest.TestCase):
 def test_adds_followup_without_rewriting_or_deleting_prior_questions(self):
  inv={'exchanges':[{'id':'Q1','question_anchor':'first'},{'id':'Q3','question_anchor':'third'}],'facts':[{'id':'F1','text':'original'}]}
  delta={'exchange_updates':[],'exchange_additions':[{'id':'Q2','question_anchor':'second','afterId':'Q1'}],'fact_updates':[],'fact_additions':[],'source_issues':[],'broker_names':[]}
  out=c.apply_inventory_review(inv,delta);self.assertEqual([x['id'] for x in out['exchanges']],['Q1','Q2','Q3']);self.assertEqual(len(inv['exchanges']),2)
  delta['exchange_updates']=[{'id':'Q1','question_anchor':'different'}]
  with self.assertRaises(ValueError):c.apply_inventory_review(inv,delta)
