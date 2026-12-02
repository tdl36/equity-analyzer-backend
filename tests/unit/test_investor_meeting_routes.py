import copy
import json
import unittest
from contextlib import contextmanager
from unittest.mock import Mock,patch
from flask import Flask,Blueprint
import investor_meeting_note as n
import consolidated_notes as c
from thesis_imports import digest,row_hash

class Routes(unittest.TestCase):
 def setUp(self):
  self.context=None;self.runs={};self.source='Question: Why now? Answer: Savings will be reinvested.'
  self.live={'ticker':'TEST','company':'Test','updated_at':'2026-10-01','analysis':{'thesis':{'summary':'Approved saved thesis'},'conclusion':'Maintain view'}}
  pid,_=c.identity('s',self.source);self.parent={'id':pid,'status':'needs_review','state':{'sections':{'qa_concise':'unchanged','meeting_assessment':'unchanged'}}};owner=self
  class Cur:
   def execute(self,sql,params=()):
    self.sql=sql;self.params=params
    if 'INSERT INTO investor_meeting_context' in sql:owner.context=json.loads(params[1])
    if 'INSERT INTO summary_lab_experiments' in sql:owner.runs[params[0]]={'id':params[0],'status':'queued','state':json.loads(params[7]),'output_mode':params[9]}
   def fetchone(self):
    if 'FROM meeting_summaries' in self.sql:return {'id':'s','title':'Synthetic','raw_notes':owner.source}
    if 'FROM portfolio_analyses' in self.sql:return copy.deepcopy(owner.live)
    if 'FROM investor_meeting_context' in self.sql:return {'value':owner.context} if owner.context else None
    if 'FROM summary_lab_experiments' in self.sql:return owner.parent if self.params[0]==owner.parent['id'] else owner.runs.get(self.params[0])
   def fetchall(self):return list(owner.runs.values())
  @contextmanager
  def db(commit=False):yield None,Cur()
  app=Flask(__name__);bp=Blueprint('note',__name__);n.register(bp,db,lambda:None,Mock(),'v','model',Mock(get=Mock(return_value='fake')));app.register_blueprint(bp);self.client=app.test_client()
  self.patcher=patch('threading.Thread');self.worker=self.patcher.start();self.addCleanup(self.patcher.stop)
  self.body={'ticker':'TEST','asOf':'2026-10-26','estimates':'EPS 10 in 2027','conclusion':'Cautiously positive','confirmed':True,'useThesis':True,'thesisHash':row_hash(self.live)}
 def save(self):return self.client.post('/api/summary-lab/investor-context/s',json=self.body)
 def generate(self):return self.client.post('/api/summary-lab/investor-note/s',json={'contextHash':digest(self.context)})
 def test_get_never_generates(self):
  self.assertEqual(self.client.get('/api/summary-lab/investor-note/s').status_code,200);self.worker.assert_not_called()
 def test_thesis_is_server_loaded_and_frozen(self):
  self.body['thesis']={'summary':'Untrusted injected draft'};r=self.save();self.assertEqual(r.status_code,200)
  self.assertEqual(self.context['thesis']['thesis']['summary'],'Approved saved thesis')
  self.generate();self.live['analysis']['thesis']['summary']='Changed later'
  self.assertEqual(next(iter(self.runs.values()))['state']['investorContext']['thesis']['thesis']['summary'],'Approved saved thesis')
 def test_unconfirmed_context_rejected(self):
  self.body['confirmed']=False;self.assertEqual(self.save().status_code,400);self.assertIsNone(self.context)
 def test_changed_thesis_requires_review(self):
  self.body['thesisHash']='old';self.assertEqual(self.save().status_code,409);self.assertIsNone(self.context)
 def test_same_context_save_and_generate_are_idempotent(self):
  self.save();old=copy.deepcopy(self.context);self.body['previousHash']=digest(old);self.save();self.assertEqual(old,self.context)
  self.assertEqual(self.generate().status_code,202);self.assertEqual(self.generate().status_code,200);self.worker.assert_called_once()
 def test_stale_context_save_rejected(self):
  self.save();self.body['estimates']='Changed';self.assertEqual(self.save().status_code,409)
 def test_companions_not_mutated(self):
  before=copy.deepcopy(self.parent);self.save();self.generate();self.assertEqual(before,self.parent)
 def test_ambiguous_existing_run_not_restarted(self):
  self.save();self.generate();next(iter(self.runs.values()))['status']='failed';self.generate();self.worker.assert_called_once()
 def test_incomplete_preview_blocks_paid_call(self):
  self.save();self.parent['status']='failed';self.assertEqual(self.generate().status_code,409);self.worker.assert_not_called()
if __name__=='__main__':unittest.main()
