import copy,json,unittest
from contextlib import contextmanager
from flask import Flask,Blueprint
import subscription_queue as q
import controlled_meeting

class QueueTests(unittest.TestCase):
 def row(self):
  state=controlled_meeting.initial_state('hash');state.update(generationProvider=q.PROVIDER,subscriptionLease={'token':'owner'},reviewImport={'parentSummaryId':'parent'})
  return {'id':'job','source_hash':'hash','state':state,'status':'running'}
 def test_ownership_and_identity_required(self):
  for field,value in [('sourceHash','wrong'),('generationProvider','paid'),('workflowProfile','wrong')]:
   row=self.row();state=copy.deepcopy(row['state']);state[field]=value
   with self.assertRaises(ValueError):q.checked_state(row,{'token':'owner','state':state})
  with self.assertRaises(ValueError):q.checked_state(self.row(),{'token':'other','state':self.row()['state']})
 def test_cannot_auto_accept_or_fabricate_completion(self):
  row=self.row()
  for status in ['complete','needs_review']:
   with self.assertRaises(ValueError):q.checked_state(row,{'token':'owner','state':row['state'],'status':status})
  state=copy.deepcopy(row['state']);state['investorComplete']=True
  out,status=q.checked_state(row,{'token':'owner','state':state,'status':'needs_review'})
  self.assertEqual(status,'needs_review');self.assertEqual(out['reviewImport'],row['state']['reviewImport'])
 def test_simple_partial_checkpoint_preserves_frozen_mode(self):
  row=self.row();row['state']['generationMode']='simple-draft-v1'
  state=copy.deepcopy(row['state']);state['sections']={'qa_detailed':'Available Q&A'}
  out,status=q.checked_state(row,{'token':'owner','state':state,'status':'needs_review'})
  self.assertEqual(status,'needs_review');self.assertFalse(out.get('investorComplete'))
  state['generationMode']=None
  with self.assertRaises(ValueError):q.checked_state(row,{'token':'owner','state':state,'status':'needs_review'})
 def test_terminal_ack_replay_idempotent(self):
  row=self.row();row['state']['investorComplete']=True;row['status']='needs_review'
  self.assertEqual(q.checked_state(row,{'token':'owner','state':row['state'],'status':'needs_review'})[1],'needs_review')
  with self.assertRaises(ValueError):q.checked_state(row,{'token':'owner','state':row['state'],'status':'running'})
 def test_enqueue_is_idempotent_and_preserves_original(self):
  statements=[];inserted=set()
  class Cursor:
   def execute(self,sql,args):
    self.sql,self.args=sql,args;statements.append(sql)
    if 'INSERT INTO summary_lab_experiments' in sql:inserted.add(args[0])
   def fetchone(self):
    if 'FROM meeting_summaries' in self.sql:return {'title':'Synthetic','raw_notes':'Saved original meeting.'}
    if 'SELECT id FROM summary_lab_experiments' in self.sql:return {'id':self.args[0]} if self.args[0] in inserted else None
  @contextmanager
  def db(commit=False):yield None,Cursor()
  app=Flask(__name__);bp=Blueprint('q',__name__);q.register(bp,db,lambda:None,'version');app.register_blueprint(bp);client=app.test_client()
  first=client.post('/api/summary-lab/subscription/parent');second=client.post('/api/summary-lab/subscription/parent')
  self.assertEqual(first.status_code,202);self.assertTrue(second.json['reused']);self.assertEqual(first.json['id'],second.json['id'])
  self.assertEqual(sum('INSERT INTO meeting_summaries' in x for x in statements),1)
  self.assertFalse(any('UPDATE meeting_summaries' in x for x in statements))
  self.assertEqual(client.post('/api/summary-lab/subscription-agent/claim').status_code,403)
  self.assertEqual(client.post('/api/summary-lab/subscription-agent/job/checkpoint').status_code,403)
 def test_claim_recovers_same_owner_without_new_lease(self):
  row=self.row();row['state']['subscriptionLease']['agentId']='mac-identity-123456';queries=[]
  class Cursor:
   def execute(self,sql,args):queries.append(sql)
   def fetchone(self):return row
  @contextmanager
  def db(commit=False):yield None,Cursor()
  app=Flask(__name__);bp=Blueprint('recover',__name__);q.register(bp,db,lambda:None,'version');app.register_blueprint(bp)
  reply=app.test_client().post('/api/summary-lab/subscription-agent/claim',headers={'Authorization':'ApiKey test'},json={'agentId':'mac-identity-123456'})
  self.assertEqual(reply.status_code,200);self.assertEqual(reply.json['job']['state']['subscriptionLease']['token'],'owner')
  self.assertFalse(any(x.lstrip().startswith('UPDATE ') for x in queries))
 def test_explicit_resume_keeps_owner_and_rejects_uncertain_calls(self):
  row=self.row();row['status']='failed';queries=[]
  class Cursor:
   def execute(self,sql,args):queries.append(sql)
   def fetchone(self):return row
  @contextmanager
  def db(commit=False):yield None,Cursor()
  app=Flask(__name__);bp=Blueprint('resume',__name__);q.register(bp,db,lambda:None,'v');app.register_blueprint(bp)
  client=app.test_client();url='/api/summary-lab/subscription-agent/job/resume';headers={'Authorization':'ApiKey test'}
  self.assertEqual(client.post(url,json={'token':'owner'}).status_code,403)
  self.assertEqual(client.post(url,headers=headers,json={'token':'wrong'}).status_code,409)
  row['state']['calls']={'uncertain':{'status':'submitted'}}
  self.assertEqual(client.post(url,headers=headers,json={'token':'owner'}).status_code,409)
  self.assertFalse(any(x.startswith('UPDATE') for x in queries))
  row['state']['calls']={'received':{'status':'received'}}
  self.assertEqual(client.post(url,headers=headers,json={'token':'owner'}).status_code,200)
  self.assertEqual(row['state']['subscriptionLease']['token'],'owner')
