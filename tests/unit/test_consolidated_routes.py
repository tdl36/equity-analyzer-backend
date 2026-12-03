import json
import unittest
from contextlib import contextmanager
from unittest.mock import patch
from flask import Flask
import consolidated_notes as c
import summary_lab

class RouteTests(unittest.TestCase):
 def setUp(self):
  self.parent={'title':'Synthetic','raw_notes':'Question: What changed? Answer: Higher costs.'};self.rows={};self.inserts=[];self.rendered=[];self.exports=[];owner=self
  class Cur:
   def execute(self,sql,params=None):
    self.sql=sql;self.params=params
    if 'INSERT INTO summary_lab_experiments' in sql:
     owner.inserts.append(params);owner.rows[params[0]]={'id':params[0],'source':params[2],'state':json.loads(params[7]),'status':'queued','output_mode':params[9]}
    if 'INSERT INTO icloud_export_tasks' in sql:owner.exports.append(params)
   def fetchone(self):
    if 'UPDATE summary_lab_experiments SET cancel_requested=FALSE' in self.sql:return owner.rows.get(self.params[0])
    if 'FROM meeting_summaries' in self.sql:return owner.parent
    if 'FROM summary_lab_experiments' in self.sql:return owner.rows.get(self.params[0])
    return None
   def fetchall(self):return []
  @contextmanager
  def db(commit=False):yield None,Cur()
  def render(row,sections=None):owner.rendered.append((row,sections));return b'fake-docx'
  app=Flask(__name__);app.register_blueprint(summary_lab.create_blueprint(db,render,lambda t,n:t));self.client=app.test_client();self.path='/api/summary-lab/consolidated/s1'
  self.key=patch('summary_lab.provider_credentials.get',return_value='synthetic');self.key.start();self.addCleanup(self.key.stop)
  self.thread=patch('summary_lab.threading.Thread');self.worker=self.thread.start();self.addCleanup(self.thread.stop)
 def test_get_never_spends_and_posts_are_idempotent(self):
  self.assertIsNone(self.client.get(self.path).json['experiment']);self.worker.assert_not_called()
  first=self.client.post(self.path,json={});second=self.client.post(self.path,json={})
  self.assertEqual(first.status_code,202);self.assertEqual(second.status_code,200);self.assertEqual(len(self.inserts),1);self.worker.assert_called_once()
  self.assertEqual(first.json['experiment']['id'],second.json['experiment']['id'])
  self.assertIn('Higher costs',self.parent['raw_notes'])
 def test_failed_run_cannot_be_repeated_by_post_or_retry(self):
  ident=self.client.post(self.path,json={}).json['experiment']['id'];self.rows[ident]['status']='failed'
  self.client.post(self.path,json={});self.assertEqual(self.worker.call_count,1)
  self.assertEqual(self.client.post('/api/summary-lab/'+ident+'/retry',json={}).status_code,409);self.assertEqual(self.worker.call_count,1)
 def test_known_unsubmitted_length_failure_can_explicitly_restart(self):
  ident=self.client.post(self.path,json={}).json['experiment']['id'];row=self.rows[ident]
  row.update(status='failed',error=c.LEGACY_LENGTH_ERROR,source='x'*187898)
  self.assertEqual(self.client.post('/api/summary-lab/'+ident+'/retry',json={}).status_code,202)
  row['state']['calls']={'Source inventory':{'status':'submitted'}}
  self.assertEqual(self.client.post('/api/summary-lab/'+ident+'/retry',json={}).status_code,409)
 def test_source_change_gets_new_frozen_identity(self):
  first=self.client.post(self.path,json={}).json['experiment']['id'];self.parent['raw_notes']+=' New evidence.'
  second=self.client.post(self.path,json={}).json['experiment']['id'];self.assertNotEqual(first,second)
 def test_resume_only_when_all_paid_responses_received(self):
  ident=self.client.post(self.path,json={}).json['experiment']['id'];row=self.rows[ident];row['status']='failed'
  row['state']['calls']={'inventory':{'status':'received','result':{'facts':[]}}}
  self.assertEqual(self.client.post('/api/summary-lab/'+ident+'/retry',json={}).status_code,202)
  row['state']['calls']['next']={'status':'submitted'}
  self.assertEqual(self.client.post('/api/summary-lab/'+ident+'/retry',json={}).status_code,409)
 def test_absent_source_or_key_does_not_spend(self):
  self.parent['raw_notes']='';self.assertEqual(self.client.post(self.path,json={}).status_code,409);self.worker.assert_not_called()
 def test_export_uses_existing_takeaways_column_and_exact_view(self):
  self.rows['x']={'title':'Synthetic','output_mode':c.VERSION,'state':{'sections':{'meeting_assessment':'Private debrief','quick_take':'Short note'}}}
  r=self.client.post('/api/summary-lab/x/save-to-icloud',json={'section':'meeting_assessment'})
  self.assertEqual(r.status_code,200);row,cols=self.rendered[0];self.assertEqual(cols,['takeaways']);self.assertIn('Private debrief',row['summary']);self.assertNotIn('Short note',row['summary'])

if __name__=='__main__':unittest.main()

class ControlledRevisionRouteTests(RouteTests):
 def revision_row(self):
  import controlled_meeting
  state=controlled_meeting.initial_state('hash')
  state.update(supportingComplete=True,qaEntries=[{'id':'Q1'}],calls={'old':{'status':'received','result':{}}})
  row={'id':'revision-test','source':'original','state':state,'status':'failed','output_mode':c.VERSION}
  self.rows['revision-test']=row
  return row
 def test_explicit_revision_is_queued_once(self):
  row=self.revision_row();body={'findings':'Correct unresolved units','meetingMetadata':'CFO meeting'}
  response=self.client.post('/api/summary-lab/revision-test/revise-controlled',json=body)
  self.assertEqual(response.status_code,202);self.worker.assert_called_once()
  # Fake DB shares the state object; repeat is idempotent even while live.
  row['status']='running'
  response=self.client.post('/api/summary-lab/revision-test/revise-controlled',json=body)
  self.assertEqual(response.status_code,200);self.worker.assert_called_once()
 def test_revision_refuses_live_and_ambiguous_jobs(self):
  row=self.revision_row();row['status']='running'
  path='/api/summary-lab/revision-test/revise-controlled'
  self.assertEqual(self.client.post(path,json={'findings':'fix'}).status_code,409)
  row['status']='failed';row['state']['calls']['pending']={'status':'submitted'}
  self.assertEqual(self.client.post(path,json={'findings':'fix'}).status_code,409)
  self.worker.assert_not_called()
 def test_editorial_patch_does_not_start_model_and_refuses_running(self):
  import meeting_revision as revision
  row=self.revision_row();row['state']['sections']={'quick_take':'Old wording'}
  body={'sourceHash':revision.digest('original'),'sectionsHash':revision.digest(row['state']['sections']),
        'patches':[{'section':'quick_take','before':'Old wording','after':'New wording','reason':'Source review','sourceAnchor':'original'}]}
  path='/api/summary-lab/revision-test/editorial-corrections'
  row['status']='running';self.assertEqual(self.client.post(path,json=body).status_code,409)
  row['status']='failed';self.assertEqual(self.client.post(path,json=body).status_code,200)
  self.assertEqual(row['state']['sections']['quick_take'],'New wording');self.worker.assert_not_called()
