import copy,json,hashlib,unittest
from contextlib import contextmanager
from flask import Flask,Blueprint
from unittest.mock import Mock
import meeting_review_import as m

SOURCE='How is growth? Growth is improving, but timing is uncertain.'
def payload():
 return {'title':'Synthetic review','sourceHash':hashlib.sha256(SOURCE.encode()).hexdigest(),
 'sections':{k:'Saved '+k for k in m.REQUIRED},'qaEntries':[{'id':'Q1','question':'How is growth?',
 'question_anchor':'How is growth?','answer_anchor':'Growth is improving','concise':'Growth is improving, timing uncertain.',
 'detailed':'Growth is improving, but timing is uncertain.','working':'Growth improving; timing uncertain.'}]}
class ImportTests(unittest.TestCase):
 def test_strict_source_sections_and_anchors(self):
  for change in ['hash','section','anchor','duplicate','empty']:
   b=payload()
   if change=='hash':b['sourceHash']='wrong'
   if change=='section':b['sections'].pop('meeting_assessment')
   if change=='anchor':b['qaEntries'][0]['answer_anchor']='Invented words'
   if change=='duplicate':b['qaEntries'].append(copy.deepcopy(b['qaEntries'][0]))
   if change=='empty':b['qaEntries'][0]['working']=''
   with self.assertRaises(ValueError):m.prepare('parent',SOURCE,b)
 def test_new_ids_canonical_views_no_approval(self):
  b=payload();original=copy.deepcopy(b);sid,jid,state=m.prepare('parent',SOURCE,b)
  self.assertNotEqual(sid,'parent');self.assertEqual(b,original)
  self.assertEqual(m.prepare('parent',SOURCE,b)[:2],(sid,jid))
  self.assertFalse(state['qualityGate']['investorAccepted']);self.assertFalse(state['qualityGate']['sourceTruthVerified'])
  self.assertEqual(state['sections']['meeting_assessment'],b['sections']['meeting_assessment'])
  for k in ['qa_concise','qa_detailed','qa_working']:self.assertIn('Q1',state['sections'][k])
  b['sections']['quick_take']='Different review';self.assertNotEqual(m.prepare('parent',SOURCE,b)[0],sid)
 def test_route_idempotent_no_updates_no_worker(self):
  statements=[];rows=set();invalidator=Mock()
  class Cur:
   def execute(self,sql,params):
    self.sql,self.params=sql,params;statements.append(sql)
    if 'INSERT INTO summary_lab_experiments' in sql:rows.add(params[0])
   def fetchone(self):
    if 'FROM meeting_summaries' in self.sql:return {'title':'Original','raw_notes':SOURCE}
    if 'FROM summary_lab_experiments' in self.sql:return {'id':self.params[0]} if self.params[0] in rows else None
  @contextmanager
  def db(commit=False):yield None,Cur()
  app=Flask(__name__);bp=Blueprint('test',__name__);m.register(bp,db,lambda:None,invalidator);app.register_blueprint(bp)
  client=app.test_client()
  a=client.post('/api/summary-lab/review-import/parent',json=payload())
  b=client.post('/api/summary-lab/review-import/parent',json=payload())
  self.assertEqual(a.status_code,201);self.assertEqual(b.status_code,200);self.assertTrue(b.json['reused'])
  self.assertEqual(sum('INSERT INTO meeting_summaries' in x for x in statements),1)
  self.assertEqual(sum('INSERT INTO summary_lab_experiments' in x for x in statements),1)
  self.assertFalse(any('UPDATE ' in x or 'DELETE ' in x for x in statements));self.assertEqual(invalidator.call_count,2)

 def test_subscription_usage_is_bounded_and_frozen_without_approval(self):
  b=payload();prior=m.prepare('parent',SOURCE,b)[0]
  b['subscriptionUsage']={'receivedCalls':7,'inputTokens':12000,'cachedInputTokens':1000,'outputTokens':2000}
  sid,_,state=m.prepare('parent',SOURCE,b)
  self.assertNotEqual(sid,prior);self.assertEqual(state['subscriptionUsage'],b['subscriptionUsage'])
  self.assertFalse(state['qualityGate']['investorAccepted'])
  for value in [True,-1,25,'7']:
   b['subscriptionUsage']['receivedCalls']=value
   with self.assertRaises(ValueError):m.prepare('parent',SOURCE,b)

 def test_candidate_preserves_private_qa_and_default_marker(self):
  b=payload();b['candidateProfile']='direct-source-candidate-v1'
  with self.assertRaises(ValueError):m.prepare('parent',SOURCE,b)
  b['qaEntries'][0]['visibility']='private'
  sid,jid,state=m.prepare('parent',SOURCE,b)
  self.assertEqual(state['reviewImport']['candidateProfile'],b['candidateProfile'])
  self.assertIn('Q1',state['sections']['qa_private'])
  for key in ['qa_concise','qa_detailed','qa_working']:self.assertNotIn('### Q1',state['sections'][key])
  self.assertEqual(len(state['qaEntries']),1)
  self.assertEqual(state['sections']['meeting_assessment'],b['sections']['meeting_assessment'])
  self.assertFalse(state['qualityGate']['investorAccepted'])
 def test_candidate_missing_answer_is_explicit_not_fabricated(self):
  b=payload();b['candidateProfile']='direct-source-candidate-v1';e=b['qaEntries'][0];e.update(visibility='public',answerMissing=True,answer_anchor='')
  for k in ['concise','detailed','working']:e[k]='Chevron gave no clear position on building refining capacity in Kazakhstan.'
  state=m.prepare('parent',SOURCE,b)[2]
  self.assertEqual(state['qualityGate']['missingAnswerClaims'],['Q1'])
  e['detailed']='Growth will reach twenty percent.'
  with self.assertRaises(ValueError):m.prepare('parent',SOURCE,b)

 def test_failed_candidate_audit_remains_visible_and_frozen(self):
  b=payload();b['candidateProfile']='direct-source-candidate-v1';b['qaEntries'][0]['visibility']='public'
  b['candidateReview']={'passed':False,'allQuestionsCovered':True,'materialIssues':2,'editorialIssues':1}
  sid,_,state=m.prepare('parent',SOURCE,b)
  self.assertFalse(state['qualityGate']['independentAuditPassed']);self.assertIn('did not pass',state['issues'][0])
  b['candidateReview']['passed']=True
  with self.assertRaises(ValueError):m.prepare('parent',SOURCE,b)
