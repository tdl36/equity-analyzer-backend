"""In-memory route contract tests. No database, model, queue thread or source data."""
import copy
import json
import unittest
from contextlib import contextmanager
from datetime import datetime,timezone
from unittest.mock import Mock
from flask import Flask
from document_companion_api import create_blueprint
from thesis_imports import digest
import model_registry

class Store:
    def __init__(self):self.docs={};self.runs={};self.row=None;self.thesis=None
    @contextmanager
    def db(self,commit=False):yield None,self
    def execute(self,sql,args=()):
        q=' '.join(sql.split());self.row=None
        if q.startswith(('CREATE','ALTER','SELECT pg_advisory')):return
        if q.startswith('INSERT INTO document_companion_sources'):
            keys=['id','title','ticker','pages','source_hash','original','filename','limitations','original_hash'];d=dict(zip(keys,args));d['pages']=json.loads(d['pages']);d['limitations']=json.loads(d['limitations']);d.update(reviewed=False,created_at=datetime.now(timezone.utc));self.docs[d['id']]=d;return
        if q.startswith('SELECT') and 'FROM document_companion_sources WHERE id=' in q:self.row=copy.deepcopy(self.docs.get(args[0]));return
        if q.startswith('UPDATE document_companion_sources'):
            d=self.docs[args[2]];d.update(pages=json.loads(args[0]),source_hash=args[1],reviewed=True);return
        if q.startswith('SELECT') and 'FROM portfolio_analyses' in q:self.row=copy.deepcopy(self.thesis);return
        if q.startswith('SELECT') and 'FROM summary_lab_experiments WHERE id=' in q:self.row=copy.deepcopy(self.runs.get(args[0]));return
        if q.startswith('SELECT id FROM summary_lab_experiments WHERE output_mode='):
            self.row=next((copy.deepcopy(r) for r in self.runs.values() if r['focus']==args[1]),None);return
        if q.startswith('INSERT INTO summary_lab_experiments'):
            keys=['id','title','source','source_hash','baseline','focus','version','model','state','output_mode'];r=dict(zip(keys,args));r['baseline']=json.loads(r['baseline']);r['state']=json.loads(r['state']);r.update(status='queued',updated_at=datetime.now(timezone.utc));self.runs[r['id']]=r;return
        raise AssertionError('Unhandled synthetic SQL: '+q)
    def fetchone(self):return self.row

class APITests(unittest.TestCase):
    def setUp(self):
        self.store=Store();self.lab=Mock();self.blocked=False
        self.credentials=Mock();self.credentials.get.return_value='synthetic-key-not-real'
        app=Flask(__name__);app.testing=True
        app.register_blueprint(create_blueprint(self.store.db,lambda:True,self.lab,self.credentials,lambda:self.blocked))
        self.client=app.test_client();self.model=next(m['model'] for m in model_registry.picker_models() if m['provider']=='anthropic')
    def prepared(self):
        res=self.client.post('/api/document-companion',json={'text':'Revenue rose 3%. It might persist.','title':'Synthetic','ticker':'TEST'})
        self.assertEqual(res.status_code,201);ident=res.json['id'];d=self.store.docs[ident]
        res=self.client.post('/api/document-companion/'+ident+'/review',json={'pages':d['pages'],'sourceHash':d['source_hash'],'confirmed':True});self.assertEqual(res.status_code,200)
        return ident
    def approval(self,ident,**extra):
        body={'model':self.model,**extra};res=self.client.post('/api/document-companion/'+ident+'/plan',json=body);self.assertEqual(res.status_code,200)
        return {**body,'planHash':res.json['planHash'],'approved':True,'eventId':'00000000-0000-4000-8000-000000000001'}
    def test_duplicate_tabs_coalesce_one_paid_job(self):
        ident=self.prepared();body=self.approval(ident);url='/api/document-companion/'+ident+'/generate'
        first=self.client.post(url,json=body);self.assertEqual(first.status_code,202)
        second=self.client.post(url,json=body);self.assertEqual(first.json,second.json)
        body['eventId']='00000000-0000-4000-8000-000000000002';third=self.client.post(url,json=body);self.assertEqual(first.json,third.json)
        self.assertEqual(len(self.store.runs),1);self.lab.start_prepared.assert_called_once()
    def test_review_is_frozen(self):
        ident=self.prepared();d=self.store.docs[ident]
        res=self.client.post('/api/document-companion/'+ident+'/review',json={'pages':[{'text':'Changed.'}],'sourceHash':d['source_hash'],'confirmed':True})
        self.assertEqual(res.status_code,400);self.assertEqual(d['pages'][0]['text'],'Revenue rose 3%. It might persist.')
    def test_changed_plan_or_missing_approval_no_spend(self):
        ident=self.prepared();body=self.approval(ident);url='/api/document-companion/'+ident+'/generate'
        for changes in ({'approved':False},{'planHash':'wrong'}):
            self.assertEqual(self.client.post(url,json={**body,**changes}).status_code,400)
        self.assertFalse(self.store.runs);self.lab.start_prepared.assert_not_called()
    def test_budget_rejection_no_spend(self):
        ident=self.prepared();body=self.approval(ident);self.blocked=True
        self.assertEqual(self.client.post('/api/document-companion/'+ident+'/generate',json=body).status_code,400)
        self.assertFalse(self.store.runs);self.lab.start_prepared.assert_not_called()
    def test_stale_thesis_no_spend(self):
        ident=self.prepared();self.store.thesis={'analysis':{'thesis':'Saved opinion'},'updated_at':datetime.now(timezone.utc),'ticker':'TEST','company':'Synthetic'}
        context=self.client.get('/api/document-companion/'+ident+'/context').json
        body=self.approval(ident,useContext=True,contextHash=context['contextHash'])
        self.store.thesis['analysis']['thesis']='Changed opinion'
        self.assertEqual(self.client.post('/api/document-companion/'+ident+'/generate',json=body).status_code,400)
        self.lab.start_prepared.assert_not_called()
    def test_unknown_call_cannot_dispatch(self):
        ident=self.prepared();body=self.approval(ident);res=self.client.post('/api/document-companion/'+ident+'/generate',json=body);jid=res.json['id']
        self.store.runs[jid]['status']='running';self.store.runs[jid]['state']['calls']={'a':{'status':'submitted'}};self.lab.reset_mock()
        res=self.client.post('/api/document-companion/'+ident+'/dispatch',json={'runId':jid});self.assertEqual(res.status_code,409);self.lab.start_prepared.assert_not_called()
    def test_followup_does_not_mutate_explanation(self):
        ident=self.prepared();res=self.client.post('/api/document-companion/'+ident+'/generate',json=self.approval(ident));jid=res.json['id']
        old=copy.deepcopy(self.store.runs[jid]);body={'runId':jid,'sentenceId':'S1','question':'Simpler please','approved':True,'eventId':'00000000-0000-4000-8000-000000000003'}
        res=self.client.post('/api/document-companion/'+ident+'/followup',json=body);self.assertEqual(res.status_code,202);self.assertEqual(self.store.runs[jid],old)
        self.assertEqual(self.store.runs[res.json['id']]['baseline']['task'],'followup')

if __name__=='__main__':unittest.main()
