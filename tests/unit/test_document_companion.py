import copy
import io
import json
import unittest
import zipfile
from unittest.mock import Mock
from flask import Flask
import document_companion as r
from document_companion_api import normalize_pages,extract,create_blueprint
from document_companion_export import render


class ReaderTests(unittest.TestCase):
    def test_offsets_preserve_original(self):
        pages=[{'page':1,'text':'Dr. Smith: U.S. revenue grew 3.5%.  Why?\n\nMargin was ~4%, not 5%.\n'}, {'page':2,'text':' A heading\n  Next fragment  '}]
        units=r.split_pages(pages)
        for page in pages:
            actual=''.join(u['text'] for u in units if u['page']==page['page'])
            self.assertEqual(actual,page['text'])
            for u in units:
                if u['page']==page['page']:self.assertEqual(u['text'],page['text'][u['start']:u['end']])
        self.assertIn('Dr. Smith: U.S. revenue grew 3.5%.',[u['text'] for u in units])
    def test_no_silent_truncation(self):
        for pages in ([{'text':'x'*200001}],[],[{'text':'a\x00b'}],[{'text':'x'*16001}]):
            with self.assertRaises(ValueError):normalize_pages(pages)
    def test_batch_full_coverage(self):
        units=r.split_pages([{'page':1,'text':'Fact. '*45}]);groups=r.batches(units)
        self.assertEqual([u for b in groups for u in b],units)
        self.assertTrue(all(len(b)<=10 for b in groups))
    def plan(self):
        pages=[{'page':1,'text':'Sales rose 4%. Could margins recover?'}];source=json.dumps(pages,ensure_ascii=False)
        plan={'sourceHash':r.sha(source),'pages':pages,'task':'read','context':None}
        return source,plan,{'planHash':r.sha(json.dumps(plan,sort_keys=True))}
    def row(self,ident):return {'id':ident,'importance':'key','plain':'Plain meaning','context':'Background','implication':'Conditional','caveat':'Unknown','terms':[]}
    def test_generation_covers_every_unit_and_reuses_received(self):
        source,plan,state=self.plan();calls=[]
        def ask(system,prompt,tokens):
            calls.append(prompt)
            if len(calls)==1:return json.dumps(dict(business='A company',howToRead='Read carefully',charlieContext='',limitations='Educational'))
            return json.dumps({'sentences':[self.row('S1'),self.row('S2')]})
        save=Mock();r.generate(source,state,ask,save,plan)
        self.assertEqual(state['coverage'],{'explained':2,'total':2})
        r.generate(source,state,ask,save,plan);self.assertEqual(len(calls),2)
    def test_later_batches_keep_document_orientation(self):
        pages=[{'page':1,'text':'Acme makes industrial pumps. '+('Demand is conditional. '*22)}]
        source=json.dumps(pages,ensure_ascii=False)
        plan={'sourceHash':r.sha(source),'pages':pages,'task':'read','context':None,'ticker':'ACME','documentTitle':'Synthetic pump meeting'}
        state={'planHash':r.sha(json.dumps(plan,sort_keys=True))};groups=r.batches(r.split_pages(pages));prompts=[]
        def ask(system,prompt,tokens):
            prompts.append(prompt)
            if len(prompts)==1:return json.dumps(dict(business='A company',howToRead='Read carefully',charlieContext='',limitations='Educational'))
            return json.dumps({'sentences':[self.row(u['id']) for u in groups[len(prompts)-2]]})
        r.generate(source,state,ask,Mock(),plan)
        self.assertIn('Acme makes industrial pumps.',prompts[-1])
        self.assertIn('Synthetic pump meeting',prompts[-1]);self.assertIn('ACME',prompts[-1])

    def test_unknown_call_never_resubmitted(self):
        state={'calls':{'stage':{'status':'submitted'}}};ask=Mock()
        with self.assertRaises(ValueError):r.saved_call(state,'stage','prompt',ask,Mock())
        ask.assert_not_called()
    def test_received_invalid_json_not_repeated(self):
        state={};ask=Mock(return_value='not json')
        for _ in range(2):
            with self.assertRaises(ValueError):r.saved_call(state,'stage','prompt',ask,Mock())
        self.assertEqual(ask.call_count,1);self.assertEqual(state['calls']['stage']['status'],'received')
    def test_source_and_plan_identity_fail_before_spend(self):
        source,plan,state=self.plan();ask=Mock()
        with self.assertRaises(ValueError):r.generate(source+'changed',state,ask,Mock(),plan)
        plan['context']={'changed':True}
        with self.assertRaises(ValueError):r.generate(source,state,ask,Mock(),plan)
        ask.assert_not_called()
    def test_omissions_duplicates_and_reordering_rejected(self):
        units=r.split_pages([{'page':1,'text':'First. Second.'}])
        for ids in (['S1'],['S1','S1'],['S2','S1'],['S1','S3']):
            with self.assertRaises(ValueError):r.validate_rows({'sentences':[self.row(x) for x in ids]},units)
    def test_failed_checkpoint_prevents_submission(self):
        ask=Mock();save=Mock(side_effect=RuntimeError('database unavailable'))
        with self.assertRaises(RuntimeError):r.saved_call({},'stage','p',ask,save)
        ask.assert_not_called()
    def test_exports_escape_source_and_show_unexplained(self):
        doc={'title':'<script>','source_hash':'hash','pages':[{'page':1,'text':'Original <script>alert(1)</script>. Next.'}]}
        run={'id':'run','model':'model','state':{'explanations':{'S1':self.row('S1')}}}
        data,_=render(doc,run,'html');self.assertNotIn(b'<script>',data);self.assertIn(b'Not yet explained.',data);self.assertIn(b'Calibri',data)
        data,_=render(doc,run,'docx')
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            self.assertIn(b'Calibri',z.read('word/styles.xml'));self.assertIn(b'Not yet explained.',z.read('word/document.xml'))
    def test_text_intake_preserves_unicode(self):
        pages,issues=extract('test.txt','Sales €2bn.\n'.encode());self.assertEqual(pages[0]['text'],'Sales €2bn.\n');self.assertFalse(issues)
    def test_authentication_before_storage(self):
        db=Mock();lab=Mock();app=Flask(__name__);app.register_blueprint(create_blueprint(db,lambda:False,lab,Mock()))
        self.assertEqual(app.test_client().get('/api/document-companion').status_code,401);db.assert_not_called();lab.ensure.assert_not_called()

if __name__=='__main__':unittest.main()
