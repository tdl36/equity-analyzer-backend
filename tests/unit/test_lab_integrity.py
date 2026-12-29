"""Synthetic only. No provider, live database or email."""
import copy
from unittest import TestCase
import lab_integrity as integrity
import summary_lab as lab


class IntegrityTests(TestCase):
    def test_partial_quote(self):
        for q in ['5 percent', '1', '15', '5 million', '5.2%']:
            self.assertIsNone(integrity.exact_passage(q, '15 percent and 15 million and 25.2%'))
        self.assertEqual(integrity.exact_passage('15 percent', '15\npercent'), '15\npercent')

    def test_money_period_and_sign(self):
        for a,b in [('FY2025','FY2024'),('Q1','Q4'),('5 bps','5%'),('5%','-5%'),
                    ('USD 12 million','EUR 12 million'),('$5 million','$5 billion'),
                    ('€100','£100'),('15.25%','15.2%')]:
            self.assertTrue(integrity.figures(a).keys()-integrity.figures(b).keys(),(a,b))
        self.assertEqual(integrity.figures('15 percent').keys(),integrity.figures('15%').keys())

    def test_mismatch_review_and_resolution(self):
        s=dict(sections={'brief':'FY2024 rose 50%.'},parts={},partChecks={'brief:0':'Check the rate.'},
               finalReview='Material error. 50 should be 15.')
        integrity.findings(s,'FY2025 rose 15%.')
        self.assertEqual(s['reviewStatus'],'needs_review')
        first,last=s['integrity']['items']
        self.assertIn('50%',first['notes'][0]['detail'])
        with self.assertRaises(ValueError):
            integrity.resolve(s,dict(id=first['id'],reason=''))
        decision=dict(id=first['id'],reason='Matched P1.',text='FY2025 rose 15%.')
        self.assertFalse(integrity.resolve(s,decision))
        with self.assertRaises(ValueError):integrity.resolve(s,decision)
        self.assertTrue(integrity.resolve(s,dict(id=last['id'],reason='Confirmed the revised figure.')))
        self.assertEqual(s['integrity']['decisions'][0]['original'],'FY2024 rose 50%.')
        self.assertEqual(s['sections']['brief'],decision['text'])

    def test_final_only_correction(self):
        s=dict(sections={'brief':'Unsupported.'},parts={},partChecks={},finalReview='Incorrect.')
        integrity.findings(s,'Text')
        data=dict(id=s['integrity']['items'][0]['id'],reason='Checked P1.',changes=dict(brief='Corrected.'))
        with self.assertRaises(ValueError):integrity.resolve(s,dict(data,version=1))
        self.assertTrue(integrity.resolve(s,dict(data,version=0)))
        self.assertEqual(s['integrity']['decisions'][0]['originals']['brief'],'Unsupported.')

    def test_clean(self):
        s=dict(sections={'brief':'FY2025 rose 15%.'},parts={},partChecks={'brief:0':'NO_FINDINGS'},finalReview='NO_FINDINGS')
        integrity.findings(s,'FY2025 rose 15 percent.')
        self.assertEqual(s['reviewStatus'],'ready_for_review')

    def test_recovery_boundaries(self):
        saved=[]; submitted=[]
        def call(state,fn,model='frozen'):
            return integrity.once(state,lambda x:saved.append(copy.deepcopy(x)),'stage',model,'system','data',10,fn,lab.cost_control.Blocked)
        def submit():
            submitted.append(1)
            return 'receipt'
        state={}
        self.assertEqual(call(state,submit),'receipt')
        with self.assertRaises(integrity.Uncertain):call(saved[0],submit)
        self.assertEqual(call(saved[-1],submit),'receipt')
        with self.assertRaises(integrity.Uncertain):call(state,submit,'changed')
        def ambiguous():raise TimeoutError()
        with self.assertRaises(integrity.Uncertain):call({},ambiguous)
        with self.assertRaises(integrity.Uncertain):call(saved[-1],submit)
        self.assertEqual(len(submitted),1)
        def refused():raise lab.cost_control.Blocked('no request')
        state={}
        with self.assertRaises(lab.cost_control.Blocked):call(state,refused)
        self.assertEqual(call(state,submit),'receipt')

    def test_no_format_repair_for_provider_failure(self):
        calls=[]
        def ask(*args):
            calls.append(1)
            raise ValueError('provider interrupted')
        with self.assertRaises(ValueError):lab.generate('Sales.',{},ask,lambda _:None)
        self.assertEqual(calls,[1])

    def test_seven_section_regression(self):
        import json
        calls = []
        state = {'conciseBrief':True, 'editorialPolicy':lab.editorial.POLICY}

        def generate(system, prompt, tokens):
            calls.append(state['progress'])
            if 'Reading and checking' in state['progress']:
                return json.dumps(dict(record='Sales rose 15 percent.',passages=['Sales rose 15 percent.']))
            if state['progress'].startswith('Checking'):
                return 'Material error. 50 should be 15.'
            return 'Sales rose 50 percent.'

        lab.generate('Sales rose 15 percent.',state,generate,lambda _:None)
        self.assertEqual(state['reviewStatus'],'needs_review')
        self.assertEqual(len(state['completedSections']),7)
        self.assertEqual(len(calls),23)
        self.assertEqual(calls[3],'Revising brief')
        self.assertEqual(len(state['partChecks']),7)
        self.assertEqual(state['integrity']['items'][-1]['section'],'overall')
        self.assertEqual(state['sections']['brief'],'Sales rose 50 percent.')
