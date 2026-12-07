"""Offline regressions for automatic editorial and exact anchor repair."""
import copy
import unittest
from unittest.mock import Mock
import consolidated_notes as c
import meeting_quality as q
import investor_meeting_note as api

class AutomaticEditorialTests(unittest.TestCase):
    def test_generic_labels_detected_across_all_public_views(self):
        for key in ('investor_note','meeting_notes','qa_concise','qa_detailed','qa_working','meeting_assessment'):
            for label in ('The respondent','The financial view','The financial discussion','The answerer','The speaker'):
                self.assertTrue(c.editorial_issues({key:label+' expects improvement.'}))
        self.assertEqual(c.editorial_issues({'private_review':'The respondent is unclear.'}), [])
        self.assertEqual(c.editorial_issues({'meeting_notes':'The CFO expects improvement; the timing is uncertain.'}), [])

    def test_detector_triggers_correction_without_model_audit_findings(self):
        state={'sections':{'meeting_notes':'The respondent expects improvement.'},'supportingIssues':[],'qaEntries':[]}
        ask=Mock(side_effect=[
            '{"patches":[],"unresolved":[]}',
            '{"issues":[],"coveragePreserved":true,"assessmentSeparate":true}'])
        q.supporting('The CFO expects improvement.',state,ask,lambda _:None,api)
        self.assertEqual(ask.call_count,2)
        self.assertTrue(any('generic' in x for x in state['supportingIssues']))
        q.supporting('The CFO expects improvement.',state,ask,lambda _:None,api)
        self.assertEqual(ask.call_count,2)

    def test_unresolved_items_are_private_and_visible_to_recheck(self):
        import json
        state={'sections':{'meeting_notes':'The respondent expects improvement.',
                           'private_review':'Existing private caveat.'},'supportingIssues':[],'qaEntries':[]}
        ask=Mock(side_effect=[json.dumps({'patches':[], 'unresolved':['Unclear comparison base.']}),
            '{"issues":[],"coveragePreserved":true,"assessmentSeparate":true}'])
        q.supporting('The CFO expects improvement.',state,ask,lambda _:None,api)
        self.assertIn('Existing private caveat.',state['sections']['private_review'])
        self.assertIn('Unclear comparison base.',state['sections']['private_review'])
        self.assertIn('Automatic review items',ask.call_args_list[-1].args[1])
        self.assertNotIn('Unclear comparison',state['sections']['meeting_notes'])

class AnchorRepairTests(unittest.TestCase):
    source="Anything missed? No. I don't hopefully we'll we'll get we'll have another discussion."
    def inventory(self):
        return {'exchanges':[{'id':'Q1','question':'Anything missed?',
            'question_anchor':'Anything missed?', 'answer_anchor':"No. I don't hopefully we'll we'll have", 'points':['No additional topic.']}],
            'facts':[{'id':'F1','anchor':'another discussion','text':'Further discussion.'}]}
    def test_repairs_only_exact_anchor_and_preserves_every_other_field(self):
        inv=self.inventory(); before=copy.deepcopy(inv)
        exact="No. I don't hopefully we'll we'll get we'll have"
        call=Mock(return_value={'patches':[{'group':'exchanges','id':'Q1','field':'answer_anchor','exact':exact}]})
        result,audit=c.repair_inventory_anchors(inv,self.source,call,'Source inventory')
        self.assertEqual(inv,before)
        before['exchanges'][0]['answer_anchor']=exact
        self.assertEqual(result,before)
        self.assertEqual(c.validate_inventory(result,self.source),[])
        self.assertEqual(self.source[audit[0]['start']:audit[0]['end']],exact)
        self.assertEqual(call.call_count,1)
    def test_no_call_for_valid_anchors(self):
        inv=self.inventory();inv['exchanges'][0]['answer_anchor']='another discussion'
        call=Mock();c.repair_inventory_anchors(inv,self.source,call,'Inventory');call.assert_not_called()
    def test_rejects_changed_numbers_unknown_ids_and_ambiguous_matches(self):
        for patch in (
            {'group':'exchanges','id':'Q1','field':'answer_anchor','exact':'Invented answer 5 percent'},
            {'group':'exchanges','id':'Q2','field':'answer_anchor','exact':'another discussion'},
            {'group':'exchanges','id':'Q1','field':'question_anchor','exact':'another discussion'},
            {'group':'exchanges','id':'Q1','field':'answer_anchor','exact':'Anything missed?'},
        ):
            inv=self.inventory();before=copy.deepcopy(inv)
            with self.assertRaises(ValueError):
                c.repair_inventory_anchors(inv,self.source+' Anything missed?',Mock(return_value={'patches':[patch]}),'Inventory')
            self.assertEqual(inv,before)
    def test_unresolved_repair_still_fails_validation(self):
        inv,_=c.repair_inventory_anchors(self.inventory(),self.source,Mock(return_value={'patches':[]}),'Inventory')
        self.assertTrue(c.validate_inventory(inv,self.source))

class AnchorWorkflowTests(unittest.TestCase):
    def test_new_workflow_repairs_once_and_replay_never_resubmits(self):
        import json
        from test_consolidated_notes import responses, SOURCE
        data=responses();data[0]['exchanges'][0]['answer_anchor']='Revenue rose but 4 percent'
        repair={'patches':[{'group':'exchanges','id':'Q01','field':'answer_anchor','exact':'Revenue rose 4 percent'}]}
        data.insert(1,repair)
        state={'automaticQualityPolicy':q.VERSION}
        ask=Mock(side_effect=[json.dumps(x) for x in data])
        c.generate(SOURCE,state,ask,lambda _:None)
        self.assertEqual(ask.call_count,8)
        self.assertEqual(state['calls']['Source inventory']['result']['exchanges'][0]['answer_anchor'],'Revenue rose but 4 percent')
        self.assertEqual(state['inventory']['exchanges'][0]['answer_anchor'],'Revenue rose 4 percent')
        self.assertTrue(state['sections']['meeting_assessment'])
        c.generate(SOURCE,state,Mock(side_effect=AssertionError('Resubmitted')),lambda _:None)
    def test_ambiguous_anchor_call_never_retried(self):
        import json
        from test_consolidated_notes import responses, SOURCE
        data=responses();data[0]['exchanges'][0]['answer_anchor']='Revenue rose but 4 percent'
        state={'automaticQualityPolicy':q.VERSION}
        ask=Mock(side_effect=[json.dumps(data[0]),TimeoutError()])
        with self.assertRaises(TimeoutError):c.generate(SOURCE,state,ask,lambda _:None)
        with self.assertRaisesRegex(ValueError,'uncertain'):c.generate(SOURCE,state,ask,lambda _:None)
        self.assertEqual(ask.call_count,2)
        self.assertFalse(state['sections'])
