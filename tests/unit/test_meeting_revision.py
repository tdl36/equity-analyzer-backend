import copy
import json
import unittest
from unittest.mock import Mock
import meeting_revision as r
import investor_note_claims as claims
import investor_meeting_note as note
from test_investor_note_claims import claims as fixture_claims, EVIDENCE, decisions

class RevisionTests(unittest.TestCase):
    def state(self):
        return {'supportingComplete':True,'sections':{'quick_take':'old','meeting_assessment':'private'},
                'qaEntries':[{'id':'Q01','question':'What?','concise':'Old','detailed':'Old full','working':'Old notes'}],
                'calls':{'original':{'status':'received','result':{}}},'issues':[]}
    def prepare(self):
        s=self.state();r.prepare(s,'original',{'findings':'Preserve uncertainty','meetingMetadata':'Confirmed CFO meeting'});return s
    def test_snapshot_and_idempotency_without_mutating_receipts(self):
        s=self.state();before=copy.deepcopy(s)
        body={'findings':'Preserve uncertainty'}
        self.assertTrue(r.prepare(s,'original',body));self.assertFalse(r.prepare(s,'original',body))
        self.assertEqual(s['revisionHistory'][0]['snapshot']['qaEntries'],before['qaEntries'])
        self.assertEqual(s['calls'],before['calls']);self.assertEqual(s['sections'],before['sections'])
    def test_uncertain_submission_and_changed_source_block_before_spend(self):
        s=self.state();s['calls']['pending']={'status':'submitted'}
        with self.assertRaisesRegex(ValueError,'uncertain'):r.prepare(s,'original',{'findings':'x'})
        s=self.prepare();ask=Mock()
        with self.assertRaisesRegex(ValueError,'source changed'):r.revise('changed',s,ask,Mock())
        ask.assert_not_called()
    def responses(self):
        return [{'sections':{'quick_take':'Short supported bullet','meeting_notes':'Full supported notes'}},
                {'sections':dict.fromkeys(('followup_questions','meeting_assessment','private_review','corrections_log'),'Separate view')},
                {'exchanges':[{'id':'Q01','question':'What?','concise':'Unknown','detailed':'No figure supplied.','working':'Not quantified.'}]},
                {'issues':[],'coverageNotes':[]}]
    def test_all_views_and_questions_preserved_and_calls_reused(self):
        s=self.prepare();old=copy.deepcopy(s['calls']);ask=Mock(side_effect=[json.dumps(x) for x in self.responses()])
        r.revise('original',s,ask,lambda _:None)
        self.assertEqual(len(s['qaEntries']),1);self.assertEqual(s['sections']['meeting_assessment'],'Separate view')
        self.assertEqual(s['calls']['original'],old['original']);self.assertEqual(ask.call_count,4)
        r.revise('original',s,ask,lambda _:None);self.assertEqual(ask.call_count,4)
        self.assertEqual(s['revisionHistory'][0]['snapshot']['sections']['quick_take'],'old')
    def test_missing_question_never_replaces_originals(self):
        s=self.prepare();data=self.responses();data[2]['exchanges']=[];ask=Mock(side_effect=[json.dumps(x) for x in data])
        with self.assertRaisesRegex(ValueError,'coverage'):r.revise('original',s,ask,lambda _:None)
        self.assertEqual(s['sections']['quick_take'],'old');self.assertFalse(s.get('revisionSupportingComplete'))
    def test_audit_cannot_confuse_legacy_section_names(self):
        s=self.prepare();data=self.responses();data[-1]['issues']=[{'section':'brief','detail':'legacy issue'}]
        with self.assertRaisesRegex(ValueError,'absent view'):r.revise('original',s,Mock(side_effect=[json.dumps(x) for x in data]),lambda _:None)
        self.assertEqual(s['sections']['quick_take'],'old')
    def test_participant_is_not_approved_owner_context_or_public_claim(self):
        v=fixture_claims();v['claims'][0]['attribution']='meeting_participant'
        original=copy.deepcopy(v);inv=claims.inventory(v,EVIDENCE)
        self.assertTrue(inv['F1']['restricted']);self.assertEqual(v,original)
        allowed,issues,blocked=claims.adjudicate(decisions(),inv,EVIDENCE)
        self.assertNotIn('F1',allowed);self.assertFalse(blocked)
        v['claims'][0]['attribution']='investor'
        with self.assertRaisesRegex(ValueError,'confirmed context'):claims.inventory(v,EVIDENCE)
    def test_participant_still_requires_meeting_evidence(self):
        v=fixture_claims();v['claims'][0].update(attribution='meeting_participant',evidenceIds=['C1'])
        with self.assertRaisesRegex(ValueError,'Meeting claim lacks'):claims.inventory(v,EVIDENCE)
    def test_revision_namespace_does_not_reuse_stale_claim_response(self):
        s=self.prepare();s['calls']['Investor note atomic claims']={'status':'received','result':{'old':True}}
        ask=Mock(return_value='{"new":true}')
        self.assertEqual(note.saved_call(s,'Investor note atomic claims','prompt',ask,lambda _:None,100),{'new':True})
        note.saved_call(s,'Investor note atomic claims','prompt',ask,lambda _:None,100)
        ask.assert_called_once();self.assertEqual(s['calls']['Investor note atomic claims']['result'],{'old':True})
