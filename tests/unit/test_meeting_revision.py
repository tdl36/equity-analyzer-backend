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

class EditorialCorrectionTests(unittest.TestCase):
    def state(self):return {'sections':{'qa_concise':'Q01\nAnswer: a hypothetical example','meeting_assessment':'Margin floor'},'qaEntries':[{'id':'Q01','concise':'a hypothetical example'}],'calls':{'original':{'raw':'unchanged'}}}
    def body(self,s):return {'sourceHash':r.digest('It is hypothetical, not a target.'),'sectionsHash':r.digest(s['sections']),'patches':[{'section':'qa_concise','before':'a hypothetical example','after':'an illustration, not a target','reason':'Preserve conditional status','sourceAnchor':'hypothetical, not a target'}]}
    def test_preserves_receipts_and_coverage_with_stale_and_duplicate_guards(self):
        s=self.state();b=self.body(s);old=copy.deepcopy(s)
        self.assertTrue(r.editorial_corrections(s,'It is hypothetical, not a target.',b))
        self.assertFalse(r.editorial_corrections(s,'It is hypothetical, not a target.',b))
        self.assertEqual(s['calls'],old['calls']);self.assertEqual(s['qaEntries'][0]['id'],'Q01')
        self.assertIn(s['qaEntries'][0]['concise'],s['sections']['qa_concise'])
        self.assertEqual(s['sections']['meeting_assessment'],'Margin floor')
        self.assertEqual(s['editorialCorrections'][0]['beforeSections'],old['sections'])
        b=copy.deepcopy(b);b['patches'][0]['reason']='different'
        with self.assertRaisesRegex(ValueError,'Draft changed'):r.editorial_corrections(s,'It is hypothetical, not a target.',b)
    def test_failed_batch_is_atomic_and_cannot_erase_answer(self):
        s=self.state();b=self.body(s);b['patches'][0]['after']='';old=copy.deepcopy(s)
        with self.assertRaisesRegex(ValueError,'remove an answer'):r.editorial_corrections(s,'It is hypothetical, not a target.',b)
        self.assertEqual(s,old)

class ClaimCorrectionTests(unittest.TestCase):
    def state(self):
        return {'atomicClaims':claims.inventory(fixture_claims(),EVIDENCE),'claimEvidence':EVIDENCE,
                'calls':{'original':{'status':'received','result':fixture_claims()}},'supportingComplete':True,
                'investorComplete':True,'sections':{'qa_concise':'Full Q&A','meeting_assessment':'Separate assessment'}}
    def body(self,s):return {'sourceHash':r.digest('Current capex is 40 million.'),'claimsHash':r.digest(s['atomicClaims']),
        'patches':[{'id':'F1','changes':{'qualification':'Only current capex, not future spending.'},'reason':'Preserve period','sourceAnchor':'Current capex is 40'}]}
    def test_corrected_claims_need_new_check_without_rebuying_inventory_or_qa(self):
        s=self.state();old=copy.deepcopy(s);b=self.body(s)
        self.assertTrue(r.correct_claims(s,'Current capex is 40 million.',b));self.assertFalse(r.correct_claims(s,'Current capex is 40 million.',b))
        self.assertEqual(s['sections'],old['sections']);self.assertEqual(s['calls'],old['calls']);self.assertNotIn('investorComplete',s)
        ask=Mock(return_value='{"decisions":[]}')
        note.saved_call(s,'Investor note claim source check','check',ask,lambda _:None,100)
        self.assertTrue(any('correction ' in k for k in s['calls']))
    def test_cannot_drop_materiality_or_claim_approval(self):
        for changes in ({'required':False},{'supported':True},{'restricted':False}):
            s=self.state();b=self.body(s);b['patches'][0]['changes']=changes;old=copy.deepcopy(s)
            with self.assertRaises(ValueError):r.correct_claims(s,'Current capex is 40 million.',b)
            self.assertEqual(s,old)
    def test_source_bound_addition_gets_schema_checked_and_preserved(self):
        s=self.state();b=self.body(s);extra=copy.deepcopy(fixture_claims()['claims'][0]);extra['id']='F3'
        b['additions']=[{'claim':extra,'sourceAnchor':'Current capex is 40','reason':'Explicit condition'}]
        self.assertTrue(r.correct_claims(s,'Current capex is 40 million.',b));self.assertEqual(s['claimAdditions']['F3'],extra)
        s=self.state();b=self.body(s);extra['evidenceIds']=['missing'];b['additions']=[{'claim':extra,'sourceAnchor':'Current capex is 40','reason':'Explicit condition'}]
        with self.assertRaisesRegex(ValueError,'unknown evidence'):r.correct_claims(s,'Current capex is 40 million.',b)

class IncrementalSourceCheckTests(unittest.TestCase):
    def test_reuses_only_identical_claims_and_never_upgrades_prior_failures(self):
        before=claims.inventory(fixture_claims(),EVIDENCE);checked=decisions();checked['decisions'][0]['checks']['scope']=False
        current=copy.deepcopy(before);current['F2']['qualification']='Target remains conditional.'
        changed,reused,omissions=claims.incremental_check({'beforeClaims':before,'beforeCheck':checked,'beforeCheckedClaimsHash':r.digest(before)},current,EVIDENCE)
        self.assertEqual(set(changed),{'F2'});self.assertEqual(set(reused),{'F1'});self.assertFalse(reused['F1']['checks']['scope'])
        changed,reused,_=claims.incremental_check({'beforeClaims':before,'beforeCheck':{'decisions':[],'omissions':[]},'beforeCheckedClaimsHash':r.digest(before)},current,EVIDENCE)
        self.assertEqual(changed,current);self.assertEqual(reused,{})
    def test_live_path_reuses_unchanged_decisions_and_purchases_only_changed_check_and_writer(self):
        from test_investor_note_claims import SOURCE,CONTEXT,draft,final
        s={'generationRecipe':note.RECIPE,'investorContext':copy.deepcopy(CONTEXT),'sections':{}}
        note.generate(SOURCE,s,Mock(side_effect=[json.dumps(v) for v in [fixture_claims(),decisions(),draft(),final()]]),lambda _:None)
        s['investorComplete']=True
        body={'sourceHash':r.digest(SOURCE),'claimsHash':r.digest(s['atomicClaims']),
              'patches':[{'id':'F1','changes':{'qualification':'Current period only.'},'reason':'Preserve period','sourceAnchor':'Current capex is 40'}]}
        r.correct_claims(s,SOURCE,body)
        check=decisions();check['decisions']=check['decisions'][:1]
        ask=Mock(side_effect=[json.dumps(v) for v in [check,draft(),final()]])
        note.generate(SOURCE,s,ask,lambda _:None)
        self.assertEqual(ask.call_count,3)
        self.assertEqual(s['claimSourceCheckReuse']['unchangedClaimIds'],['F2'])
        self.assertEqual(s['claimSourceCheckReuse']['checkedClaimIds'],['F1'])
        self.assertEqual(len(s['claimSourceCheck']['decisions']),2)
