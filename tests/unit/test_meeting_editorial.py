import copy,json,unittest
from unittest.mock import Mock
import meeting_editorial as e
import investor_meeting_note as api

class EditorialTests(unittest.TestCase):
    def fixture(self):
        state={'editorialPolicy':e.POLICY,'sections':{'investor_note':'Growth may reach 5% if funding holds.\n\nThe funding condition matters.','meeting_notes':'Growth may reach 5% if funding holds.','qa_detailed':'Full QA','meeting_assessment':'Separate assessment'},'qaEntries':[{'id':'Q1','detailed':'Complete'}]}
        candidate={'sections':{k:{'paragraphs':[{'id':'N1','text':'Growth may reach 5% if funding holds.'}],'coverage':[{'beforeId':p,'afterIds':['N1'],'reason':'Merged duplicate condition'} for p in e.paragraphs(state['sections'][k])]} for k in ('investor_note','meeting_notes')}}
        review={'sections':[{'key':k,'meaningPreserved':True,'materialDetailsPreserved':True,'noNewClaims':True,'editorialImproved':True,'coverageChecks':[{'beforeId':p,'preserved':True,'reason':'Exact conditional growth retained'} for p in e.paragraphs(state['sections'][k])],'issues':[]} for k in ('investor_note','meeting_notes')]}
        return state,candidate,review

    def test_independent_acceptance_preserves_protected_views_and_replay(self):
        state,candidate,review=self.fixture();original=copy.deepcopy(state)
        review['sections'][1]['materialDetailsPreserved']=False
        ask=Mock(side_effect=[json.dumps(candidate),json.dumps(review)])
        e.generate('Growth may reach 5% if funding holds.',state,ask,lambda _:None,api)
        self.assertEqual(state['editorialReview']['acceptedSections'],['investor_note'])
        self.assertEqual(state['sections']['meeting_notes'],original['sections']['meeting_notes'])
        self.assertEqual(state['qaEntries'],original['qaEntries'])
        for k in ('qa_detailed','meeting_assessment'):self.assertEqual(state['sections'][k],original['sections'][k])
        e.generate('same',state,ask,lambda _:None,api);self.assertEqual(ask.call_count,2)

    def test_missing_coverage_stops_before_review(self):
        state,candidate,review=self.fixture();candidate['sections']['investor_note']['coverage'].pop()
        ask=Mock(return_value=json.dumps(candidate))
        with self.assertRaisesRegex(ValueError,'every original'):e.generate('source',state,ask,lambda _:None,api)
        self.assertEqual(ask.call_count,1)

    def test_positive_model_cannot_approve_new_number(self):
        state,candidate,review=self.fixture();candidate['sections']['investor_note']['paragraphs'][0]['text']='Growth will reach 50%.'
        repair={'edits':[{'id':'investor_note:N1','text':'Growth will reach 50%.'}]}
        e.generate('source',state,Mock(side_effect=[json.dumps(x) for x in (candidate,review,repair,review)]),lambda _:None,api)
        self.assertNotIn('investor_note',state['editorialReview']['acceptedSections'])

    def test_missing_independent_coverage_does_not_replace_output(self):
        state,candidate,review=self.fixture();original=copy.deepcopy(state['sections']);review['sections'][0]['coverageChecks'].pop()
        with self.assertRaisesRegex(ValueError,'independent coverage'):e.generate('source',state,Mock(side_effect=[json.dumps(candidate),json.dumps(review)]),lambda _:None,api)
        self.assertEqual(state['sections'],original)

    def test_default_workflow_and_editorial_resume_skip_completed_generation(self):
        import controlled_meeting as workflow
        import subscription_queue as queue
        state,candidate,review=self.fixture()
        self.assertEqual(workflow.initial_state('hash')['editorialPolicy'],e.POLICY)
        state.update(workflowProfile=workflow.PROFILE,supportingComplete=True,investorComplete=True,generationProvider='codex_subscription',atomicClaims={'F1':{}},claimSourceCheck={'checked':True},reviewImport={'parentSummaryId':'parent'},calls={'old':{'status':'received'}})
        row={'id':'old','status':'needs_review','source':'source','state':state}
        resumed=queue.saved_resume_state(row,'parent','source',editorial_only=True)
        ask=Mock(side_effect=[json.dumps(candidate),json.dumps(review)])
        workflow.generate('source',resumed,ask,lambda _:None)
        self.assertEqual(ask.call_count,2);self.assertTrue(resumed['editorialComplete'])
        self.assertEqual(row['state'],state);self.assertEqual(resumed['qaEntries'],state['qaEntries'])

    def test_bounded_repair_keeps_unflagged_section_and_checks_again(self):
        state,candidate,review=self.fixture();failed=copy.deepcopy(review)
        failed['sections'][0]['meaningPreserved']=False
        failed['sections'][0]['coverageChecks'][0]['preserved']=False
        repair={'edits':[{'id':'investor_note:N1','text':'Growth may reach 5%, conditional on funding holding.'}]}
        ask=Mock(side_effect=[json.dumps(x) for x in (candidate,failed,repair,review)])
        e.generate('source',state,ask,lambda _:None,api)
        self.assertEqual(ask.call_count,4)
        self.assertEqual(state['editorialReview']['acceptedSections'],['investor_note','meeting_notes'])
        self.assertEqual(state['sections']['meeting_notes'],'Growth may reach 5% if funding holds.')
        self.assertEqual(state['editorialRepair']['targets'],['investor_note:N1'])
        e.generate('source',state,ask,lambda _:None,api);self.assertEqual(ask.call_count,4)

    def test_failed_repair_restores_exact_original_passage_then_checks_surrounding_edit(self):
        state,candidate,review=self.fixture();failed=copy.deepcopy(review)
        failed['sections'][0]['meaningPreserved']=False
        failed['sections'][0]['coverageChecks'][0]['preserved']=False
        repair={'edits':[{'id':'investor_note:N1','text':'Funding guarantees growth.'}]}
        ask=Mock(side_effect=[json.dumps(x) for x in (candidate,failed,repair,failed,{'sections':[review['sections'][0]]})])
        e.generate('source',state,ask,lambda _:None,api)
        self.assertEqual(ask.call_count,5)
        self.assertEqual(state['sections']['investor_note'],'Growth may reach 5% if funding holds.')
        self.assertEqual(state['editorialFallback']['method'],'exact_original_text')
        self.assertEqual(state['editorialReview']['acceptedSections'],['investor_note','meeting_notes'])

    def test_fallback_does_not_reopen_unchanged_coverage(self):
        _,_,review=self.fixture();old=review['sections'];fresh=copy.deepcopy(old[:1])
        fresh[0]['coverageChecks'][1]['preserved']=False
        fresh[0]['meaningPreserved']=False;fresh[0]['materialDetailsPreserved']=False
        merged,reused=e.merge_fallback_review(old,fresh,{'investor_note':{'P1'}})
        self.assertTrue(merged[0]['meaningPreserved']);self.assertTrue(merged[0]['materialDetailsPreserved'])
        self.assertEqual(reused,{'investor_note':['P2']})
        fresh[0]['coverageChecks'][0]['preserved']=False
        merged,_=e.merge_fallback_review(old,fresh,{'investor_note':{'P1'}})
        self.assertFalse(merged[0]['meaningPreserved'])
