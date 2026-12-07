"""Synthetic regression checks; no provider, production or database calls."""
import copy
import json
import unittest
from unittest.mock import Mock
import meeting_quality as q
import investor_meeting_note as api
import investor_note_claims as c
import controlled_meeting
from test_investor_note_claims import SOURCE, CONTEXT, claims, decisions, draft, final


def invoke(values):
    return Mock(side_effect=[json.dumps(x) if isinstance(x,dict) else x for x in values])


class AutomaticNoteQualityTests(unittest.TestCase):
    def state(self):
        return {'automaticQualityPolicy':'source-correction-v2','generationRecipe':api.RECIPE,
                'investorContext':copy.deepcopy(CONTEXT),'sections':{'qa_detailed':'Every exchange','meeting_assessment':'Separate assessment'}}

    def test_new_jobs_opt_in_old_frozen_jobs_do_not(self):
        self.assertTrue(q.enabled(controlled_meeting.initial_state('source')))
        self.assertFalse(q.enabled({'generationRecipe':api.RECIPE}))

    def test_hum_wording_regressions_trigger_review_without_rewriting_facts(self):
        for text in ('Source-Based Synthesis', 'The final outcome will always be less adverse.',
                     'A long-run margin floor', 'Will specific metrics ever be disclosed?'):
            self.assertTrue(q.wording_findings(text),text)
        self.assertEqual(q.wording_findings('The CFO expects a less adverse outcome. The required return is not assured.'),[])

    def test_clean_note_needs_no_extra_calls_and_checker_sees_original(self):
        s=self.state();ask=invoke([claims(),decisions(),draft(),final()])
        api.generate(SOURCE,s,ask,lambda _:None)
        self.assertEqual(ask.call_count,4)
        self.assertIn('SOURCE_ONLY_MARKER',ask.call_args_list[-1].args[1])
        self.assertNotIn('SOURCE_ONLY_MARKER',ask.call_args_list[2].args[1])
        self.assertFalse(s['automaticNoteReview']['correctionApplied'])
        self.assertFalse(s['qualityGate']['investorAccepted'])

    def test_omitted_required_claim_is_automatically_restored_then_checked(self):
        bad=draft()
        for b in bad['blocks']:b['sentences']=b['sentences'][:1]
        checked=final();checked['checks']=[x for x in checked['checks'] if not x['id'].endswith(':1')]
        s=self.state();ask=invoke([claims(),decisions(),bad,checked,draft(),final()]);snapshots=[]
        api.generate(SOURCE,s,ask,lambda x:snapshots.append(copy.deepcopy(x)))
        self.assertEqual(ask.call_count,6)
        self.assertTrue(s['qualityGate']['requiredClaimsPresent'])
        self.assertTrue(s['automaticNoteReview']['correctionApplied'])
        self.assertEqual(s['sections']['qa_detailed'],'Every exchange')
        self.assertEqual(s['sections']['meeting_assessment'],'Separate assessment')
        self.assertTrue(all('investor_note' not in x['sections'] for x in snapshots[:-1]))
        api.generate(SOURCE,s,ask,lambda _:None)
        self.assertEqual(ask.call_count,6)

    def test_failed_attribution_repaired_once_and_residual_issue_not_hidden(self):
        bad=final();bad['checks'][0].update(attributionPreserved=False,reason='A regulatory expectation was rendered as certainty.')
        s=self.state();ask=invoke([claims(),decisions(),draft(),bad,draft(),bad])
        api.generate(SOURCE,s,ask,lambda _:None)
        self.assertEqual(ask.call_count,6)
        self.assertFalse(s['qualityGate']['modelConsistencyClean'])
        self.assertEqual(s['reviewStatus'],'needs_review')
        self.assertTrue(s['automaticNoteReview']['remainingFindings'])

    def test_long_block_triggers_revision_even_if_checker_passes(self):
        bad=draft();bad['blocks'][0]['sentences'][0]['text']='Current capex is 40 million. '+('Spending remains current. '*25)
        s=self.state();ask=invoke([claims(),decisions(),bad,final(),draft(),final()])
        api.generate(SOURCE,s,ask,lambda _:None)
        self.assertIn('block exceeds',json.dumps(s['automaticNoteCorrection']['findings']))
        self.assertEqual(s['automaticNoteReview']['remainingFindings'],[])

    def test_ambiguous_correction_call_is_never_retried_or_published(self):
        bad=final();bad['checks'][0]['meaningPreserved']=False
        s=self.state();ask=invoke([claims(),decisions(),draft(),bad,TimeoutError()])
        with self.assertRaises(TimeoutError):api.generate(SOURCE,s,ask,lambda _:None)
        self.assertNotIn('investor_note',s['sections'])
        with self.assertRaisesRegex(ValueError,'uncertain'):api.generate(SOURCE,s,ask,lambda _:None)
        self.assertEqual(ask.call_count,5)

    def test_claim_correction_is_rechecked_before_writer_and_keeps_receipts(self):
        bad=decisions();bad['decisions'][1]['checks']['period']=False
        s=self.state();ask=invoke([claims(),bad,claims(),decisions(),draft(),final()])
        api.generate(SOURCE,s,ask,lambda _:None)
        self.assertEqual(ask.call_count,6)
        self.assertEqual(s['calls']['Investor note claim source check']['result'],bad)
        self.assertFalse(s['qualityGate']['writingBlocked'])

    def test_correction_cannot_remove_claim_or_weaken_materiality(self):
        for change in ('drop','demote','unrestrict'):
            original=claims();repair=claims()
            if change=='drop':repair['claims'].pop()
            if change=='demote':repair['claims'][0]['required']=False
            if change=='unrestrict':original['claims'][0]['restricted']=True
            s=self.state();ask=invoke([repair])
            with self.assertRaises(ValueError):
                q.fix_claims(original,decisions(),{'S1':{'origin':'meeting','text':SOURCE}},s,ask,lambda _:None,api,c)
            self.assertEqual(ask.call_count,1)

    def test_malformed_source_check_uses_bounded_correction_not_unknown_claim(self):
        bad=decisions();extra=copy.deepcopy(bad['decisions'][0]);extra['id']='unknown_revisit'
        bad['decisions'].append(extra)
        s=self.state();ask=invoke([claims(),bad,claims(),decisions(),draft(),final()])
        api.generate(SOURCE,s,ask,lambda _:None)
        self.assertEqual(ask.call_count,6)
        self.assertFalse(s['qualityGate']['writingBlocked'])
        self.assertNotIn('unknown_revisit',s['allowedClaims'])
        self.assertIn('initial',s['claimCheckSchemaFailures'])
        self.assertEqual(s['calls']['Investor note claim source check']['result'],bad)
        api.generate(SOURCE,s,ask,lambda _:None)
        self.assertEqual(ask.call_count,6)

    def test_malformed_recheck_withholds_note_without_another_repair(self):
        for kind in ('missing','duplicate','unknown'):
            bad=decisions()
            if kind=='missing':bad['decisions'].pop()
            elif kind=='duplicate':bad['decisions'].append(copy.deepcopy(bad['decisions'][0]))
            else:bad['decisions'][0]['id']='unknown'
            s=self.state();ask=invoke([claims(),bad,claims(),bad])
            api.generate(SOURCE,s,ask,lambda _:None)
            self.assertEqual(ask.call_count,4)
            self.assertTrue(s['qualityGate']['writingBlocked'])
            self.assertFalse(s['qualityGate']['sourceCheckedByModel'])
            self.assertFalse(s['allowedClaims'])
            self.assertNotIn('investor_note',s['sections'])
            api.generate(SOURCE,s,ask,lambda _:None)
            self.assertEqual(ask.call_count,4)

    def test_claims_still_unsupported_after_recheck_do_not_buy_writer(self):
        bad=decisions();bad['decisions'][0]['checks']['evidence']=False
        s=self.state();ask=invoke([claims(),bad,claims(),bad])
        api.generate(SOURCE,s,ask,lambda _:None)
        self.assertEqual(ask.call_count,4)
        self.assertNotIn('investor_note',s['sections'])
        self.assertTrue(s['qualityGate']['writingBlocked'])


class SupportingQualityTests(unittest.TestCase):
    source='A partial month of data is available. This is not full-month data.'
    def state(self):
        return {'sections':{'qa_concise':'Q01\nFull-month data is available.','qa_detailed':'Q01\nPartial-month data is available.','qa_working':'Q01\nPartial month only.','meeting_assessment':'A separate assessment.'},
                'qaEntries':[{'id':'Q01','question':'How much data?','concise':'Full-month data is available.','detailed':'Partial-month data is available.','working':'Partial month only.'}],
                'supportingIssues':['Period qualification lost.']}
    def patches(self):
        return {'patches':[{'section':'qa_concise','before':'Full-month data is available.','after':'Partial-month data is available.',
                           'reason':'Preserve partial period.','sourceAnchor':'A partial month of data is available.'}],'unresolved':[]}
    def review(self):return {'issues':[],'coveragePreserved':True,'assessmentSeparate':True}

    def test_addressed_patch_preserves_markdown_and_canonical_answers(self):
        s=self.state();targets=q.correction_targets(s['sections'],s['qaEntries'])
        ident=next(k for k,v in targets.items() if v['section']=='qa_concise')
        patch=self.patches();patch['patches'][0].pop('section');patch['patches'][0].pop('before')
        patch['patches'][0]['targetId']=ident
        original=copy.deepcopy(patch)
        q.supporting(self.source,s,invoke([patch,self.review()]),lambda _:None,api)
        self.assertEqual(s['qaEntries'][0]['concise'],'Partial-month data is available.')
        self.assertEqual(s['qaEntries'][0]['question'],'How much data?')
        self.assertEqual(s['sections']['meeting_assessment'],'A separate assessment.')
        self.assertEqual(s['calls']['Automatic supporting corrections']['result'],original)

    def test_unknown_or_conflicting_address_never_changes_content(self):
        s=self.state();targets=q.correction_targets(s['sections'],s['qaEntries'])
        ident=next(iter(targets))
        for patch in ({'targetId':[]}, {'targetId':'unknown'}, {'targetId':ident,'before':'wrong'}, {'targetId':ident,'section':'wrong'}):
            with self.assertRaises(ValueError):q.resolve_correction_target(patch,targets)

    def test_duplicate_targets_omitted_and_content_changes_change_address(self):
        self.assertEqual(q.correction_targets({'meeting_notes':'Same\n\nSame'},[]),{})
        a=q.correction_targets({'meeting_notes':'**Margin.** Partial period.'},[])
        b=q.correction_targets({'meeting_notes':'**Margin.** Full period.'},[])
        self.assertFalse(set(a)&set(b))
        self.assertEqual(next(iter(a.values()))['before'],'**Margin.** Partial period.')

    def test_exact_correction_updates_canonical_answer_and_preserves_every_view(self):
        s=self.state();before=copy.deepcopy(s);ask=invoke([self.patches(),self.review()])
        q.supporting(self.source,s,ask,lambda _:None,api)
        self.assertEqual(s['qaEntries'][0]['id'],'Q01')
        self.assertEqual(s['qaEntries'][0]['question'],before['qaEntries'][0]['question'])
        self.assertEqual(s['qaEntries'][0]['concise'],'Partial-month data is available.')
        for key in ('qa_detailed','qa_working','meeting_assessment'):
            self.assertEqual(s['sections'][key],before['sections'][key])
        q.supporting(self.source,s,ask,lambda _:None,api);self.assertEqual(ask.call_count,2)
        self.assertNotIn('editorialCorrections',s) # automated, not falsely labeled human review

    def test_recheck_prevents_loss_of_coverage_or_separate_assessment(self):
        for flag in ('coveragePreserved','assessmentSeparate'):
            s=self.state();before=copy.deepcopy(s);review=self.review();review[flag]=False
            q.supporting(self.source,s,invoke([self.patches(),review]),lambda _:None,api)
            self.assertEqual(s['sections'],before['sections'])
            self.assertFalse(s['automaticSupportingReview']['applied'])
            self.assertIn('withheld',s['supportingIssues'][-1])

    def test_cannot_remove_answer_or_patch_unknown_source(self):
        for field,value in [('after',''),('sourceAnchor','invented evidence')]:
            s=self.state();before=copy.deepcopy(s);patch=self.patches();patch['patches'][0][field]=value
            q.supporting(self.source,s,invoke([patch,self.review()]),lambda _:None,api)
            self.assertEqual(s['sections'],before['sections'])
            self.assertEqual(len(s['automaticSupportingReview']['rejectedPatches']),1)
            self.assertTrue(any('withheld' in x for x in s['supportingIssues']))

    def test_bad_patch_does_not_discard_valid_patch_or_hide_failure(self):
        s=self.state();patch=self.patches();bad=copy.deepcopy(patch['patches'][0])
        bad['before']='Nonexistent target'
        patch['patches'].insert(0,bad)
        ask=invoke([patch,self.review()])
        q.supporting(self.source,s,ask,lambda _:None,api)
        self.assertEqual(s['qaEntries'][0]['concise'],'Partial-month data is available.')
        self.assertEqual(s['sections']['meeting_assessment'],'A separate assessment.')
        self.assertEqual(len(s['automaticSupportingReview']['appliedPatches']),1)
        self.assertEqual(s['automaticSupportingReview']['rejectedPatches'][0]['index'],0)
        self.assertEqual(s['calls']['Automatic supporting corrections']['result'],patch)
        self.assertTrue(any('withheld' in x for x in s['supportingIssues']))
        q.supporting(self.source,s,ask,lambda _:None,api)
        self.assertEqual(ask.call_count,2)

    def test_question_edit_is_quarantined_and_later_answer_edit_can_apply(self):
        s=self.state();patch=self.patches();bad=copy.deepcopy(patch['patches'][0])
        bad.update(before='Q01',after='Q02')
        patch['patches'].insert(0,bad)
        q.supporting(self.source,s,invoke([patch,self.review()]),lambda _:None,api)
        self.assertEqual(s['qaEntries'][0]['id'],'Q01')
        self.assertTrue(s['sections']['qa_concise'].startswith('Q01'))
        self.assertEqual(len(s['automaticSupportingReview']['rejectedPatches']),1)

    def test_changed_input_cannot_reuse_correction_receipt(self):
        s=self.state();ask=invoke([self.patches(),TimeoutError()])
        with self.assertRaises(TimeoutError):q.supporting(self.source,s,ask,lambda _:None,api)
        with self.assertRaisesRegex(ValueError,'inputs changed'):
            q.supporting(self.source+' New fact.',s,ask,lambda _:None,api)
        self.assertEqual(ask.call_count,2)

    def test_interrupted_recheck_keeps_before_and_never_repeats_call(self):
        s=self.state();before=copy.deepcopy(s);ask=invoke([self.patches(),TimeoutError()])
        with self.assertRaises(TimeoutError):q.supporting(self.source,s,ask,lambda _:None,api)
        self.assertEqual(s['sections'],before['sections'])
        with self.assertRaisesRegex(ValueError,'uncertain'):q.supporting(self.source,s,ask,lambda _:None,api)
        self.assertEqual(ask.call_count,2)

class QuestionCorrectionTests(unittest.TestCase):
    def state(self):
        entries=[{'id':'Q1','question':'Invented operating position?','concise':'Possibly.','detailed':'Possibly, subject to conditions.','working':'Possible; conditional.'}]
        return {'qaEntries':entries,'sections':{'qa_concise':'old','qa_detailed':'old','qa_working':'old','meeting_assessment':'Keep separate'}}

    def test_question_repair_preserves_all_answers_and_updates_every_view(self):
        s=self.state();old=copy.deepcopy(s['qaEntries']);target=next(v for v in q.correction_targets(s['sections'],old).values() if v['section']=='qa_question')
        q.apply_question_correction(s,'Maybe not, but can they stay?',dict(target,after='Can they stay?',reason='Referent not established',sourceAnchor='but can they stay?'))
        for view,key in [('concise','qa_concise'),('detailed','qa_detailed'),('working','qa_working')]:
            self.assertEqual(s['qaEntries'][0][view],old[0][view]);self.assertIn('**Q:** Can they stay?',s['sections'][key]);self.assertIn(old[0][view],s['sections'][key])
        self.assertEqual(s['sections']['meeting_assessment'],'Keep separate')
        self.assertEqual(s['qaEntries'][0]['id'],'Q1')

    def test_stale_or_unsupported_question_edit_rejected(self):
        for changes in ({'before':'wrong'},{'sourceAnchor':'not in original'},{'after':''}):
            s=self.state();before=copy.deepcopy(s)
            patch=dict(section='qa_question',exchangeId='Q1',before='Invented operating position?',after='Can they stay?',reason='Unclear referent',sourceAnchor='but can they stay?');patch.update(changes)
            with self.assertRaises(ValueError):q.apply_question_correction(s,'Maybe not, but can they stay?',patch)
            self.assertEqual(s,before)

    def test_length_checks_do_not_truncate_complete_qa(self):
        sections={'qa_detailed':'word '*30000,'meeting_assessment':'word '*651,'followup_questions':'word '*351}
        before=copy.deepcopy(sections);findings=q.length_findings(sections)
        self.assertEqual(len(findings),2);self.assertEqual(sections,before)
