import copy,json,unittest
from unittest.mock import Mock
import meeting_checks as m
import meeting_quality as q
import investor_meeting_note as api
from subscription_queue import saved_resume_state

class IndependentChecksTests(unittest.TestCase):
    def test_failed_group_does_not_discard_supported_group_and_replay_no_calls(self):
        source='Exact source evidence for good change. Exact source evidence for bad change.'
        state={'sections':{'meeting_notes':'Old good paragraph\n\nOld bad paragraph','meeting_assessment':'Separate assessment'},'qaEntries':[]}
        targets=q.correction_targets(state['sections'],[])
        patches=[dict(targetId=k,after='New '+v['before'],reason='Fix',sourceAnchor='Exact source evidence') for k,v in targets.items() if v['section']=='meeting_notes']
        state['automaticSupportingReview']={'patches':patches}
        def ask(system,prompt,tokens):
            groups=json.loads(prompt.split('GROUPS:\n')[1].split('\nBEFORE:')[0]);ids=list(groups)
            return json.dumps({'groups':[{'id':k,'sourceSupported':i==0,'coveragePreserved':True,'reason':'Independent decision'} for i,k in enumerate(ids)],'remainingIssues':['Unfixed second passage']})
        model=Mock(side_effect=ask);m._supporting_pass(source,state,model,lambda _:None,api,q)
        self.assertEqual(len(state['independentSupportingReview']['acceptedGroups']),1)
        self.assertIn('New Old good paragraph',state['sections']['meeting_notes']);self.assertNotIn('New Old bad',state['sections']['meeting_notes'])
        self.assertEqual(state['sections']['meeting_assessment'],'Separate assessment')
        m._supporting_pass(source,state,model,lambda _:None,api,q);self.assertEqual(model.call_count,1)

    def test_frozen_requirements_need_supported_links_and_cannot_expand(self):
        claims={'F1':{'restricted':False,'status':'actual','required':True},'F2':{'restricted':False,'status':'actual','required':False}}
        old={'decisions':[{'id':'F1','verdict':'supported','checks':{'evidence':True}}]}
        contract={'requirements':[{'id':'R1','required':True,'reason':'Known omission','evidenceIds':['S1']}]}
        review={'decisions':[{'id':'F2','verdict':'supported','checks':{'evidence':True}}],'coverageChecks':[{'id':'R1','covered':True,'claimIds':['F2']}],'advisoryFindings':['New optional detail']}
        result=m.merge_check(claims,old,review,{'F2':claims['F2']},contract)
        self.assertEqual(result['omissions'],[]);self.assertTrue(claims['F2']['required'])
        for change in ({'coverageChecks':[]},{'decisions':[]},{'coverageChecks':[{'id':'R2','covered':True,'claimIds':['F2']}]}):
            with self.assertRaises(ValueError):m.merge_check(claims,old,dict(review,**change),{'F2':claims['F2']},contract)
        review['decisions'][0]['verdict']='withheld'
        self.assertEqual(len(m.merge_check(claims,old,review,{'F2':claims['F2']},contract)['omissions']),1)

    def test_preserved_resume_requires_same_source_terminal_and_received_calls(self):
        row={'id':'old','status':'needs_review','source':'source','state':{'generationProvider':'codex_subscription','reviewImport':{'parentSummaryId':'parent'},'supportingComplete':True,'atomicClaims':{'F1':{}},'claimSourceCheck':{'decisions':[]},'calls':{'step':{'status':'received','raw':'original'}},'sections':{'qa_detailed':'Complete','meeting_assessment':'Separate','investor_note':'old note'}}}
        before=copy.deepcopy(row);new=saved_resume_state(row,'parent','source')
        self.assertEqual(row,before);self.assertEqual(new['sections']['qa_detailed'],'Complete');self.assertNotIn('investor_note',new['sections']);self.assertEqual(new['calls'],row['state']['calls'])
        with self.assertRaises(ValueError):saved_resume_state(row,'parent','different')
        row['state']['calls']['step']['status']='submitted'
        with self.assertRaises(ValueError):saved_resume_state(row,'parent','source')

    def test_note_curation_preserves_inventory_and_mandatory_coverage(self):
        allowed={'F'+str(i):{'required':True,'statement':'Supported fact '+str(i)} for i in range(60)};original=copy.deepcopy(allowed)
        plan={'themes':[{'title':'Theme '+str(i),'claimIds':['F'+str(i)]} for i in range(6)],'omittedDetailRationale':'Details remain in full record'}
        state={'scopedClaimReview':{'check':{'coverageChecks':[{'covered':True,'claimIds':['F0']}]}}}
        ask=Mock(return_value=json.dumps(plan));selected=m.note_selection(allowed,state,ask,lambda _:None,api)
        self.assertEqual(len(selected),6);self.assertEqual(allowed,original);self.assertEqual(len(allowed),60)
        m.note_selection(allowed,state,ask,lambda _:None,api);self.assertEqual(ask.call_count,1)
        other={'scopedClaimReview':{'check':{'coverageChecks':[{'covered':True,'claimIds':['F59']}]}}}
        with self.assertRaises(ValueError):m.note_selection(allowed,other,Mock(return_value=json.dumps(plan)),lambda _:None,api)

    def test_targeted_note_edits_leave_unflagged_words_and_links_unchanged(self):
        written={'blocks':[{'id':'B1','heading':'Safe heading','headingClaimIds':['F1'],'sentences':[{'text':'Flagged text','claimIds':['F1']},{'text':'Untouched text','claimIds':['F1']}]}]}
        state={'noteAllowedClaims':{'F1':{'evidenceIds':['S1']}}};ask=Mock(return_value=json.dumps({'edits':[{'id':'B1:0','text':'Corrected text'}]}));old=copy.deepcopy(written)
        revised=m.targeted_note_fix(written,{}, {'S1':{'text':'Source'}},['B1:0: actual defect'],state,ask,lambda _:None,api,q)
        self.assertEqual(written,old);self.assertEqual(revised['blocks'][0]['sentences'][1],old['blocks'][0]['sentences'][1]);self.assertEqual(revised['blocks'][0]['heading'],'Safe heading');self.assertEqual(revised['blocks'][0]['sentences'][0]['claimIds'],['F1'])
        bad=Mock(return_value=json.dumps({'edits':[{'id':'B1:1','text':'Unauthorized rewrite'}]}))
        with self.assertRaises(ValueError):m.targeted_note_fix(written,{}, {'S1':{'text':'Source'}},['B1:0: actual defect'],{'noteAllowedClaims':state['noteAllowedClaims']},bad,lambda _:None,api,q)

    def test_only_changed_assertions_are_rechecked_and_prior_false_stays_false(self):
        import investor_note_claims as c
        before=[{'id':'B1:0','text':'Old','claimIds':['F1']},{'id':'B1:1','text':'Unchanged','claimIds':['F1']}];after=copy.deepcopy(before);after[0]['text']='Fixed'
        def decision(i,ok):return {'id':i,'meaningPreserved':ok,'qualificationsPreserved':True,'attributionPreserved':True,'reason':'Source judgment'}
        prior={'checks':[decision('B1:0',False),decision('B1:1',False)]};ask=Mock(return_value=json.dumps({'checks':[decision('B1:0',True)]}));state={'noteAllowedClaims':{'F1':{'evidenceIds':['S1']}}}
        result=m.incremental_note_check(before,prior,after,'Fixed Unchanged',{}, {'S1':{'text':'Evidence'}},state,ask,lambda _:None,api,c,q)
        self.assertEqual(len(c.verify(result,after)),1);self.assertEqual(state['noteCheckReuse']['reusedIds'],['B1:1'])

class SourceAdjudicationTests(unittest.TestCase):
    def test_source_supported_numeric_correction_keeps_extraction_disagreement_auditable(self):
        import investor_note_claims as c
        assertions=[{'id':'B1:0','text':'Cost was 40% higher.','claimIds':['F1']}]
        claims={'F1':{'evidenceIds':['S1']}};evidence={'S1':{'text':'Cost was 40% higher.','origin':'meeting'}}
        old={'checks':[{'id':'B1:0','meaningPreserved':False,'qualificationsPreserved':True,'attributionPreserved':True,'reason':'Extracted claim omitted figure'}]}
        issue='B1:0: number not present in its linked claims: 40';state={}
        answer={'checks':[dict(old['checks'][0],meaningPreserved=True,reason='Original supports exact cost comparison')]}
        ask=Mock(return_value=json.dumps(answer))
        checked,issues=m.reconcile_note_checks(assertions,old,[issue],claims,evidence,state,ask,lambda _:None,api,c)
        self.assertEqual(issues,[]);self.assertTrue(checked['checks'][0]['meaningPreserved']);self.assertEqual(state['noteSourceAdjudication']['beforeCheck'],old)
        self.assertFalse(state['noteSourceAdjudication']['sourceTruthVerified'])

    def test_positive_model_judgment_cannot_clear_numeric_absent_from_original(self):
        import investor_note_claims as c
        a=[{'id':'B1:0','text':'Cost was 40% higher.','claimIds':['F1']}]
        checked={'checks':[{'id':'B1:0','meaningPreserved':True,'qualificationsPreserved':True,'attributionPreserved':True,'reason':'Supported'}]}
        issue='B1:0: number not present in its linked claims: 40'
        _,issues=m.reconcile_note_checks(a,checked,[issue],{'F1':{'evidenceIds':['S1']}},{'S1':{'text':'Cost was higher.'}},{},Mock(return_value=json.dumps(checked)),lambda _:None,api,c)
        self.assertEqual(issues,[issue])

class TurnContextTests(unittest.TestCase):
    def test_mid_answer_preserves_exact_named_label_without_rewriting_source(self):
        from unittest.mock import Mock
        source='Investor: Question?\nKeith: Routing options include other railroads.\nSpeaker 3: A qualification.'
        start=source.index('Routing');end=source.index('Speaker 3')+len('Speaker 3:')
        evidence={'S1':{'origin':'meeting','text':source[start:end]},'C1':{'origin':'C1','text':'Owner context'}}
        before=copy.deepcopy(evidence)
        result=m.contextual_evidence(source,evidence,Mock(evidence_passages=lambda _: [{'id':'S1','start':start,'text':source[start:end]}]))
        self.assertEqual(evidence,before)
        self.assertEqual(result['S1']['text'],source[start:end])
        turn=result['S1']['openingTurn']
        self.assertEqual(turn['label'],'Keith: ')
        self.assertEqual(source[turn['sourceStart']:turn['sourceStart']+len(turn['label'])],turn['label'])
        self.assertTrue(turn['appliesUntilNextLabel']);self.assertFalse(turn['identityInferred'])
        self.assertNotIn('openingTurn',result['C1'])

    def test_unknown_speaker_and_mismatched_evidence_cannot_inherit_named_identity(self):
        from unittest.mock import Mock
        source='Keith: Earlier answer.\nSpeaker 3: Unknown answer.'
        start=source.index('Unknown');text=source[start:]
        fake=Mock(evidence_passages=lambda _: [{'id':'S1','start':start,'text':text}])
        result=m.contextual_evidence(source,{'S1':{'origin':'meeting','text':text}},fake)
        self.assertEqual(result['S1']['openingTurn']['label'],'Speaker 3: ')
        result=m.contextual_evidence(source,{'S1':{'origin':'meeting','text':'Different source'}},fake)
        self.assertNotIn('openingTurn',result['S1'])
