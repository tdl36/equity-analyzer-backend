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
