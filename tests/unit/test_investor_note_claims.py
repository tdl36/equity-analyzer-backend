import copy
import json
import unittest
from unittest.mock import Mock
import investor_meeting_note as api
import investor_note_claims as c

SOURCE='Current capex is 40 million. Next year, the AI share is 80 percent; this is a target. SOURCE_ONLY_MARKER'
CONTEXT={'asOf':'2026-10-26','estimates':'My EPS estimate is 10.','conclusion':'Cautiously positive.','benchmarkNote':'BENCHMARK_ONLY_PRIVATE_FACT','thesis':None}
EVIDENCE={'S1':{'origin':'meeting','text':SOURCE},'C1':{'origin':'C1','text':CONTEXT['estimates']}}

def claims():
 return {'claims':[
  {'id':'F1','statement':'Current capex is 40 million.','subject':'company','metric':'capex','value':'40','unit':'million','period':'current year','status':'actual','attribution':'management','qualification':'none','required':True,'restricted':False,'evidenceIds':['S1'],'conflictsWith':[]},
  {'id':'F2','statement':'Next year AI share target is 80 percent.','subject':'company','metric':'AI share of capex','value':'80','unit':'percent','period':'next year','status':'target','attribution':'management','qualification':'target, not achieved','required':True,'restricted':False,'evidenceIds':['S1'],'conflictsWith':[]}]}

def decisions():
 return {'decisions':[{'id':x['id'],'verdict':'supported','checks':dict.fromkeys(c.DIMENSIONS,True),'reason':'Single period, population and status match original.','evidenceIds':['S1']} for x in claims()['claims']], 'omissions':[]}

def draft():
 return {'blocks':[{'id':'B'+str(i),'group':g,'heading':'Spending and future AI mix','headingClaimIds':['F1','F2'],'signal':'mixed',
 'sentences':[{'text':'Current capex is 40 million.','claimIds':['F1']},{'text':'Next year AI share target is 80 percent, not achieved.','claimIds':['F2']}]} for i,g in enumerate(['three_things']*3+['conclusion']+['detail']*5+['debates'])]}

def final():
 return {'checks':[{'id':b['id']+':'+suffix,'meaningPreserved':True,'qualificationsPreserved':True,'attributionPreserved':True,'reason':'Periods and status preserved.'} for b in draft()['blocks'] for suffix in ['heading','0','1']]}

class ControlledClaimsTests(unittest.TestCase):
 def state(self):return {'generationRecipe':api.RECIPE,'investorContext':copy.deepcopy(CONTEXT),'parentPreviewId':'original','sections':{'qa':'every original exchange','assessment':'separate original judgment'}}
 def test_named_reported_opinion_preserves_secondary_attribution_and_prose(self):
  raw=claims();r=raw['claims'][0];r.update(statement='Jim sees an advantage, according to management.',status='opinion',attribution='Jim, as reported by management',qualification='Jim was reported by another participant.')
  evidence=copy.deepcopy(EVIDENCE);evidence['S1']['text']='Management said Jim sees an advantage.'
  original=copy.deepcopy(raw);bound=c.inventory(raw,evidence)['F1']
  self.assertEqual(bound['attribution'],'management');self.assertEqual(bound['reportedAttribution'],original['claims'][0]['attribution'])
  self.assertEqual(bound['statement'],r['statement']);self.assertEqual(bound['qualification'],r['qualification']);self.assertEqual(raw,original)
 def test_reported_name_requires_evidence_and_explicit_secondhand_opinion(self):
  for change in ['no evidence','not opinion','no disclosure','not named']:
   raw=claims();r=raw['claims'][0];r.update(statement='Jim sees an advantage, according to management.',status='opinion',attribution='Jim, as reported by management',qualification='Reported view.')
   evidence=copy.deepcopy(EVIDENCE);evidence['S1']['text']='Management said Jim sees an advantage.'
   if change=='no evidence':evidence['S1']['text']='No named view.'
   if change=='not opinion':r['status']='actual'
   if change=='no disclosure':r['statement']='Jim sees an advantage.';r['qualification']='none'
   if change=='not named':r['statement']='An advantage exists, according to management.'
   with self.assertRaises(ValueError):c.inventory(raw,evidence)

 def test_four_stages_writer_sees_only_checked_claims_and_no_rewrite(self):
  state=self.state();ask=Mock(side_effect=[json.dumps(v) for v in [claims(),decisions(),draft(),final()]])
  api.generate(SOURCE,state,ask,lambda _:None)
  self.assertEqual(ask.call_count,4)
  writer=ask.call_args_list[2].args[1]
  self.assertNotIn('SOURCE_ONLY_MARKER',writer);self.assertNotIn('BENCHMARK_ONLY_PRIVATE_FACT',writer)
  self.assertNotIn('evidenceIds',writer);self.assertIn('target, not achieved',writer)
  self.assertFalse(state['qualityGate']['investorAccepted']);self.assertFalse(state['qualityGate']['sourceTruthVerified'])
  self.assertEqual(state['sections']['qa'],'every original exchange');self.assertEqual(state['sections']['assessment'],'separate original judgment')
  self.assertEqual(state['parentPreviewId'],'original')
  api.generate(SOURCE,state,ask,lambda _:None);self.assertEqual(ask.call_count,4)
 def test_uncertain_source_check_never_repeats_paid_call(self):
  state=self.state();ask=Mock(side_effect=[json.dumps(claims()),TimeoutError()])
  with self.assertRaises(TimeoutError):api.generate(SOURCE,state,ask,lambda _:None)
  with self.assertRaisesRegex(ValueError,'uncertain'):api.generate(SOURCE,state,ask,lambda _:None)
  self.assertEqual(ask.call_count,2)
 def test_changed_source_or_context_cannot_resume_frozen_claims(self):
  state=self.state();ask=Mock(side_effect=TimeoutError())
  with self.assertRaises(TimeoutError):api.generate(SOURCE,state,ask,lambda _:None)
  with self.assertRaisesRegex(ValueError,'Frozen'):api.generate(SOURCE+' changed',state,ask,lambda _:None)
  state['investorContext']['estimates']='new view'
  with self.assertRaisesRegex(ValueError,'Frozen'):api.generate(SOURCE,state,ask,lambda _:None)
  self.assertEqual(ask.call_count,1)
 def test_unsupported_material_claim_stops_before_writer(self):
  d=decisions();d['decisions'][1]['checks']['period']=False
  state=self.state();ask=Mock(side_effect=[json.dumps(claims()),json.dumps(d)])
  api.generate(SOURCE,state,ask,lambda _:None)
  self.assertEqual(ask.call_count,2);self.assertTrue(state['qualityGate']['writingBlocked'])
  self.assertEqual(state['reviewStatus'],'needs_review');self.assertNotIn('investor_note',state['sections'])
 def test_missing_material_source_point_stops_before_writer(self):
  d=decisions();d['omissions']=[{'required':True,'reason':'Material offset not captured.','evidenceIds':['S1']}]
  state=self.state();ask=Mock(side_effect=[json.dumps(claims()),json.dumps(d)])
  api.generate(SOURCE,state,ask,lambda _:None)
  self.assertEqual(ask.call_count,2);self.assertTrue(state['qualityGate']['writingBlocked'])
 def test_restricted_claim_cannot_be_sent_to_writer_even_if_model_passes(self):
  v=claims();v['claims'][1]['restricted']=True
  inv=c.inventory(v,EVIDENCE);allowed,issues,blocked=c.adjudicate(decisions(),inv,EVIDENCE)
  self.assertNotIn('F2',allowed);self.assertFalse(blocked)
  with self.assertRaises(ValueError):c.bind_blocks(draft(),allowed,EVIDENCE)
 def test_source_review_observation_never_reaches_writer(self):
  v=claims();v['claims'][1].update(attribution='source review',subject='private_review',status='opinion',required=False,restricted=True)
  original=copy.deepcopy(v);inv=c.inventory(v,EVIDENCE)
  self.assertEqual(v,original);self.assertEqual(inv['F2']['attribution'],'source_review')
  allowed,_,blocked=c.adjudicate(decisions(),inv,EVIDENCE)
  self.assertNotIn('F2',allowed);self.assertFalse(blocked)
  for field,value in [('restricted',False),('required',True),('subject','company'),('status','actual'),('conflictsWith',['F1'])]:
   changed=copy.deepcopy(v);changed['claims'][1][field]=value
   with self.assertRaisesRegex(ValueError,'private'):c.inventory(changed,EVIDENCE)
 def test_unresolved_conflict_cannot_be_silently_passed(self):
  v=claims();v['claims'][0]['conflictsWith']=['F2']
  allowed,issues,blocked=c.adjudicate(decisions(),c.inventory(v,EVIDENCE),EVIDENCE)
  self.assertTrue(blocked);self.assertNotIn('F1',allowed);self.assertNotIn('F2',allowed)
 def test_exact_passage_is_not_sufficient_without_complete_dimension_review(self):
  d=decisions();d['decisions'][0]['checks'].pop('scope')
  with self.assertRaisesRegex(ValueError,'dimensions'):c.adjudicate(d,c.inventory(claims(),EVIDENCE),EVIDENCE)
  d=decisions();d['decisions'].pop()
  with self.assertRaisesRegex(ValueError,'every extracted'):c.adjudicate(d,c.inventory(claims(),EVIDENCE),EVIDENCE)
 def test_rejects_invented_evidence_and_wrong_context_attribution(self):
  v=claims();v['claims'][0]['evidenceIds']=['S999']
  with self.assertRaises(ValueError):c.inventory(v,EVIDENCE)
  v=claims();v['claims'][0]['attribution']='investor'
  with self.assertRaisesRegex(ValueError,'confirmed context'):c.inventory(v,EVIDENCE)
 def test_new_number_cannot_borrow_support_from_an_unlinked_claim(self):
  v=draft();v['blocks'][0]['sentences'][0]['text']='Current capex is 80 million.'
  _,_,issues,_=c.bind_blocks(v,c.inventory(claims(),EVIDENCE),EVIDENCE)
  self.assertTrue(any('number not present' in x for x in issues))
 def test_heading_only_does_not_count_as_required_body_coverage(self):
  v=draft()
  for b in v['blocks']:b['sentences']=b['sentences'][:1]
  _,_,issues,missing=c.bind_blocks(v,c.inventory(claims(),EVIDENCE),EVIDENCE)
  self.assertEqual(missing,['F2'])
 def test_every_heading_and_sentence_is_reviewed(self):
  _,assertions,_,_=c.bind_blocks(draft(),c.inventory(claims(),EVIDENCE),EVIDENCE)
  v=final();v['checks'].pop()
  with self.assertRaisesRegex(ValueError,'omitted'):c.verify(v,assertions)
  v=final();v['checks'][0]['meaningPreserved']=False
  self.assertEqual(len(c.verify(v,assertions)),1)
 def test_failed_final_check_retains_draft_without_buying_rewrite(self):
  v=final();v['checks'][0]['qualificationsPreserved']=False
  state=self.state();ask=Mock(side_effect=[json.dumps(x) for x in [claims(),decisions(),draft(),v]])
  api.generate(SOURCE,state,ask,lambda _:None)
  self.assertEqual(ask.call_count,4);self.assertIn('investor_note',state['sections'])
  self.assertEqual(state['reviewStatus'],'needs_review');self.assertFalse(state['qualityGate']['modelConsistencyClean'])
 def test_old_recipe_identity_is_distinct(self):
  self.assertNotEqual(api.identity('s','h','c',api.RECIPE),api.identity('s','h','c',api.SCOPE_RECIPE))

 def test_comparison_reuses_same_claims_but_never_old_drafts(self):
  state=self.state();ask=Mock(side_effect=[json.dumps(v) for v in [claims(),decisions(),draft(),final()]])
  api.generate(SOURCE,state,ask,lambda _:None)
  reused=c.reusable_claim_calls(state,SOURCE,CONTEXT,api)
  self.assertEqual(len(reused),2)
  target=self.state();target['calls']=reused
  writer=Mock(side_effect=[json.dumps(draft()),json.dumps(final())])
  api.generate(SOURCE,target,writer,lambda _:None)
  self.assertEqual(writer.call_count,2);self.assertEqual(state['allowedClaimsHash'],target['allowedClaimsHash'])
  with self.assertRaises(ValueError):c.reusable_claim_calls(state,SOURCE+' changed',CONTEXT,api)
  state['calls']['Investor note claim source check']['status']='submitted'
  with self.assertRaises(ValueError):c.reusable_claim_calls(state,SOURCE,CONTEXT,api)

class AtomicSplitCapacityTests(unittest.TestCase):
    def test_bounded_split_inventory_preserves_all_children(self):
        base=claims()['claims'][0]
        import copy
        from investor_note_claims import inventory, MAX_CLAIMS
        evidence={ident:{'text':'Original source evidence','origin':'meeting'} for ident in base['evidenceIds']}
        rows=[]
        for i in range(MAX_CLAIMS):
            row=copy.deepcopy(base);row['id']='F'+str(i);row['conflictsWith']=[];row['attribution']='management';rows.append(row)
        self.assertEqual(len(inventory({'claims':rows},evidence)),MAX_CLAIMS)
        rows.append(dict(rows[0],id='overflow'))
        with self.assertRaises(ValueError):inventory({'claims':rows},evidence)

    def test_unclear_private_diagnostics_never_enter_allowed_claims(self):
        import copy
        from investor_note_claims import inventory, adjudicate, DIMENSIONS
        row=copy.deepcopy(claims()['claims'][0]);row.update(subject='private_review',status='unclear',attribution='source_review',required=False,restricted=True,conflictsWith=[])
        evidence={ident:{'text':'Original source evidence','origin':'meeting'} for ident in row['evidenceIds']}
        rows=inventory({'claims':[row]},evidence)
        check={'decisions':[{'id':row['id'],'verdict':'supported','checks':{k:True for k in DIMENSIONS},'reason':'Private ambiguity','evidenceIds':row['evidenceIds']}],'omissions':[]}
        allowed,issues,blocked=adjudicate(check,rows,evidence)
        self.assertEqual(allowed,{})
        for change in ({'required':True},{'restricted':False},{'status':'actual'}):
            with self.assertRaises(ValueError):inventory({'claims':[dict(row,**change)]},evidence)
