import copy
import json
import unittest
from unittest.mock import Mock
import investor_meeting_note as n
import summary_lab

SOURCE='Question: How are costs changing? Answer: Costs are falling, but savings will be reinvested.'
CONTEXT={'ticker':'TEST','asOf':'2026-10-26','estimates':'My 2027 EPS estimate is $10, with downside from reinvestment.','conclusion':'My view is cautiously positive with policy uncertainty.','thesis':None,'benchmarkNote':'Style example, not evidence.'}
def output():
 blocks=[]
 for i,g in enumerate(['three_things']*3+['conclusion']+['detail']*3+['debates']):
  blocks.append({'id':str(i),'group':g,'heading':'Costs and reinvestment','text':'Costs are falling, but savings will be reinvested.','signal':'mixed','basis':'meeting_evidence','references':[{'origin':'meeting','quote':'Costs are falling, but savings will be reinvested.'}]})
 return {'blocks':blocks}
class NoteTests(unittest.TestCase):
 def test_context_requires_explicit_confirmation_and_date(self):
  with self.assertRaises(ValueError):n.normalize_context(CONTEXT)
  b={**CONTEXT,'confirmed':True};self.assertEqual(n.normalize_context(b)['ticker'],'TEST')
  with self.assertRaises(ValueError):n.normalize_context({**b,'asOf':'soon'})
 def test_private_ledger_and_structured_note(self):
  note,ledger,issues=n.render_note(output(),SOURCE,CONTEXT)
  self.assertIn('## Three things to know',note);self.assertIn('## Unresolved investment debates',note)
  self.assertEqual(len(ledger),8);self.assertNotIn('references',note)
 def test_wrong_source_anchor_retains_draft_with_unverified_support(self):
  r=output();r['blocks'][0]['references'][0]['quote']='Revenue is growing quickly'
  note,ledger,issues=n.render_note(r,SOURCE,CONTEXT)
  self.assertIn('Three things',note)
  self.assertEqual(ledger[0]['evidenceStatus'],'unverified_references')
  self.assertEqual(ledger[0]['referenceChecks'],[False])
  self.assertTrue(any('unverified' in x for x in issues))
  self.assertNotIn('referenceChecks',r['blocks'][0])
 def test_first_person_context_requires_context_reference(self):
  r=output();r['blocks'][0]['basis']='investor_context'
  with self.assertRaisesRegex(ValueError,'approved context'):n.render_note(r,SOURCE,CONTEXT)
  r['blocks'][0]['references']=[{'origin':'C1','quote':CONTEXT['estimates']}]
  n.render_note(r,SOURCE,CONTEXT)
 def test_missing_reference_list_preserves_unverified_draft(self):
  r=output();r['blocks'][0]['references']=[]
  note,ledger,issues=n.render_note(r,SOURCE,CONTEXT)
  self.assertIn('Costs are falling',note)
  self.assertEqual(ledger[0]['evidenceStatus'],'unverified_references')
  self.assertTrue(any('references missing' in i for i in issues))
  self.assertEqual(r['blocks'][0]['references'],[])
 def test_missing_ranked_conclusion_rejected(self):
  r=output();r['blocks'][0]['group']='detail'
  with self.assertRaises(ValueError):n.render_note(r,SOURCE,CONTEXT)
 def test_audit_rejects_invented_output_quotes_and_praise(self):
  f={'kind':'unsupported','outputQuote':'Costs are falling','origin':'meeting','evidenceQuote':'savings will be reinvested','detail':'Missing qualification'}
  valid,invalid=n.validate_audit({'findings':[f,{**f,'outputQuote':'Headcount already down 17,000'},{**f,'kind':'correct'}]},'Costs are falling.',SOURCE,CONTEXT)
  self.assertEqual(len(valid),1);self.assertEqual(len(invalid),2)
 def test_generation_reuses_saved_calls_and_preserves_companions(self):
  state={'investorContext':copy.deepcopy(CONTEXT),'parentPreviewId':'old','sections':{}}
  ask=Mock(side_effect=[json.dumps(output()),json.dumps({'findings':[]})]);save=Mock()
  n.generate(SOURCE,state,ask,save);self.assertEqual(ask.call_count,2)
  self.assertEqual(set(state['sections']),{'investor_note'});self.assertEqual(state['parentPreviewId'],'old')
  n.generate(SOURCE,state,ask,save);self.assertEqual(ask.call_count,2)
  self.assertIn('approved',ask.call_args_list[0].args[1].lower())
 def test_uncertain_call_never_repeated(self):
  state={'investorContext':CONTEXT};ask=Mock(side_effect=TimeoutError())
  with self.assertRaises(TimeoutError):n.generate(SOURCE,state,ask,lambda x:None)
  with self.assertRaisesRegex(ValueError,'uncertain'):n.generate(SOURCE,state,ask,lambda x:None)
  self.assertEqual(ask.call_count,1)
 def test_identity_context_sensitive(self):
  self.assertNotEqual(n.identity('a','source','c1'),n.identity('a','source','c2'))
  self.assertEqual(n.identity('a','source','c1'),n.identity('a','source','c1'))
 def test_recipe_versions_preserve_existing_identity(self):
  self.assertNotEqual(n.identity('a','source','c1'),n.identity('a','source','c1','old'))
 def test_revision_is_saved_and_audit_reads_revised_note(self):
  state={'generationRecipe':n.RECIPE,'investorContext':copy.deepcopy(CONTEXT),'parentPreviewId':'original'}
  revised=output();revised['blocks'][0]['text']='Demonstrated cost reduction; savings remain subject to reinvestment.'
  ask=Mock(side_effect=[json.dumps(output()),json.dumps({'findings':[]}),json.dumps(revised),json.dumps({'findings':[]})])
  n.generate(SOURCE,state,ask,lambda s:None)
  self.assertEqual(ask.call_count,4)
  self.assertIn(revised['blocks'][0]['text'],ask.call_args_list[3].args[1])
  self.assertIn(revised['blocks'][0]['text'],state['sections']['investor_note'])
  self.assertEqual(state['calls']['Investor Meeting Note']['result'],output())
  n.generate(SOURCE,state,ask,lambda s:None);self.assertEqual(ask.call_count,4)
 def test_uncertain_revision_never_repeats_draft_or_revision(self):
  state={'generationRecipe':n.RECIPE,'investorContext':copy.deepcopy(CONTEXT)}
  ask=Mock(side_effect=[json.dumps(output()),json.dumps({'findings':[]}),TimeoutError()])
  with self.assertRaises(TimeoutError):n.generate(SOURCE,state,ask,lambda s:None)
  with self.assertRaisesRegex(ValueError,'uncertain'):n.generate(SOURCE,state,ask,lambda s:None)
  self.assertEqual(ask.call_count,3)
 def test_concise_limits_and_quotes_flagged_without_truncating(self):
  r=output();r['blocks'][0]['text']=' '.join(['word']*56)+' "ordinary filler" “quite well” \'very good\' "really well"'
  note,_,issues=n.render_note(r,SOURCE,CONTEXT,concise=True)
  self.assertIn(r['blocks'][0]['text'],note)
  self.assertTrue(any('55 words' in x for x in issues))
  self.assertTrue(any('three short quotations' in x for x in issues))
 def test_no_issue_audit_is_not_a_verified_defect(self):
  f={'kind':'unsupported','outputQuote':'Costs are falling','origin':'meeting','evidenceQuote':'savings will be reinvested','detail':'Attribution appears correct. No change needed.'}
  valid,invalid=n.validate_audit({'findings':[f]},'Costs are falling.',SOURCE,CONTEXT)
  self.assertEqual(valid,[]);self.assertEqual(invalid,[f])
 def test_only_matching_complete_checkpoints_are_reused(self):
  names=('Investor Meeting Note','Investor note factual and editorial revision','Investor note evidence review')
  prior={'status':'needs_review','state':{'generationRecipe':n.PREVIOUS_RECIPE,'sourceHash':'src','investorContext':CONTEXT,'calls':{k:{'status':'received','result':{'saved':True}} for k in names}}}
  carried=n.reusable_checkpoints(prior,'src',CONTEXT)
  self.assertEqual(set(carried),set(names))
  carried[names[0]]['result']['saved']=False
  self.assertTrue(prior['state']['calls'][names[0]]['result']['saved'])
  self.assertIsNone(n.reusable_checkpoints(prior,'different',CONTEXT))
  self.assertIsNone(n.reusable_checkpoints(prior,'src',{**CONTEXT,'estimates':'changed'}))
  prior['state']['calls'][names[2]]['status']='submitted'
  self.assertIsNone(n.reusable_checkpoints(prior,'src',CONTEXT))
 def test_carried_v2_calls_only_submit_correction_and_final_review(self):
  calls={k:{'status':'received','result':v} for k,v in [('Investor Meeting Note',output()),('Investor note factual and editorial revision',output()),('Investor note evidence review',{'findings':[]})]}
  state={'generationRecipe':n.RECIPE,'investorContext':copy.deepcopy(CONTEXT),'calls':calls}
  ask=Mock(side_effect=[json.dumps(output()),json.dumps({'findings':[]})])
  n.generate(SOURCE,state,ask,lambda s:None)
  self.assertEqual(ask.call_count,2)
  n.generate(SOURCE,state,ask,lambda s:None)
  self.assertEqual(ask.call_count,2)
 def test_export_only_note(self):
  row={'output_mode':n.MODE,'state':{'sections':{'investor_note':'Approved context note'}}}
  self.assertIn('Investor Meeting Note',summary_lab.export_row(row)['summary'])
  with self.assertRaises(ValueError):summary_lab.export_row(row,'meeting_assessment')
if __name__=='__main__':unittest.main()
