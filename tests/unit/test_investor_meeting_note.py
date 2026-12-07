import copy
import json
import unittest
from unittest.mock import Mock
import investor_meeting_note as n
import summary_lab

SOURCE='Question: How are costs changing? Answer: Costs are falling, but savings will be reinvested.'
CONTEXT={'ticker':'TEST','asOf':'2026-10-26','estimates':'My 2027 EPS estimate is $10, with downside from reinvestment.','conclusion':'My view is cautiously positive with policy uncertainty.','thesis':None,'benchmarkNote':'Style example, not evidence.'}
def framing():
 return {'facts':[{'id':'F1','claim':'Costs are falling with reinvestment.','period':'unspecified','scope':'costs','status':'realized','qualification':'savings reinvested','passageIds':['S1']}]}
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
  state={'generationRecipe':n.SCOPE_RECIPE,'investorContext':copy.deepcopy(CONTEXT),'parentPreviewId':'original'}
  revised=output();revised['blocks'][0]['text']='Demonstrated cost reduction; savings remain subject to reinvestment.'
  ask=Mock(side_effect=[json.dumps(framing()),json.dumps(output()),json.dumps({'findings':[]}),json.dumps(revised),json.dumps({'findings':[]})])
  n.generate(SOURCE,state,ask,lambda s:None)
  self.assertEqual(ask.call_count,5)
  self.assertIn(revised['blocks'][0]['text'],ask.call_args_list[4].args[1])
  self.assertIn(revised['blocks'][0]['text'],state['sections']['investor_note'])
  self.assertEqual(state['calls']['Investor Meeting Note']['result'],output())
  n.generate(SOURCE,state,ask,lambda s:None);self.assertEqual(ask.call_count,5)
 def test_uncertain_revision_never_repeats_draft_or_revision(self):
  state={'generationRecipe':n.SCOPE_RECIPE,'investorContext':copy.deepcopy(CONTEXT)}
  ask=Mock(side_effect=[json.dumps(framing()),json.dumps(output()),json.dumps({'findings':[]}),TimeoutError()])
  with self.assertRaises(TimeoutError):n.generate(SOURCE,state,ask,lambda s:None)
  with self.assertRaisesRegex(ValueError,'uncertain'):n.generate(SOURCE,state,ask,lambda s:None)
  self.assertEqual(ask.call_count,4)
 def test_concise_limits_and_quotes_flagged_without_truncating(self):
  r=output();r['blocks'][0]['text']=' '.join(['word']*56)+' "ordinary filler" “quite well” \'very good\' "really well"'
  note,_,issues=n.render_note(r,SOURCE,CONTEXT,concise=True)
  self.assertIn(r['blocks'][0]['text'],note)
  self.assertTrue(any('55 words' in x for x in issues))
  self.assertTrue(any('three short quotations' in x for x in issues))
 def test_bullet_markers_are_not_words_in_block_limit(self):
  r=output();r['blocks'][-1]['text']='- '+' '.join(['word']*40)+'\n- '+' '.join(['word']*40)
  note,_,issues=n.render_note(r,SOURCE,CONTEXT,concise=True)
  self.assertNotIn('7: block exceeds 80 words.',issues)
  self.assertIn(r['blocks'][-1]['text'],note)
  r['blocks'][-1]['text']+=' extra'
  _,_,issues=n.render_note(r,SOURCE,CONTEXT,concise=True)
  self.assertIn('7: block exceeds 80 words.',issues)
 def test_no_issue_audit_is_not_a_verified_defect(self):
  f={'kind':'unsupported','outputQuote':'Costs are falling','origin':'meeting','evidenceQuote':'savings will be reinvested','detail':'Minor style preference. No real issue here.'}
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
  state={'generationRecipe':n.AUDIT_RECIPE,'investorContext':copy.deepcopy(CONTEXT),'calls':calls}
  ask=Mock(side_effect=[json.dumps(output()),json.dumps({'findings':[]})])
  n.generate(SOURCE,state,ask,lambda s:None)
  self.assertEqual(ask.call_count,2)
  n.generate(SOURCE,state,ask,lambda s:None)
  self.assertEqual(ask.call_count,2)
 def test_new_recipe_flags_private_wording_without_rewriting_saved_text(self):
  r=output();r['blocks'][0]['text']='My approved view is positive. This is my proposed interpretation.'
  note,_,issues=n.render_note(r,SOURCE,CONTEXT,concise=True,strict_editorial=True)
  self.assertIn(r['blocks'][0]['text'],note)
  self.assertEqual(len([i for i in issues if 'private review language' in i]),2)
  self.assertEqual(n.public_wording_issues('The CFO expects lower costs, with pilot savings reinvested.'),[])
  self.assertTrue(n.public_wording_issues('The answer was "yes" and margins "could" rise.'))
 def test_new_policy_does_not_migrate_old_prompt_or_reuse_old_draft(self):
  captured=[]
  def ask(system,prompt,tokens):
   captured.append(prompt)
   if 'Before writing, extract' in prompt:return json.dumps(framing())
   return json.dumps({'findings':[]}) if 'Return {"findings"' in prompt else json.dumps(output())
  for recipe in (n.AUDIT_RECIPE,n.SCOPE_RECIPE):
   captured.clear();state={'generationRecipe':recipe,'investorContext':copy.deepcopy(CONTEXT),'sections':{'qa':'complete original Q&A','assessment':'original assessment'}}
   n.generate(SOURCE,state,ask,lambda s:None)
   self.assertEqual(len(captured),5 if recipe==n.SCOPE_RECIPE else 4)
   self.assertEqual(all(n.FIDELITY_CONTRACT in p for p in captured),recipe==n.SCOPE_RECIPE)
   self.assertNotIn(n.AUDIT_CALIBRATION,captured[0])
   self.assertEqual(all(n.AUDIT_CALIBRATION in p for p in captured[2:] if recipe==n.SCOPE_RECIPE),True)
   if recipe!=n.SCOPE_RECIPE:self.assertFalse(any(n.AUDIT_CALIBRATION in p for p in captured))
   self.assertEqual(state['sections']['qa'],'complete original Q&A');self.assertEqual(state['sections']['assessment'],'original assessment')
  self.assertIsNone(n.reusable_checkpoints({},'src',CONTEXT,target_recipe=n.SCOPE_RECIPE))
 def test_public_diagnostics_cover_missing_context_and_recording_language(self):
  for text in ['No approved investor stance or estimates were supplied.','His phrasing was ambiguous.','This was inferred from the recording.','The transcript says it improved.']:
   self.assertTrue(n.public_wording_issues(text),text)

 def test_framing_requires_exact_evidence_and_does_not_claim_semantic_verification(self):
  value=framing();facts=n.validate_framing(value,SOURCE)
  self.assertEqual(facts[0]['passages'][0]['text'],SOURCE);self.assertNotIn('passages',value['facts'][0])
  value['facts'][0]['passageIds']=['invented']
  with self.assertRaisesRegex(ValueError,'unknown source passage'):n.validate_framing(value,SOURCE)
 def test_bad_framing_stops_before_drafting_and_preserves_companions(self):
  value=framing();value['facts'][0]['period']=''
  state={'generationRecipe':n.SCOPE_RECIPE,'investorContext':copy.deepcopy(CONTEXT),'sections':{'qa':'all answers','assessment':'separate'}}
  ask=Mock(return_value=json.dumps(value))
  with self.assertRaisesRegex(ValueError,'period'):n.generate(SOURCE,state,ask,lambda _:None)
  self.assertEqual(ask.call_count,1);self.assertEqual(state['sections'],{'qa':'all answers','assessment':'separate'})

 def test_source_passage_index_is_lossless_and_stable(self):
  source=('Line with $1.5B and a conditional pilot.\n'*100)+'Last period.'
  rows=n.evidence_passages(source)
  self.assertEqual(''.join(r['text'] for r in rows),source)
  self.assertEqual(rows,n.evidence_passages(source))
  for r in rows:self.assertEqual(source[r['start']:r['end']],r['text'])

 def test_explicit_private_review_block_never_leaks_into_shared_note(self):
  value=output();private={'group':'private_review','text':'Unclear currency in source; verify before sharing.'};value['blocks'].append(private)
  note,ledger,issues=n.render_note(value,SOURCE,CONTEXT,strict_editorial=True)
  self.assertNotIn(private['text'],note);self.assertEqual(len(ledger),8)
  self.assertTrue(any(private['text'] in i for i in issues));self.assertEqual(value['blocks'][-1],private)
  with self.assertRaisesRegex(ValueError,'Invalid note group'):n.render_note(value,SOURCE,CONTEXT)

 def test_diagnostic_separation_never_removes_only_the_numeric_caveat(self):
  text='- **Tax:** A policy change could help cash flow. Its size was loosely described and no period was given.\n- **Scale:** Savings of $100M with no period stated.\n- **Risk:** Policy outcomes remain uncertain.'
  public,private=n.separate_review_diagnostics(text)
  self.assertIn('could help cash flow',public);self.assertIn('Policy outcomes remain uncertain',public)
  self.assertNotIn('$100M',public);self.assertTrue(any('$100M' in p for p in private))
  self.assertNotIn('loosely described',public)
 def test_diagnostic_only_block_is_not_silently_deleted(self):
  text='- **Scale:** $100M, with no period stated.'
  self.assertEqual(n.separate_review_diagnostics(text),(text,[]))

 def test_explicit_no_defect_audit_stays_private_not_a_confirmed_problem(self):
  finding={'kind':'unsupported','outputQuote':'Costs are falling','origin':'meeting','evidenceQuote':'savings will be reinvested','detail':'Attribution handled well. No defect; recorded only for context.'}
  bound,unbound=n.validate_audit({'findings':[finding]},'Costs are falling.',SOURCE,CONTEXT)
  self.assertEqual(bound,[]);self.assertEqual(unbound,[finding])

 def test_indexed_references_resolve_originals_without_mutating_model_result(self):
  result=output()
  result['blocks'][0]['references']=[{'origin':'meeting','passageId':'S1','quote':'invented quote'}]
  _,ledger,issues=n.render_note(result,SOURCE,CONTEXT,indexed_references=True)
  self.assertEqual(ledger[0]['references'][0]['quote'],SOURCE)
  self.assertEqual(ledger[0]['referenceChecks'],[True])
  self.assertEqual(result['blocks'][0]['references'][0]['quote'],'invented quote')
  result['blocks'][0]['references'][0]['passageId']='S999'
  _,ledger,issues=n.render_note(result,SOURCE,CONTEXT,indexed_references=True)
  self.assertEqual(ledger[0]['referenceChecks'],[False])
  self.assertTrue(any('unverified' in i for i in issues))

 def test_context_ids_cannot_be_cross_assigned(self):
  result=output();result['blocks'][0]['basis']='investor_context'
  result['blocks'][0]['references']=[{'origin':'C1','passageId':'C1'}]
  _,ledger,_=n.render_note(result,SOURCE,CONTEXT,indexed_references=True)
  self.assertEqual(ledger[0]['references'][0]['quote'],CONTEXT['estimates'])
  result['blocks'][0]['references'][0]['passageId']='C2'
  _,ledger,_=n.render_note(result,SOURCE,CONTEXT,indexed_references=True)
  self.assertEqual(ledger[0]['referenceChecks'],[False])

 def test_v5_removes_forecast_instruction_conflict_but_preserves_v4(self):
  for recipe in (n.SCOPE_RECIPE,n.FRAMING_RECIPE):
   ask=Mock(side_effect=[json.dumps(framing()),json.dumps(output()),json.dumps({'findings':[]}),json.dumps(output()),json.dumps({'findings':[]})])
   state={'generationRecipe':recipe,'investorContext':copy.deepcopy(CONTEXT),'sections':{'qa':'every exchange','assessment':'separate judgment'}}
   n.generate(SOURCE,state,ask,lambda _:None)
   correction=ask.call_args_list[3].args[1]
   self.assertEqual('retain the explicitly stated return expectation' in correction,recipe==n.FRAMING_RECIPE)
   self.assertEqual(n.CLAIM_CONSISTENCY in correction,recipe==n.SCOPE_RECIPE)
   self.assertEqual(ask.call_count,5)
   self.assertEqual(state['sections']['qa'],'every exchange');self.assertEqual(state['sections']['assessment'],'separate judgment')
   if recipe==n.SCOPE_RECIPE:
    for call in ask.call_args_list:self.assertIn(n.CLAIM_CONSISTENCY,call.args[1])
    self.assertNotIn('New judgments are clearly proposed interpretations',ask.call_args_list[1].args[1])

 def test_export_only_note(self):
  row={'output_mode':n.MODE,'state':{'sections':{'investor_note':'Approved context note'}}}
  self.assertIn('Investor Meeting Note',summary_lab.export_row(row)['summary'])
  with self.assertRaises(ValueError):summary_lab.export_row(row,'meeting_assessment')
if __name__=='__main__':unittest.main()
