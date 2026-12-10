import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import direct_meeting_candidate as m

SOURCE='Question about margins? Management expects margins to improve, subject to demand. Closing investor speculation.'
def package():
 return {'sections':{k:'Useful section with a qualification.' for k in m.REQUIRED},'qaEntries':[{'id':'Q01','question':'What about margins?','concise':'Could improve.','detailed':'Expected to improve, subject to demand.','working':'Margins: could improve; demand matters.','question_anchor':'Question about margins?','answer_anchor':'Management expects margins to improve, subject to demand.','visibility':'public'}]}
class CandidateTests(unittest.TestCase):
 def test_all_views_and_exact_anchors_required(self):
  p=package();m.validate(SOURCE,p)
  bad=copy.deepcopy(p);del bad['sections']['meeting_assessment']
  with self.assertRaises(ValueError):m.validate(SOURCE,bad)
  bad=copy.deepcopy(p);bad['qaEntries'][0]['answer_anchor']='This is invented evidence.'
  with self.assertRaises(ValueError):m.validate(SOURCE,bad)
 def test_targeted_change_preserves_qa_and_prior_package(self):
  p=package();r=m.apply_repairs(SOURCE,p,{'patches':[{'target':'qa:Q01:concise','before':'Could improve.','after':'Could improve, subject to demand.','sourceAnchors':['Management expects margins to improve, subject to demand.']}],'qa_additions':[]})
  self.assertEqual(p['qaEntries'][0]['concise'],'Could improve.')
  self.assertEqual(r['qaEntries'][0]['detailed'],p['qaEntries'][0]['detailed'])
  self.assertEqual(r['sections']['meeting_assessment'],p['sections']['meeting_assessment'])
 def test_no_fabricated_evidence_or_nonunique_patch(self):
  for anchor,before in [('Fabricated original passage','Useful'),('Question about margins?','Absent')]:
   with self.assertRaises(ValueError):m.apply_repairs(SOURCE,package(),{'patches':[{'target':'investor_note','before':before,'after':'Different','sourceAnchors':[anchor]}],'qa_additions':[]})
 def test_review_requires_source_bound_findings(self):
  with self.assertRaises(ValueError):m.audit_result(SOURCE,{'allQuestionsCovered':True,'issues':[{'severity':'material','detail':'Unsupported','sourceAnchors':['Invented passage']} ]})
 def test_legacy_instructions_reused_without_importing_application(self):
  self.assertIn('This is NOT a summary',m.assessment_instruction())
  self.assertNotIn(m.legacy.RULES,m.rules());self.assertIn("completeness is defined",m.rules())
  self.assertNotIn('Rate on the 1-5 scale',m.assessment_instruction())
 def test_received_response_replays_without_model_and_uncertain_never_retries(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'input.json').write_text(json.dumps({'source':SOURCE,'title':'Test','parentSummaryId':'p'}));pilot=m.Pilot(root)
   folder=root/'steps'/'audit'/'calls'/'a';folder.mkdir(parents=True)
   raw='{"ok":true}';(folder/'answer.txt').write_text(raw)
   receipt={'status':'received','promptHash':m.subscription.sha(m.rules()+'\n\n'+'test'),'answerHash':m.subscription.sha(raw)}
   (folder/'receipt.json').write_text(json.dumps(receipt))
   with patch.object(m.subscription,'CodexSubscription',side_effect=AssertionError('No model calls')):
    self.assertEqual(pilot.call('audit','test'),{'ok':True})
    receipt['status']='submitted';(folder/'receipt.json').write_text(json.dumps(receipt))
    with self.assertRaises(RuntimeError):pilot.call('audit','test')

 def test_case_only_anchor_binding_never_changes_source_words(self):
  self.assertEqual(m.bind_exact(SOURCE,'question about margins?'),'Question about margins?')
  for bad in ['Management expects margins to decline, subject to demand.','Management expects margins to improve subject to demand.']:
   with self.assertRaises(ValueError):m.bind_exact(SOURCE,bad)
  with self.assertRaises(ValueError):m.bind_exact('Some Answer. SOME ANSWER.','some answer.')
 def test_missing_answer_preserved_without_invented_anchor(self):
  p=package();e=p['qaEntries'][0];e['answer_anchor']=''
  for k in ['concise','detailed','working']:e[k]='A: The response was not captured.'
  result=m.bind_package(SOURCE,p);m.validate(SOURCE,result)
  self.assertTrue(result['qaEntries'][0]['answerMissing']);self.assertEqual(result['qaEntries'][0]['answer_anchor'],'')
  e['concise']='Margins will grow by ten percent.'
  with self.assertRaises(ValueError):m.bind_package(SOURCE,p)

 def test_literal_anchor_case_recovery_never_executes_or_rewrites_prose(self):
  raw='{ "question_anchor": "what is growth?".replace("what", "What"), "concise": "Growth." }'
  self.assertEqual(m.parse_saved(raw)['question_anchor'],'What is growth?')
  for bad in [raw.replace('"What"','"Where"'),raw.replace('question_anchor','concise'),raw.replace('.replace(','.danger(')]:
   with self.assertRaises(ValueError):m.parse_saved(bad)

 def test_exchange_uncertainty_survives_repairs_and_stays_private(self):
  p=package();p['qaEntries'][0]['source_uncertainties']=[]
  result=m.apply_repairs(SOURCE,p,{'patches':[],'qa_additions':[],
   'qa_uncertainty_additions':[{'id':'Q01','anchor':'subject to demand','note':'The outcome remains conditional.'}]})
  self.assertEqual(p['qaEntries'][0]['source_uncertainties'],[])
  self.assertEqual(result['qaEntries'][0]['concise'],p['qaEntries'][0]['concise'])
  self.assertEqual(result['sections']['meeting_assessment'],p['sections']['meeting_assessment'])
  m.attach_uncertainties(result)
  self.assertIn('Q01',result['sections']['private_review'])
  self.assertIn('subject to demand',result['sections']['private_review'])
  self.assertNotIn('Original fragment',result['sections']['investor_note'])
 def test_uncertainty_requires_source_not_an_invented_interpretation(self):
  p=package()
  with self.assertRaises(ValueError):m.validate_uncertainties(SOURCE,p,required=True)
  p['qaEntries'][0]['source_uncertainties']=[{'anchor':'Invented original statement','note':'Basis unclear'}]
  with self.assertRaises(ValueError):m.validate(SOURCE,p)
  p['qaEntries'][0]['source_uncertainties']=[{'anchor':'subject to demand','note':''}]
  with self.assertRaises(ValueError):m.validate(SOURCE,p)

 def test_canonical_first_then_adjudicated_repair_and_fixed_scope_verification(self):
  for new_issue in (False,True):
   with self.subTest(new_issue=new_issue),tempfile.TemporaryDirectory() as d:
    root=Path(d);(root/'input.json').write_text(json.dumps({'source':SOURCE,'title':'Test','parentSummaryId':'p'}))
    (root/'terminology.json').write_text(json.dumps({'sourceHash':m.subscription.sha(SOURCE),'review':{'corrections':[],'unresolved':[]}}))
    p=package();p['qaEntries'][0]['source_uncertainties']=[];seen=[]
    issue={'kind':'qualification','target':'qa:Q01:concise','outputQuote':'Could improve.','expectedMeaning':'Demand condition remains.','impact':'Condition dropped.','sourceAnchors':['subject to demand']}
    ident=m.review_contract.findings(SOURCE,p,[issue],m.bind_review_excerpt)[0]['id']
    coverage=[{'id':'Q01','status':'covered','reason':'Reply present.'}]
    def call(step,prompt,tokens=0):
     seen.append(step)
     if step=='qa_record':return {'qaEntries':[{k:v for k,v in p['qaEntries'][0].items() if k not in ('concise','working')}]}
     if step=='narratives':
      self.assertTrue((root/'canonical-record.json').exists());self.assertIn(p['qaEntries'][0]['detailed'],prompt)
      return {'sections':p['sections'],'qaViews':[{'id':'Q01','concise':'Could improve.','working':'Demand matters.'}],'sectionSources':{k:['Q01'] for k in m.REQUIRED}}
     if step=='audit':return {'coverage':coverage,'findings':[issue]}
     if step=='adjudicate':return {'decisions':[{'findingId':ident,'verdict':'confirmed','reason':'Condition matters.','sourceAnchors':['subject to demand']}]}
     if step=='repair':return {'patches':[{'findingId':ident,'target':'qa:Q01:concise','before':'Could improve.','after':'Could improve, subject to demand.','sourceAnchors':['subject to demand']}],'qa_additions':[]}
     if step=='verify':
      self.assertIn('Could improve, subject to demand.',prompt)
      obligations=json.loads(prompt.split('FROZEN FINDINGS AND ALL ADJUDICATIONS:\n')[1])['crossViewObligations']
      return {'crossViewChecks':[{'findingId':o['findingId'],'checkedTargets':o['targets'],'status':'consistent','reason':'All retained claims preserve the demand condition.'} for o in obligations],'checks':[{'findingId':ident,'status':'fixed','reason':'Condition restored.','sourceAnchors':['subject to demand']}],'coverage':coverage,'newFindings':[dict(issue,target='investor_note',outputQuote=p['sections']['investor_note'])] if new_issue else []}
     raise AssertionError(step)
    with patch.object(m.Pilot,'call',side_effect=call):result=m.Pilot(root).run()
    self.assertEqual(seen,['qa_record','narratives','audit','adjudicate','repair','verify'])
    self.assertEqual(result['passed'],not new_issue)
    final=json.loads((root/'final.json').read_text());audit=json.loads((root/'final-audit.json').read_text())
    self.assertEqual(audit['reviewedOutputHash'],m.subscription.sha(json.dumps(final,sort_keys=True)))
    self.assertEqual(final['sections']['meeting_assessment'],p['sections']['meeting_assessment']);self.assertEqual(len(final['qaEntries']),1)
    self.assertTrue((root/'review-contract.json').exists());self.assertFalse((root/'final-correction.json').exists())

 def test_automatic_recipe_writes_short_questions_without_losing_full_answers(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'input.json').write_text(json.dumps({'source':SOURCE,'title':'Test','parentSummaryId':'p','generationMode':'simple-draft-v1'}))
   (root/'terminology.json').write_text(json.dumps({'sourceHash':m.subscription.sha(SOURCE),'review':{'corrections':[],'unresolved':[]}}))
   p=package();seen=[]
   def call(step,prompt,tokens=0):
    seen.append(step)
    if step=='qa_record':
     self.assertIn('Keep the figure',prompt);self.assertIn('participant',prompt)
     return {'qaEntries':[dict(p['qaEntries'][0],answerStatus='answered')]}
    if step=='narratives':
     for instruction in ('briefQuestion','5–18 words','1–3 short sentences','3–5 concise','raw-style thematic','Meeting Assessment'):
      self.assertIn(instruction,prompt)
     return {'sections':p['sections'],'qaViews':[{'id':'Q01','briefQuestion':'Margin outlook?','concise':'Could improve, if demand holds.','working':'Margins: demand matters.'}]}
    raise AssertionError(step)
   with patch.object(m.Pilot,'call',side_effect=call):m.Pilot(root).run()
   final=json.loads((root/'final.json').read_text())
   self.assertEqual(seen,['qa_record','narratives'])
   self.assertEqual(final['qaEntries'][0]['briefQuestion'],'Margin outlook?')
   self.assertEqual(final['qaEntries'][0]['question'],p['qaEntries'][0]['question'])
   self.assertEqual(final['qaEntries'][0]['detailed'],p['qaEntries'][0]['detailed'])
   self.assertEqual(final['sections']['meeting_assessment'],p['sections']['meeting_assessment'])

 def test_eight_call_cap_stops_before_any_new_submission(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'input.json').write_text(json.dumps({'source':SOURCE,'title':'Test','parentSummaryId':'p'}));pilot=m.Pilot(root)
   for i in range(8):
    folder=root/'steps'/str(i)/'calls'/'a';folder.mkdir(parents=True);(folder/'receipt.json').write_text('{}')
   with patch.object(m.subscription,'CodexSubscription',side_effect=AssertionError('No extra call')):
    with self.assertRaisesRegex(RuntimeError,'Eight-call'):pilot.call('extra','No retry')

 def test_private_anchor_copula_recovery_preserves_rejected_proposal(self):
  src=SOURCE+' Just track capacity, locomotive capacity and people capacity must all be maintained.'
  p=package();anchor="it's track capacity, locomotive capacity and people capacity must all be maintained."
  p['qaEntries'][0]['source_uncertainties']=[{'anchor':anchor,'note':'Capacity categories.'}]
  recovered=m.bind_package(src,p);row=recovered['qaEntries'][0]['source_uncertainties'][0]
  self.assertEqual(row['proposed_anchor'],anchor);self.assertIn(row['anchor'],src);self.assertEqual(p['qaEntries'][0]['source_uncertainties'][0]['anchor'],anchor)
  for bad in [anchor.replace('people','capital'),anchor.replace("it's ","not "),"it's short words"]:
   p['qaEntries'][0]['source_uncertainties'][0]['anchor']=bad
   with self.assertRaises(ValueError):m.bind_package(src,p)
  p['qaEntries'][0]['source_uncertainties'][0]['anchor']=anchor
  with self.assertRaises(ValueError):m.bind_package(src+src,p)
  p['qaEntries'][0]['source_uncertainties']=[];p['qaEntries'][0]['answer_anchor']=anchor
  with self.assertRaises(ValueError):m.bind_package(src,p)

 def test_review_excerpt_keeps_negation_numbers_and_rejects_fuzzy_words(self):
  source="That's not in the cyber attack world. That's just in an everyday world."
  proposed="And that's not in the cyber attack world. That's just in an everyday world."
  self.assertEqual(m.bind_review_excerpt(source,proposed),source)
  audit=m.audit_result(source,{'allQuestionsCovered':True,'issues':[{'severity':'material','detail':'Context','sourceAnchors':[proposed]}]})
  self.assertEqual(audit['issues'][0]['proposedSourceAnchors'],[proposed])
  for bad in [proposed.replace('not in','in'),proposed.replace('cyber','military'),proposed.replace('And ', 'Not '),proposed.replace('everyday','annual')]:
   with self.assertRaises(ValueError):m.bind_review_excerpt(source,bad)

 def test_model_cannot_rewrite_evidence_binding_diagnostics(self):
  p=package();p['qaEntries'][0]['source_uncertainties']=[{'anchor':'subject to demand','note':'Conditional.','anchorNormalization':'Verified by code.'}]
  r=m.apply_repairs(SOURCE,p,{'patches':[{'target':'qa:Q01:source_uncertainties:anchorNormalization','before':'Verified by code.','after':'Invented provenance','sourceAnchors':['subject to demand']},{'target':'qa:Q01:concise','before':'Could improve.','after':'Could improve, subject to demand.','sourceAnchors':['subject to demand']}],'qa_additions':[]})
  self.assertEqual(r['qaEntries'][0]['source_uncertainties'][0]['anchorNormalization'],'Verified by code.')
  self.assertFalse(r['repairDiagnostics'][0]['applied']);self.assertEqual(r['qaEntries'][0]['concise'],'Could improve, subject to demand.')
  self.assertEqual(p['qaEntries'][0]['concise'],'Could improve.')

 def test_each_finding_requires_evidenced_disposition(self):
  p=package();audit={'issues':[{'detail':'Condition missing'}]}
  repair={'patches':[],'qa_additions':[],'findingChecks':[]}
  with self.assertRaises(ValueError):m.checked_repairs(SOURCE,p,repair,audit)
  row={'findingIndex':0,'resolution':'disputed','reason':'Condition already explicit','attribution':'Management expectation','preservedQualifications':['subject to demand'],'sourceAnchors':['subject to demand']}
  repair['findingChecks']=[row];self.assertEqual(m.checked_repairs(SOURCE,p,repair,audit),p)
  repair['findingChecks']=[row,row]
  with self.assertRaises(ValueError):m.checked_repairs(SOURCE,p,repair,{'issues':[{},{}]})
  repair['findingChecks']=[{**row,'sourceAnchors':['invented source']}]
  with self.assertRaises(ValueError):m.checked_repairs(SOURCE,p,repair,audit)

 def test_missing_answer_resolution_preserves_history_and_requires_original(self):
  p=package();e=p['qaEntries'][0];e['answer_anchor']='';e['answerMissing']=True
  for k in ('concise','detailed','working'):e[k]='No clear position.'
  repair={'patches':[],'qa_additions':[],'qa_evidence_updates':[{'id':'Q01','answer_anchor':'subject to demand','reason':'Partial qualified reply exists'}]}
  changed=m.apply_repairs(SOURCE,p,repair)
  self.assertFalse(changed['qaEntries'][0]['answerMissing']);self.assertEqual(changed['qaEntries'][0]['evidenceHistory'][0]['answer_anchor'],'')
  self.assertTrue(p['qaEntries'][0]['answerMissing'])
  with self.assertRaises(ValueError):m.apply_repairs(SOURCE,changed,repair)
  repair['qa_evidence_updates'][0]['answer_anchor']='fabricated original'
  with self.assertRaises(ValueError):m.apply_repairs(SOURCE,p,repair)
  e['detailed']='The company expects revenue to rise sharply.'
  with self.assertRaises(ValueError):m.validate(SOURCE,p)

 def test_saved_revision_requires_new_adjudication_not_old_audit_authority(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);p=package()
   baseline={'allQuestionsCovered':True,'issues':[],'sourceHash':m.subscription.sha(SOURCE),'reviewedOutputHash':m.subscription.sha(json.dumps(p,sort_keys=True))}
   files={'input.json':{'source':SOURCE,'title':'Test','parentSummaryId':'p'},'baseline.json':p,'baseline-audit.json':baseline}
   for name,value in files.items():(root/name).write_text(json.dumps(value))
   (root/'revision-manifest.json').write_text(json.dumps({'freshCallLimit':4,'parentWorkspace':'original','snapshots':{name:m.subscription.sha((root/name).read_text()) for name in files}}))
   issue={'kind':'qualification','target':'qa:Q01:concise','outputQuote':'Could improve.','expectedMeaning':'Preserve demand condition.','impact':'Condition matters.','sourceAnchors':['subject to demand']}
   ident=m.review_contract.findings(SOURCE,p,[issue],m.bind_review_excerpt)[0]['id'];seen=[]
   def call(step,prompt,tokens=0):
    seen.append(step)
    if step=='audit':return {'coverage':[{'id':'Q01','status':'covered','reason':'Question present.'}],'findings':[issue]}
    if step=='adjudicate':return {'decisions':[{'findingId':ident,'verdict':'uncertain','reason':'Needs source review.','sourceAnchors':['subject to demand']}]}
    raise AssertionError('No blind rewriting or regeneration')
   pilot=m.Pilot(root)
   with patch.object(pilot,'call',side_effect=call):result=pilot.revise_saved()
   self.assertEqual(seen,['audit','adjudicate']);self.assertFalse(result['passed'])
   self.assertEqual(json.loads((root/'final.json').read_text()),p)
   (root/'baseline.json').write_text('{}')
   with patch.object(pilot,'call',side_effect=AssertionError('No changed-input generation')):
    with self.assertRaisesRegex(ValueError,'Frozen revision input'):pilot.revise_saved()

 def test_saved_revision_has_four_call_cap(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'input.json').write_text(json.dumps({'source':SOURCE,'title':'Test','parentSummaryId':'p'}))
   (root/'revision-manifest.json').write_text('{}');pilot=m.Pilot(root)
   for name in ('audit','adjudicate','repair','verify'):
    folder=root/'steps'/name/'calls'/'a';folder.mkdir(parents=True);(folder/'receipt.json').write_text('{}')
   with patch.object(m.subscription,'CodexSubscription',side_effect=AssertionError('No extra call')):
    with self.assertRaisesRegex(RuntimeError,'Four-call'):pilot.call('extra','No retry')

 def test_alignment_preserves_original_preamble_and_private_closing(self):
  p=package();source='Intro. '+SOURCE+' Private closing.'
  text=m.aligned_evidence(source,p)
  self.assertIn('ORIGINAL PREAMBLE:\nIntro. ',text)
  packets=json.loads(text.split('SOURCE/ANSWER WINDOWS:\n')[1].split('\nNARRATIVE OUTPUTS:')[0])
  self.assertEqual('Intro. '+''.join(x['original'] for x in packets),source)
  self.assertEqual(packets[0]['savedAnswer'],p['qaEntries'][0])
  repeated=m.aligned_evidence(source+source,p)
  self.assertNotIn('SOURCE/ANSWER WINDOWS:',repeated)
  self.assertIn(source+source,repeated)

 def test_review_comma_binding_restores_original_without_changing_claim(self):
  source='Assets are good today and have a you know a point in the future where things could change.'
  proposed=source.replace('a you know a','a, you know, a')
  self.assertEqual(m.bind_review_excerpt(source,proposed),source)
  with self.assertRaises(ValueError):m.bind_exact(source,proposed)
  for bad in [proposed.replace('could','will'),proposed.replace('good','not good'),proposed.replace('future','future.'),source+' extra']:
   with self.assertRaises(ValueError):m.bind_review_excerpt(source,bad)
  with self.assertRaises(ValueError):m.bind_review_excerpt(source+source,proposed)
  source='The full long-term investment estimate remains 1,000 million subject to demand.'
  with self.assertRaises(ValueError):m.bind_review_excerpt(source,source.replace('1,000','1000'))

class CanonicalProjectionTests(unittest.TestCase):
 def test_short_views_cannot_rewrite_or_drop_canonical_evidence(self):
  p=package();record={'qaEntries':[{k:v for k,v in e.items() if k not in ('concise','working')} for e in p['qaEntries']]}
  views={'sections':p['sections'],'qaViews':[{'id':e['id'],'concise':e['concise'],'working':e['working']} for e in p['qaEntries']], 'sectionSources':{k:[p['qaEntries'][0]['id']] for k in p['sections']}}
  result=m.assemble_views(SOURCE,record,views)
  self.assertEqual(result['qaEntries'][0]['detailed'],p['qaEntries'][0]['detailed'])
  self.assertEqual(result['sections']['meeting_assessment'],p['sections']['meeting_assessment'])
  views['qaViews'][0]['question']='Changed question'
  with self.assertRaises(ValueError):m.assemble_views(SOURCE,record,views)
  views['qaViews']=[]
  with self.assertRaises(ValueError):m.assemble_views(SOURCE,record,views)
 def test_invalid_canonical_record_stops_before_projection_call(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'input.json').write_text(json.dumps({'source':SOURCE,'title':'Test','parentSummaryId':'p'}))
   (root/'terminology.json').write_text(json.dumps({'sourceHash':m.subscription.sha(SOURCE),'review':{'corrections':[],'unresolved':[]}}))
   e={k:v for k,v in package()['qaEntries'][0].items() if k not in ('concise','working')};e['source_uncertainties']=[]
   with patch.object(m.Pilot,'call',return_value={'qaEntries':[e,e]}) as call:
    with self.assertRaisesRegex(ValueError,'Duplicate'):m.Pilot(root).run()
   self.assertEqual(call.call_count,1);self.assertEqual(call.call_args.args[0],'qa_record')
   self.assertTrue((root/'generation-contract.json').exists())

class RecoveryTests(unittest.TestCase):
 def test_review_filler_restores_exact_span_not_words(self):
  src="So, I do not know how it gets resolved."
  self.assertEqual(m.bind_review_excerpt(src,"But, I do not know how it gets resolved."),"I do not know how it gets resolved.")
  for bad in ["But, I do know how it gets resolved.","But, I do not know when it gets resolved."]:
   with self.assertRaises(ValueError):m.bind_review_excerpt(src,bad)
  with self.assertRaises(ValueError):m.bind_review_excerpt(src+src,"But, I do not know how it gets resolved.")
 def test_locator_recovery_does_not_edit_answer(self):
  suffix='larger regional providers can combine with the other regional providers in these markets'
  self.assertEqual(m.bind_locator('they '+suffix,'the '+suffix),suffix)
  with self.assertRaises(ValueError):m.bind_locator('they '+suffix+' they '+suffix,'the '+suffix)
  with self.assertRaises(ValueError):m.bind_locator('they '+suffix,'not '+suffix)
