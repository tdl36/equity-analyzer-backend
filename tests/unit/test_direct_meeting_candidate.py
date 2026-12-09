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
  self.assertIn(m.legacy.RULES,m.rules())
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
