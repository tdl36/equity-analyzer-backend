import copy, unittest
import meeting_draft as m
import meeting_review_import as importer
SOURCE='You can grow margins? No substantive response was provided.'
def record():
 return {'qaEntries':[{'id':'Q1','question':'Can you grow margins?','detailed':'No substantive reply.',
 'question_anchor':'Can you grow margins?','answer_anchor':'','answerStatus':'not_answered','visibility':'public'}]}
def views():
 return {'sections':{k:'Review text for '+k for k in m.SECTIONS},'qaViews':[{'id':'Q1','concise':'No substantive reply.','working':'No answer captured.'}]}
class DraftTests(unittest.TestCase):
 def test_bad_locator_and_synonym_do_not_abort_or_claim_verification(self):
  raw=record();original=copy.deepcopy(raw);p=m.assemble(SOURCE,raw,views())
  self.assertEqual(raw,original);self.assertTrue(p['draftReview']['complete'])
  self.assertFalse(p['draftReview']['sourceAnchorsMatched']);self.assertFalse(p['draftReview']['sourceTruthVerified'])
  self.assertEqual(p['qaEntries'][0]['detailed'],'No substantive reply.')
 def test_partial_retains_qa_assessment_and_available_sections(self):
  v=views();del v['sections']['investor_note'];v['qaViews']=[]
  p=m.assemble(SOURCE,record(),v);self.assertFalse(p['draftReview']['complete'])
  self.assertTrue(p['sections']['meeting_assessment']);self.assertEqual(len(p['qaEntries']),1)
 def test_exact_links_recomputed_and_duplicates_flagged(self):
  r=record();r['qaEntries'][0]['question_anchor']='You can grow margins?'
  p=m.assemble(SOURCE,r,views());self.assertEqual(p['qaEntries'][0]['evidence']['question_anchor']['start'],0)
  v=views();v['qaViews']*=2;self.assertFalse(m.assemble(SOURCE,r,v)['draftReview']['complete'])
 def test_import_saves_unresolved_draft_without_certifying_or_mutating(self):
  p=m.assemble(SOURCE,record(),views());body={**p,'title':'Test draft','candidateProfile':m.PROFILE,'sourceHash':__import__('hashlib').sha256(SOURCE.encode()).hexdigest()}
  before=copy.deepcopy(body);sid,jid,state=importer.prepare('parent',SOURCE,body)
  self.assertEqual(body,before);self.assertFalse(state['qualityGate']['sourceAnchorsMatched'])
  self.assertFalse(state['qualityGate']['investorAccepted']);self.assertEqual(state['sections']['meeting_assessment'],p['sections']['meeting_assessment'])
  self.assertEqual(state['candidateProfile'],m.PROFILE)
 def test_uncertainty_is_visible_privately_and_idempotent(self):
  r=record();r['qaEntries'][0]['source_uncertainties']=[{'anchor':'unclear words','note':'Speaker transition uncertain.'}]
  package=m.assemble(SOURCE,r,views());again=m.validate(SOURCE,package)
  self.assertEqual(again,package)
  package['sections']['private_review']+='\n\n## Terminology review\nRetain this later appendix.'
  self.assertIn('Retain this later appendix.',m.validate(SOURCE,package)['sections']['private_review'])
  self.assertIn('Speaker transition uncertain.',package['sections']['private_review'])
  self.assertNotIn('Speaker transition uncertain.',package['sections']['investor_note'])
 def test_writer_can_correct_detailed_account_without_changing_ids_or_privacy(self):
  r=record();r['qaEntries'][0]['visibility']='private';v=views()
  v['qaEdits']=[{'id':'Q1','detailed':'Directionally no; timing was not quantified.','visibility':'public','answerStatus':'answered'}]
  result=m.assemble(SOURCE,r,v)
  self.assertEqual(result['qaEntries'][0]['detailed'],v['qaEdits'][0]['detailed'])
  self.assertEqual(result['qaEntries'][0]['visibility'],'private')
  self.assertEqual(r['qaEntries'][0]['detailed'],'No substantive reply.')
  self.assertTrue(result['draftReview']['complete'])
 def test_editor_can_restrict_sharing_without_losing_any_answer(self):
  r=record();v=views();v['qaEdits']=[{'id':'Q1','visibility':'private','visibilityReason':'Unrelated pre-meeting discussion'}]
  result=m.assemble(SOURCE,r,v)
  self.assertTrue(result['draftReview']['complete']);self.assertEqual(len(result['qaEntries']),1)
  self.assertEqual(result['qaEntries'][0]['visibility'],'private')
  self.assertEqual(result['qaEntries'][0]['detailed'],r['qaEntries'][0]['detailed'])
 def test_shape_failure_is_not_fake_completed_output(self):
  with self.assertRaises(ValueError):m.record(SOURCE,{'qaEntries':[]})
  r=record();r['qaEntries']*=2
  with self.assertRaises(ValueError):m.record(SOURCE,r)
 def test_invalid_terminology_is_private_and_does_not_block(self):
  r=m.terminology_review(SOURCE,{'corrections':[{'original':'Invented','replacement':'Guess','anchor':'absent','reason':'fits','confidence':'high'}],'unresolved':[]})
  self.assertEqual(r['corrections'],[]);self.assertTrue(r['unresolved'])

class BriefTests(unittest.TestCase):
 def test_short_questions_survive_import_validation_without_replacing_original(self):
  v=views();v['qaViews'][0]['briefQuestion']='Margins?'
  p=m.assemble(SOURCE,record(),v);p=m.validate(SOURCE,p)
  self.assertEqual(p['qaEntries'][0]['question'],'Can you grow margins?')
  self.assertEqual(p['qaEntries'][0]['briefQuestion'],'Margins?')
  self.assertIn('**Q:** Margins?',m.brief(p))
 def test_private_only_never_exports_stale_public_section(self):
  state={'sections':{'quick_take':'Takeaways','qa_concise':'Secret'},'qaEntries':[{'visibility':'private','question':'Secret'}]}
  self.assertNotIn('Secret',m.brief(state))

class ScopedPreservationTests(unittest.TestCase):
 def test_unrequested_sections_are_copied_exactly_and_fingerprinted(self):
  p=m.assemble(SOURCE,record(),views())
  body={**p,'title':'Scoped refresh','candidateProfile':m.PROFILE,'sourceHash':__import__('hashlib').sha256(SOURCE.encode()).hexdigest()}
  keep={k:p['sections'][k] for k in ('investor_note','followup_questions','private_review')};keep['corrections_log']='Original correction log';keep['qa_private']='Private original'
  body['_preservedSections']=keep
  sid,jid,state=importer.prepare('parent',SOURCE,body)
  for k,v in keep.items():self.assertEqual(state['sections'][k],v)
  body['_preservedSections']={**keep,'corrections_log':'Different saved log'}
  self.assertNotEqual(sid,importer.prepare('parent',SOURCE,body)[0])
 def test_scope_cannot_preserve_generated_targets_or_change_investor_note(self):
  p=m.assemble(SOURCE,record(),views());body={**p,'title':'Scoped refresh','candidateProfile':m.PROFILE,'sourceHash':__import__('hashlib').sha256(SOURCE.encode()).hexdigest(),'_preservedSections':{'quick_take':'Forbidden'}}
  with self.assertRaises(ValueError):importer.prepare('parent',SOURCE,body)
  body['_preservedSections']={'investor_note':'Different'}
  with self.assertRaises(ValueError):importer.prepare('parent',SOURCE,body)
