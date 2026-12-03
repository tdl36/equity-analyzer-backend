import copy
import hashlib
import unittest
from scripts.check_investor_note_benchmark import check

class BenchmarkTests(unittest.TestCase):
 def setUp(self):
  self.source='Existing fruit shipments; new dry-goods flows are starting.'
  self.rubric={'sourceHash':hashlib.sha256(self.source.encode()).hexdigest(),'cases':[{
   'id':'scope','sourceStart':0,'sourceEnd':len(self.source),'sourceText':self.source,
   'reviewResolution':'Do not describe existing activity as pre-revenue.',
   'rejectPatterns':[r'^#+ .*not yet (?:a )?revenue'],
   'requiredPatternGroups':[[r'existing fruit',r'fruit shipments continue'],[r'new dry.goods']]}]}
 def test_detects_scope_regression_even_with_correct_body(self):
  result=check('### Cross-border business is not yet revenue\nExisting fruit shipments; new dry-goods flows are starting.',{'source':self.source},self.rubric)
  self.assertFalse(result['allProbesPass'])
 def test_clean_probes_are_not_investor_acceptance(self):
  result=check('Existing fruit shipments; new dry-goods flows are starting.',{'source':self.source},self.rubric)
  self.assertTrue(result['allProbesPass']);self.assertTrue(result['semanticReviewRequired']);self.assertFalse(result['investorAccepted'])
 def test_rejects_changed_source_and_anchors(self):
  with self.assertRaises(ValueError):check('',{'source':self.source+' changed'},self.rubric)
  bad=copy.deepcopy(self.rubric);bad['cases'][0]['sourceText']='invented'
  with self.assertRaises(ValueError):check('',{'source':self.source},bad)
 def test_missing_required_distinction_is_not_a_pass(self):
  result=check('New dry-goods flows are starting.',{'source':self.source},self.rubric)
  self.assertFalse(result['allProbesPass'])
 def test_unprobed_cases_remain_manual(self):
  self.rubric['cases'][0].pop('rejectPatterns');self.rubric['cases'][0].pop('requiredPatternGroups')
  self.assertEqual(check('',{'source':self.source},self.rubric)['cases'][0]['probeStatus'],'manual_review_required')
