import unittest
from unittest.mock import Mock
import consolidated_notes as c

class LongMeetingTests(unittest.TestCase):
 def row(self):
  return dict(status='failed',output_mode=c.VERSION,error=c.LEGACY_LENGTH_ERROR,
              source='x'*187898,state={'workflowProfile':'automatic-controlled-meeting-v1','sections':{}})
 def test_exact_known_zero_call_failure_can_resume(self):
  self.assertTrue(c.can_resume(self.row()))
 def test_ambiguous_or_other_failures_cannot_resume(self):
  for field,value in [('calls',{'Source inventory':{'status':'submitted'}}),('callUsage',[{'usage':{}}]),('sections',{'qa_concise':'saved'}),('supportingComplete',True)]:
   row=self.row();row['state'][field]=value;self.assertFalse(c.can_resume(row))
  for key,value in [('error','Network timeout'),('status','running'),('archived_at','date'),('output_mode','english'),('source','x'*(c.SOURCE_MAX_CHARS+1))]:
   row=self.row();row[key]=value;self.assertFalse(c.can_resume(row))
 def test_long_source_reaches_inventory_intact(self):
  source='BEGIN\n'+'meeting evidence '*12000+'\nEND_OF_ORIGINAL'
  ask=Mock(side_effect=RuntimeError('synthetic stop before provider'))
  with self.assertRaisesRegex(RuntimeError,'synthetic'):c.generate(source,{},ask,lambda _:None)
  prompt=ask.call_args.args[1]
  self.assertTrue(prompt.endswith(source));self.assertIn('END_OF_ORIGINAL',prompt)
 def test_above_limit_stops_without_submitting_or_truncating(self):
  ask=Mock()
  with self.assertRaisesRegex(ValueError,'nothing was truncated'):c.generate('x'*(c.SOURCE_MAX_CHARS+1),{},ask,lambda _:None)
  ask.assert_not_called()

class SavedResponseParsingTests(unittest.TestCase):
 def test_unfenced_complete_object_after_preamble(self):
  value={'issues':['check'],'corrected_inventory':{'exchanges':[],'facts':[]}}
  import json
  self.assertEqual(c.parse('Review observations.\nHere is the result:\n'+json.dumps(value)),value)
 def test_never_choose_or_salvage_ambiguous_or_broken_objects(self):
  for raw in ['Prose {} then {"a":1}', 'Prose {"outer": {"a":1}', 'Prose {"a":1} trailing commentary', 'Prose {not JSON} then {"a":1}']:
   with self.subTest(raw=raw), self.assertRaises(ValueError):c.parse(raw)
 def test_saved_preamble_response_can_resume_without_resubmission(self):
  state={'calls':{'Inventory coverage review':{'status':'received','raw':'Review done.\n{"issues":[]}'}}}
  self.assertTrue(c.resumable(state))
  state['calls']['Inventory coverage review']['status']='submitted'
  self.assertFalse(c.resumable(state))
