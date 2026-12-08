import copy
import json
import unittest
from unittest.mock import Mock
import consolidated_notes as c
import summary_lab

SOURCE='Question: What changed this quarter? Answer: Revenue rose 4 percent but margins fell. Followup: Why did margins fall? Answer: Higher costs.'
INV={'exchanges':[{'id':'Q01','question':'What changed?','question_anchor':'What changed this quarter?','answer_anchor':'Revenue rose 4 percent','points':['Revenue up, margins down'],'nonanswers':[]}], 'facts':[{'id':'F01','text':'Revenue rose 4 percent but margins fell','anchor':'Revenue rose 4 percent but margins fell','uncertain':False}], 'broker_names':[]}

def responses():
 out=[copy.deepcopy(INV),{'issues':[],'corrected_inventory':copy.deepcopy(INV)}]
 for packet in c.PACKETS.values():
  values={k:'Supported content.' for k in packet}
  if 'quick_take' in values:values['quick_take']=' '.join(['Word']*125);values['expanded_brief']=' '.join(['Word']*405)
  out.append({'sections':values,'fact_coverage':{'F01':list(values)}})
 out.append({'exchanges':[{'id':'Q01','question':'What changed?','concise':'Revenue rose 4 percent; margins fell.','detailed':'Revenue rose 4 percent but margins fell.','working':'- Revenue +4%; margins down'}]})
 out.append({'issues':[],'fact_coverage':{'F01':['qa_detailed']},'limitations':['Model review, not verification']})
 return out

class ConsolidationTests(unittest.TestCase):
 def run_case(self,data=None,state=None):
  ask=Mock(side_effect=[json.dumps(x) for x in (data or responses())]);state=state if state is not None else {}
  c.generate(SOURCE,state,ask,lambda _:None)
  return state,ask
 def test_explicit_unanswered_question_retains_question_without_fabricated_answer(self):
  inv=copy.deepcopy(INV);q=inv['exchanges'][0];q.update(answer_anchor='',points=[],nonanswers=['No direct reply before the next question.'])
  self.assertEqual(c.validate_inventory(inv,SOURCE),[])
  ask=Mock();result,audit=c.repair_inventory_anchors(inv,SOURCE,ask,'Inventory')
  ask.assert_not_called();self.assertEqual(result,inv);self.assertEqual(audit,[])
 def test_partial_answer_cannot_drop_its_source_anchor(self):
  inv=copy.deepcopy(INV);q=inv['exchanges'][0];q.update(answer_anchor='',nonanswers=['Margin level unanswered.'])
  self.assertTrue(c.validate_inventory(inv,SOURCE))
  q['points']=[];q['nonanswers']=[]
  self.assertTrue(c.validate_inventory(inv,SOURCE))
 def test_unanswered_question_still_needs_exact_question_evidence(self):
  inv=copy.deepcopy(INV);q=inv['exchanges'][0];q.update(question_anchor='Invented question',answer_anchor='',points=[],nonanswers=['No reply.'])
  self.assertTrue(c.validate_inventory(inv,SOURCE))

 def test_legacy_prose_only_enters_final_comparison_not_generation(self):
  ask=Mock(side_effect=[json.dumps(x) for x in responses()])
  c.generate(SOURCE,{},ask,lambda _:None,{'brief':'LEGACY_CONTAMINATION_SENTINEL'})
  prompts=[x.args[1] for x in ask.call_args_list]
  self.assertTrue(all('LEGACY_CONTAMINATION_SENTINEL' not in p for p in prompts[:-1]))
  self.assertIn('LEGACY_CONTAMINATION_SENTINEL',prompts[-1])

 def test_quick_take_layout_preserves_expectation_numbers_and_qualification(self):
  text='Management expects a potentially wider range. The 3.5% figure is conditional.\n\nCosts could be $4.2 million. No period was specified.'
  result=c.format_quick_take(text)
  self.assertEqual(' '.join(line[2:] for line in result.splitlines()),' '.join(text.split()))
  self.assertEqual(c.format_quick_take(result),result)
  self.assertEqual(c.format_quick_take('## Heading\nText.'),'## Heading\nText.')

 def test_bullet_markers_do_not_trigger_spurious_word_limit_repair(self):
  text=' '.join(['Word']*200)+'.'
  formatted=c.format_quick_take(text)
  self.assertNotIn('quick_take: outside requested word range.',c.editorial_issues({'quick_take':formatted}))

 def test_all_views_and_shared_q_order(self):
  state,ask=self.run_case();self.assertEqual(set(state['sections']),set(c.LABELS)-{'qa_private'});self.assertEqual(ask.call_count,7)
  for key in ('qa_concise','qa_detailed','qa_working'):self.assertIn('### Q01',state['sections'][key])
  self.assertEqual(state['reviewStatus'],'ready_for_review')
  # Resume completed stages does not spend again.
  never=Mock(side_effect=AssertionError('Paid resubmission'))
  c.generate(SOURCE,state,never,lambda _:None);never.assert_not_called()
 def test_invalid_anchor_stops_before_generation(self):
  data=responses();data[0]['facts'][0]['anchor']='invented phrase'
  ask=Mock(side_effect=[json.dumps(x) for x in data]);state={}
  with self.assertRaisesRegex(ValueError,'invalid anchors'):c.generate(SOURCE,state,ask,lambda _:None)
  self.assertEqual(ask.call_count,1);self.assertFalse(state['sections'])
 def test_uncertain_call_not_retried(self):
  state={};ask=Mock(side_effect=TimeoutError())
  with self.assertRaises(TimeoutError):c.generate(SOURCE,state,ask,lambda _:None)
  with self.assertRaisesRegex(ValueError,'uncertain outcome'):c.generate(SOURCE,state,ask,lambda _:None)
  self.assertEqual(ask.call_count,1)
 def test_missing_exchange_is_not_completed(self):
  data=responses();data[-2]['exchanges']=[]
  with self.assertRaisesRegex(ValueError,'exchange IDs'):self.run_case(data)
 def test_empty_answer_is_rejected(self):
  data=responses();data[-2]['exchanges'][0]['working']=''
  with self.assertRaisesRegex(ValueError,'required question or answer'):self.run_case(data)
 def test_missing_section_is_rejected(self):
  data=responses();del data[2]['sections']['expanded_brief']
  with self.assertRaisesRegex(ValueError,'section is missing'):self.run_case(data)
 def test_extra_packet_sections_are_retained_only_in_receipt(self):
  data=responses();data[2]['sections']['unsolicited']='Do not publish this extra view.'
  state,ask=self.run_case(data)
  self.assertNotIn('unsolicited',state['sections'])
  self.assertEqual(state['extraPacketSections']['overview'],['unsolicited'])
  self.assertIn('unsolicited',state['calls']['Draft overview']['result']['sections'])
  never=Mock(side_effect=AssertionError('Resubmission'))
  c.generate(SOURCE,state,never,lambda _:None);never.assert_not_called()
 def test_model_pass_cannot_override_findings(self):
  data=responses();data[-1]['verdict']='pass';data[-1]['issues']=[{'section':'qa_concise','detail':'invented units'}]
  state,_=self.run_case(data);self.assertEqual(state['reviewStatus'],'needs_review')
 def test_unmapped_fact_is_visible(self):
  data=responses();data[-1]['fact_coverage']={}
  state,_=self.run_case(data);self.assertTrue(any('F01' in x for x in state['issues']))
 def test_non_uncertain_fact_cannot_hide_privately(self):
  data=responses();data[-1]['fact_coverage']={'F01':['private_review']}
  state,_=self.run_case(data);self.assertEqual(state['reviewStatus'],'needs_review')
 def test_broker_and_source_language_flagged_only_in_shareable(self):
  self.assertEqual(c.editorial_issues({'private_review':'RBC transcript speaker 1'}),[])
  self.assertGreaterEqual(len(c.editorial_issues({'meeting_notes':'RBC transcript speaker 1'})),2)
 def test_identity_changes_only_with_version_or_source(self):
  self.assertEqual(c.identity('a',SOURCE),c.identity('a',SOURCE));self.assertNotEqual(c.identity('a',SOURCE),c.identity('a',SOURCE+' new'))
 def test_numeric_precision_requires_review(self):
  self.assertTrue(c.numeric_issues({'meeting_notes':'Growth was 4.25%.'}, SOURCE))
  self.assertFalse(c.numeric_issues({'qa_concise':'### Q01\n\nRevenue +4%.'}, SOURCE))
  self.assertFalse(c.numeric_issues({'private_review':'Unclear: 4.25%'}, SOURCE))
 def test_sentence_period_does_not_hide_source_numbers(self):
  self.assertEqual(c.numeric_issues({'meeting_notes':'Outlook for 2027 and 1,500 units.'},'Outlook for 2027. Capacity is 1,500.'),[])
  self.assertEqual(c.numeric_issues({'meeting_notes':'Growth was 3.5%.'},'Growth was 3.5.'),[])
  self.assertTrue(c.numeric_issues({'meeting_notes':'Growth was 3.50%.'},'Growth was 3.5.'))
  self.assertTrue(c.numeric_issues({'meeting_notes':'Outlook for 2028.'},'Outlook for 2027.'))
 def test_anchor_binding_only_changes_case_or_whitespace(self):
  inv=copy.deepcopy(INV);inv['exchanges'][0]['question_anchor']='what changed this  quarter?'
  self.assertEqual(len(c.bind_inventory(inv,SOURCE)),1);self.assertEqual(c.validate_inventory(inv,SOURCE),[])
  inv['facts'][0]['anchor']='Revenue rose 5 percent'
  c.bind_inventory(inv,SOURCE);self.assertTrue(c.validate_inventory(inv,SOURCE))
 def test_ambiguous_normalized_anchor_is_not_bound(self):
  inv=copy.deepcopy(INV);inv['facts'][0]['anchor']='REVENUE ROSE'
  self.assertEqual(c.bind_inventory(inv,'Revenue rose twice. revenue rose again.'),[])
 def test_long_speech_anchor_binds_original_span_without_changing_content(self):
  source='We discussed overall cost expectations for the coming financial year. I think where the the the tension on the cost side remains.'
  inv={'facts':[{'id':'F1','anchor':'the overall cost expectations for the coming financial year'},
                {'id':'F2','anchor':'I think where the the tension on the cost side'}]}
  bindings=c.bind_inventory(inv,source)
  self.assertEqual(len(bindings),2)
  for binding in bindings:
   self.assertEqual(binding['exact'],source[binding['start']:binding['end']])
   self.assertEqual(binding['method'],'speech-filler-binding')
  self.assertIn('the the the',inv['facts'][1]['anchor'])
 def test_speech_binding_rejects_substantive_changes_and_short_anchors(self):
  for anchor in ['We expect revenue to grow 5 percent over the next year',
                 'We expect revenue to not grow 4 percent over the next year',
                 'We expect revenue to grow 4 percent over the prior year',
                 'the cost is higher']:
   inv={'facts':[{'anchor':anchor}]}
   self.assertFalse(c.bind_inventory(inv,'We expect revenue to grow 4 percent over the next year. cost is higher.'))
   self.assertEqual(inv['facts'][0]['anchor'],anchor)
 def test_repeated_speech_candidates_remain_ambiguous(self):
  source='I think where the the tension on the cost side remains. I think where the the the tension on the cost side remains.'
  inv={'facts':[{'anchor':'I think where the tension on the cost side remains'}]}
  self.assertFalse(c.bind_inventory(inv,source))
 def test_binding_preserves_received_inventory_and_resume_cost(self):
  data=responses();data[0]['facts'][0]['anchor']='revenue rose 4 percent but margins fell'
  state,ask=self.run_case(data)
  self.assertEqual(state['calls']['Source inventory']['result']['facts'][0]['anchor'],
                   'revenue rose 4 percent but margins fell')
  before=copy.deepcopy(state['qaEntries'])
  never=Mock(side_effect=AssertionError('Paid resubmission'))
  c.generate(SOURCE,state,never,lambda _:None)
  never.assert_not_called();self.assertEqual(state['qaEntries'],before)
  self.assertIn('meeting_assessment',state['sections'])
 def test_meeting_assessment_obeys_editorial_policy(self):
  self.assertTrue(c.editorial_issues({'meeting_assessment':'The garbled transcript says speaker 1.'}))
 def test_single_json_block_with_preamble(self):
  self.assertEqual(c.parse('Explanation\n```json\n{"issues":[]}\n```'),{'issues':[]})
  with self.assertRaises(ValueError):c.parse('```json\n{}\n```\n```json\n{}\n```')
 def test_received_raw_is_reused_without_model_resubmission(self):
  data=responses();state={'calls':{'Source inventory':{'status':'received','raw':'Saved text\n```json\n'+json.dumps(data[0])+'\n```'}}}
  state,ask=self.run_case(data[1:],state);self.assertEqual(ask.call_count,6)
 def test_unparseable_received_raw_cannot_resume(self):
  self.assertFalse(c.resumable({'calls':{'x':{'status':'received','raw':'incomplete'}}}))
  self.assertFalse(c.can_resume({'status':'failed','archived_at':'yesterday','state':{'calls':{'x':{'result':{}}}}}))
 def test_review_cannot_silently_drop_question(self):
  data=responses();data[1]['corrected_inventory']['exchanges']=[]
  with self.assertRaisesRegex(ValueError,'Reviewed source inventory'):self.run_case(data)
 def test_export_all_excludes_private_assessment(self):
  row={'output_mode':c.VERSION,'state':{'sections':{k:k for k in c.LABELS}}}
  projected=summary_lab.export_row(row)
  self.assertIn('quick_take',projected['summary']);self.assertNotIn('meeting_assessment',projected['summary'])
  self.assertIn('meeting_assessment',summary_lab.export_row(row,'meeting_assessment')['summary'])

if __name__=='__main__':unittest.main()
