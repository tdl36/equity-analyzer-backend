import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
import subscription_agent as a
import subscription_meeting as s
import controlled_meeting
class AgentTests(unittest.TestCase):
 def job(self):
  state=controlled_meeting.initial_state(s.sha('Saved source'));state.update(generationProvider='codex_subscription',subscriptionLease={'token':'owner'},reviewImport={'parentSummaryId':'original'})
  return {'id':'job','state':state,'source':'Saved source','title':'Synthetic'}
 def test_handler_uses_local_runner_and_posts_separate_review(self):
  with tempfile.TemporaryDirectory() as tmp,patch.object(a,'ROOT',Path(tmp)),patch.object(a.requests,'post',return_value=Mock()) as post:
   def run(root,max_calls,on_checkpoint):
    state=json.loads((root/'state.json').read_text());on_checkpoint(state)
    state.update(investorComplete=True,sections={'investor_note':'Saved note','meeting_assessment':'Separate','qa_detailed':'Complete'})
    s.save_json(root/'status.json',{'receivedSteps':2,'subscriptionUsage':{'input_tokens':100,'output_tokens':50}});return state
   with patch.object(a.local,'run',side_effect=run) as runner:a.execute(self.job(),'https://example.test',{})
   runner.assert_called_once();self.assertEqual(post.call_args.kwargs['json']['status'],'needs_review')
   self.assertEqual(post.call_args.kwargs['json']['state']['subscriptionUsage']['receivedCalls'],2)
   self.assertTrue((Path(tmp)/'job/agent-finished.json').exists())
 def test_checkpoint_failure_stops_before_new_model_call(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);s.save_json(root/'input.json',{'source':'Saved','parentSummaryId':'p'})
   def flow(source,state,ask,save):
    state['progress']='before call';save(state);ask('system','prompt',100)
   with patch('controlled_meeting.generate',side_effect=flow),patch.object(s.CodexSubscription,'__call__') as call:
    with self.assertRaises(ConnectionError):s.run(root,on_checkpoint=Mock(side_effect=ConnectionError('offline')))
    call.assert_not_called()
 def test_simple_checkpoint_failure_prevents_submission(self):
  import direct_meeting_candidate as d
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);state=self.job()['state'];state['generationMode']='simple-draft-v1'
   s.save_json(root/'input.json',{'source':'Saved source','parentSummaryId':'original','reviewTitle':'Synthetic'})
   s.save_json(root/'state.json',state)
   def run(pilot):pilot.before_call('qa_record');pilot.call('qa_record','never submitted')
   with patch.object(d.Pilot,'run',run),patch.object(d.Pilot,'call') as call:
    with self.assertRaises(ConnectionError):s.run(root,on_checkpoint=Mock(side_effect=ConnectionError('cancelled')))
    call.assert_not_called()
 def test_restart_reconciles_finished_job_without_generation(self):
  class Thread:
   def __init__(self,target,**kwargs):self.target=target
   def start(self):self.target()
  with tempfile.TemporaryDirectory() as tmp,patch.object(a,'ROOT',Path(tmp)),patch.object(a.threading,'Thread',Thread),patch.object(a,'execute') as execute,patch.object(a.requests,'get') as get,patch.object(a.requests,'post') as post:
   root=Path(tmp)/'job';root.mkdir();s.save_json(root/'agent-job.json',{'id':'job','token':'owner','base':'https://example.test'})
   s.save_json(Path(tmp)/'agent-identity.json',{'id':'mac-owner'})
   s.save_json(root/'state.json',{'subscriptionLease':{'agentId':'mac-owner'}})
   get.return_value.json.return_value={'status':'needs_review'}
   a._poll_slot('https://example.test',{},0)
   execute.assert_not_called();post.assert_not_called();self.assertTrue((root/'agent-finished.json').exists())
 def test_system_agent_uses_workflow_runtime_without_forwarding_auth(self):
  with tempfile.TemporaryDirectory() as tmp,patch.object(a,'ROOT',Path(tmp)),patch.object(a.sys,'prefix','/system/python'),patch.object(a.subprocess,'run') as run:
   run.return_value.returncode=0
   a.execute(self.job(),'https://example.test',{'Authorization':'secret-header'})
   self.assertEqual(run.call_args.args[0][1:3],['-E','-s']);self.assertIn('.venv/bin/python',run.call_args.args[0][0]);self.assertNotIn('secret-header',run.call_args.kwargs['input'])
 def test_simple_mode_uses_existing_runner_saves_partial_then_complete(self):
  import direct_meeting_candidate as d
  import meeting_draft as md
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);state=self.job()['state'];state['generationMode']=md.MODE
   s.save_json(root/'input.json',{'source':'Saved source','parentSummaryId':'original','reviewTitle':'Synthetic'})
   s.save_json(root/'state.json',state);seen=[]
   package={'sections':{k:'Draft '+k for k in md.SECTIONS},'qaEntries':[{'id':'Q1','question':'Question','detailed':'No substantive reply.','concise':'No reply.','working':'No answer.','question_anchor':'unmatched question','answer_anchor':'','visibility':'public'}]}
   def run(pilot):
    s.save_json(pilot.root/'terminology.json',{'review':{'corrections':[],'unresolved':['Term needs review.']}})
    pilot.on_checkpoint(md.assemble('Saved source',package,{}))
    pilot.on_checkpoint(md.validate('Saved source',package))
   with patch.object(d.Pilot,'run',run),patch.object(s.CodexSubscription,'__call__',side_effect=AssertionError('No provider call')):
    final=s.run(root,on_checkpoint=lambda v:seen.append(__import__('copy').deepcopy(v)))
   self.assertFalse(seen[0]['supportingComplete']);self.assertTrue(final['supportingComplete'])
   self.assertEqual(final['sections']['meeting_assessment'],'Draft meeting_assessment')
   self.assertIn('Term needs review.',final['sections']['corrections_log']);self.assertIn('Q:',final['sections']['qa_detailed']);self.assertFalse(final['qualityGate']['sourceTruthVerified'])
