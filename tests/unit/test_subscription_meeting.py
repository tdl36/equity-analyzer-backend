import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import subscription_meeting as s

class SubscriptionTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
  self.root=Path(self.tmp.name);self.state={'progress':'one','calls':{'one':{'status':'submitted'}}}
 def test_environment_excludes_keys_and_overrides(self):
  with patch.dict(os.environ,{'OPENAI_API_KEY':'secret','CODEX_API_KEY':'secret','ANTHROPIC_API_KEY':'secret','CODEX_HOME':'override','OPENAI_BASE_URL':'override'}):
   env=s.clean_environment()
  self.assertFalse(any(k in env for k in ('OPENAI_API_KEY','CODEX_API_KEY','ANTHROPIC_API_KEY','CODEX_HOME','OPENAI_BASE_URL')))
 def test_launchd_path_includes_codex_runtime_without_provider_credentials(self):
  with patch.dict(os.environ,{'PATH':'/usr/bin:/bin','HOME':'/Users/test','OPENAI_API_KEY':'secret'},clear=True):
   env=s.clean_environment()
  self.assertEqual(env['PATH'],'/opt/homebrew/bin:/usr/bin:/bin')
  self.assertEqual(env['HOME'],'/Users/test');self.assertNotIn('OPENAI_API_KEY',env)
 def test_api_key_login_blocks_before_submission(self):
  run=Mock(return_value=SimpleNamespace(returncode=0,stdout='Logged in using an API key',stderr=''))
  adapter=s.CodexSubscription(self.root,self.state,lambda _:None,process=run)
  with self.assertRaises(s.BeforeSubmission):adapter('sys','prompt',100)
  self.assertEqual(run.call_count,1);self.assertFalse(list((self.root/'calls').glob('*/receipt.json')))
 def test_completed_output_is_saved_and_reconciled_without_new_call(self):
  def process(cmd,**kwargs):
   if cmd[1:]==['login','status']:return SimpleNamespace(returncode=0,stdout='Logged in using ChatGPT',stderr='')
   self.assertIn('--ignore-user-config',cmd);self.assertIn('forced_login_method="chatgpt"',cmd)
   Path(cmd[cmd.index('--output-last-message')+1]).write_text('{"ok":true}')
   kwargs['stdout'].write('{"type":"turn.completed","usage":{"input_tokens":12,"output_tokens":4}}\n')
   return SimpleNamespace(returncode=0)
  run=Mock(side_effect=process);adapter=s.CodexSubscription(self.root,self.state,lambda _:None,process=run)
  self.assertEqual(adapter('sys','prompt',100),'{"ok":true}')
  adapter.reconcile();self.assertEqual(self.state['calls']['one']['raw'],'{"ok":true}')
  self.assertEqual(run.call_count,2)
  with self.assertRaisesRegex(RuntimeError,'already attempted'):adapter('sys','prompt',100)
  self.assertEqual(run.call_count,2)
 def test_timeout_is_never_resubmitted(self):
  run=Mock(side_effect=[SimpleNamespace(returncode=0,stdout='Logged in using ChatGPT',stderr=''),subprocess.TimeoutExpired('codex',1)])
  adapter=s.CodexSubscription(self.root,self.state,lambda _:None,process=run)
  with self.assertRaises(subprocess.TimeoutExpired):adapter('sys','prompt',100)
  with self.assertRaisesRegex(RuntimeError,'already attempted'):adapter('sys','prompt',100)
  self.assertEqual(run.call_count,2)
 def test_known_call_limit_blocks_without_launch(self):
  run=Mock();adapter=s.CodexSubscription(self.root,self.state,lambda _:None,max_calls=0,process=run)
  with self.assertRaises(s.BeforeSubmission):adapter('sys','prompt',100)
  run.assert_not_called()
 def test_checkpoint_atomic_and_private(self):
  p=self.root/'state.json';s.save_json(p,{'step':'one'});s.save_json(p,{'step':'two'})
  self.assertEqual(json.loads(p.read_text()),{'step':'two'});self.assertEqual(p.stat().st_mode & 0o777,0o600)
 def test_changed_input_stops_before_any_model(self):
  s.save_json(self.root/'input.json',{'parentSummaryId':'a','source':'new'})
  s.save_json(self.root/'state.json',{'subscriptionIdentity':{'sourceHash':'old'}})
  with self.assertRaisesRegex(ValueError,'frozen'):s.run(self.root)
 def test_crash_after_completed_event_recovers_without_model_call(self):
  folder=self.root/'calls'/s.sha('one');folder.mkdir(parents=True)
  s.save_json(folder/'receipt.json',{'step':'one','status':'submitted'})
  (folder/'answer.txt').write_text('{"ok":true}')
  (folder/'events.jsonl').write_text('{"type":"turn.completed","usage":{"output_tokens":4}}\n')
  process=Mock();adapter=s.CodexSubscription(self.root,self.state,lambda _:None,process=process)
  adapter.reconcile();process.assert_not_called()
  self.assertEqual(self.state['calls']['one']['status'],'received')
  self.assertTrue(json.loads((folder/'receipt.json').read_text())['recovered'])
 def test_changed_received_output_is_not_replayed(self):
  folder=self.root/'calls'/s.sha('one');folder.mkdir(parents=True)
  s.save_json(folder/'receipt.json',{'step':'one','status':'received','answerHash':s.sha('{"ok":true}')})
  (folder/'answer.txt').write_text('{"different":true}')
  adapter=s.CodexSubscription(self.root,self.state,lambda _:None,process=Mock())
  with self.assertRaisesRegex(ValueError,'changed'):adapter.reconcile()
  self.assertEqual(self.state['calls']['one']['status'],'submitted')

 def test_withheld_note_is_not_reported_as_generated_or_publishable(self):
  s.save_json(self.root/'input.json',{'parentSummaryId':'a','source':'original'})
  def withheld(source,state,ask,save):
   state.update(investorComplete=True,reviewStatus='needs_review',progress='Note withheld')
   save(state)
  with patch('controlled_meeting.generate',side_effect=withheld):s.run(self.root)
  self.assertEqual(json.loads((self.root/'status.json').read_text())['status'],'withheld')
  with self.assertRaisesRegex(ValueError,'withheld'):s.package(self.root)
