import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
from contextlib import contextmanager
from flask import Flask,Blueprint
import requests
import local_summary_intake as m
import subscription_queue as q

class IntakeTests(unittest.TestCase):
 def test_restart_detects_new_files_without_reprocessing_existing(self):
  with tempfile.TemporaryDirectory() as d:
   folder=Path(d)/'folder';folder.mkdir();root=Path(d)/'state'
   (folder/'old.wav').write_bytes(b'old')
   self.assertEqual(m.scan(folder,root,now=0)[1],[])
   (folder/'new.wav').write_bytes(b'new')
   self.assertEqual(m.scan(folder,root,now=10)[1],[])
   self.assertEqual(m.scan(folder,root,now=31)[1],['new.wav'])
   (folder/'new.wav').write_bytes(b'changed')
   self.assertEqual(m.scan(folder,root,now=32)[1],[])
   self.assertEqual(m.scan(folder,root,now=53)[1],['new.wav'])
   self.assertEqual((folder/'old.wav').read_bytes(),b'old')
 def test_saved_extraction_and_idempotent_dispatch_survive_transport_loss(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)/'state';folder=Path(d)/'folder';folder.mkdir();(folder/'new.wav').write_bytes(b'audio')
   def extract(src,out):m.save(out,{'text':'Question: Growth? Answer: Ten percent, subject to demand.'})
   extractor=Mock(side_effect=extract);session=Mock();session.get.return_value.json.return_value={'generationModes':['simple-draft-v1']};session.post.side_effect=requests.Timeout()
   row={'status':'observed','historyChecked':True}
   with self.assertRaises(requests.Timeout):m.process(folder,'new.wav',row,session,'https://charlie',root,extractor)
   payload=copy.deepcopy(session.post.call_args.kwargs['json'])
   self.assertEqual(payload['generationMode'],'simple-draft-v1')
   session.post.side_effect=None;session.post.return_value.json.return_value={'id':'job','summaryId':'summary','reviewUrl':'review'}
   session.get.return_value.json.return_value={'generationModes':['simple-draft-v1'],'status':'needs_review','state':{'sections':{'investor_note':'Saved note'}}}
   m.process(folder,'new.wav',row,session,'https://charlie',root,extractor)
   self.assertEqual(extractor.call_count,1);self.assertEqual(session.post.call_args.kwargs['json'],payload)
   self.assertEqual(row['status'],'complete');self.assertEqual((folder/'new.wav').read_bytes(),b'audio')
   m.process(folder,'new.wav',row,session,'https://charlie',root,extractor)
   self.assertEqual(session.post.call_count,2)
   self.assertTrue(all(c.args[0].endswith('/subscription-intake') for c in session.post.call_args_list))
 def test_previously_submitted_legacy_mode_stays_frozen(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)/'state';folder=Path(d)/'folder';folder.mkdir();(folder/'new.wav').write_bytes(b'audio')
   def extract(src,out):m.save(out,{'text':'Saved original text'})
   session=Mock();session.post.side_effect=requests.Timeout()
   row={'status':'submitting','historyChecked':True,'dispatchMode':None}
   with self.assertRaises(requests.Timeout):m.process(folder,'new.wav',row,session,'base',root,extract)
   self.assertNotIn('generationMode',session.post.call_args.kwargs['json'])
   self.assertIsNone(row['dispatchMode']);session.get.assert_not_called()
 def test_file_specific_mode_checks_capability_and_freezes_dispatch(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)/'state';folder=Path(d)/'folder';folder.mkdir();(folder/'new.wav').write_bytes(b'audio')
   sha=hashlib.sha256(b'audio').hexdigest()
   m.save(root/'workflow-overrides.json',{'new.wav':{'fileHash':sha,'generationMode':'simple-draft-v1'}})
   def extract(src,out):m.save(out,{'text':'Saved original text'})
   session=Mock();session.get.return_value.json.return_value={'generationModes':[]}
   row={'status':'observed','historyChecked':True}
   with self.assertRaises(requests.RequestException):m.process(folder,'new.wav',row,session,'base',root,extract)
   session.post.assert_not_called()
   session.get.return_value.json.return_value={'generationModes':['simple-draft-v1'],'status':'running','state':{}}
   session.post.side_effect=requests.Timeout()
   with self.assertRaises(requests.Timeout):m.process(folder,'new.wav',row,session,'base',root,extract)
   self.assertEqual(session.post.call_args.kwargs['json']['generationMode'],'simple-draft-v1')
   m.save(root/'workflow-overrides.json',{})
   # Removing an override cannot change a frozen submission or the new default.
   with self.assertRaises(requests.Timeout):m.process(folder,'new.wav',row,session,'base',root,extract)
   self.assertEqual(session.post.call_count,2)
   self.assertEqual(row['dispatchMode'],'simple-draft-v1')
 def test_no_output_or_changed_bytes_never_launches_generation(self):
  with tempfile.TemporaryDirectory() as d:
   folder=Path(d);(folder/'new.wav').write_bytes(b'audio');session=Mock()
   with self.assertRaises(ValueError):m.process(folder,'new.wav',{'status':'observed','fileHash':'wrong'},session,'base',folder/'state')
   def extract(src,out):m.save(out,{'text':''})
   with self.assertRaises(ValueError):m.process(folder,'new.wav',{'status':'observed','historyChecked':True},session,'base',folder/'other',extract)
   session.post.assert_not_called()
 def test_telegram_start_survives_cloud_alert_failure_and_notifier_failure(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)/'state';folder=Path(d)/'folder';folder.mkdir();(folder/'new.wav').write_bytes(b'audio')
   inventory={'files':{'new.wav':{'status':'observed'}}};seen=[]
   def notifier(inv,path):
    seen.append(bool(inv['files']['new.wav'].get('telegramTracking')))
    raise RuntimeError('Telegram unavailable')
   with patch.object(m,'scan',return_value=(inventory,['new.wav'])),patch.object(m,'alert',side_effect=requests.Timeout),patch.object(m,'process') as process:
    m.once(folder,Mock(),'base',root,notifier=notifier)
   process.assert_called_once();self.assertIn(True,seen)
 def test_local_failure_is_visible_and_never_paid_fallback(self):
  with tempfile.TemporaryDirectory() as d:
   folder=Path(d)/'folder';folder.mkdir();root=Path(d)/'state';m.scan(folder,root,now=0)
   (folder/'new.wav').write_bytes(b'audio');m.scan(folder,root,now=1);session=Mock()
   with patch.object(m,'process',side_effect=RuntimeError('local unavailable')):
    m.once(folder,session,'base',root)
   row=json.loads((root/'inventory.json').read_text())['files']['new.wav'];self.assertEqual(row['status'],'attention')
   self.assertTrue(all(c.args[0]=='base/api/alerts' for c in session.post.call_args_list))

class LocalRouteTests(unittest.TestCase):
 def test_transaction_creates_only_subscription_work_and_reuses_exact_original(self):
  parents={};jobs={};queries=[]
  class Cursor:
   def execute(self,sql,args):
    self.sql=sql;self.args=args;queries.append(sql)
    if 'INSERT INTO meeting_summaries' in sql and "'local-transcript'" in sql:parents[args[0]]=args[2]
    if 'INSERT INTO summary_lab_experiments' in sql:jobs[args[0]]=json.loads(args[5])
   def fetchone(self):
    if self.sql.startswith('SELECT raw_notes'):return {'raw_notes':parents[self.args[0]]} if self.args[0] in parents else None
    if self.sql.startswith('SELECT id,state FROM summary_lab_experiments'):return {'id':self.args[0],'state':jobs[self.args[0]]} if self.args[0] in jobs else None
  @contextmanager
  def db(commit=False):yield None,Cursor()
  app=Flask(__name__);bp=Blueprint('local',__name__);q.register(bp,db,lambda:None,'v');app.register_blueprint(bp)
  client=app.test_client();url='/api/summary-lab/subscription-intake';body={'filename':'meeting.wav','fileHash':'a'*64,'source':'Original local transcript','localProcessing':True};headers={'Authorization':'ApiKey test'}
  self.assertEqual(client.post(url,json=body).status_code,403)
  first=client.post(url,json=body,headers=headers);second=client.post(url,json=body,headers=headers)
  self.assertEqual(first.status_code,202);self.assertTrue(second.json['reused']);self.assertEqual(first.json['id'],second.json['id'])
  self.assertEqual(len(jobs),1);self.assertFalse(any('UPDATE meeting_summaries' in x for x in queries))
  self.assertEqual(client.post(url,json={**body,'source':'Changed transcript'},headers=headers).status_code,409)
  self.assertEqual(len(jobs),1)
  self.assertEqual(client.post(url,json={**body,'generationMode':'simple-draft-v1'},headers=headers).status_code,409)
  selected=client.post(url,json={**body,'fileHash':'b'*64,'generationMode':'simple-draft-v1'},headers=headers)
  self.assertEqual(selected.status_code,202);self.assertEqual(jobs[selected.json['id']]['generationMode'],'simple-draft-v1')
 def test_validation_preserves_full_source_and_requires_local_hash(self):
  base={'filename':'meeting.wav','source':'Test source','fileHash':'a'*64,'localProcessing':True}
  for changes in ({'source':''},{'source':'x'*300001},{'fileHash':'wrong'},{'filename':'../audio.wav'},{'localProcessing':False}):
   with self.assertRaises(ValueError):q.intake_payload(dict(base,**changes))
  self.assertEqual(q.intake_payload(base)[2],base['source'])

class FolderRoutingTests(unittest.TestCase):
 def test_legacy_audio_route_rejects_folder_origin_before_credentials_or_generation(self):
  import ast
  source=Path('app_v3.py').read_text();tree=ast.parse(source)
  fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='auto_process_audio')
  fn.decorator_list=[];module=ast.Module(body=[fn],type_ignores=[])
  from flask import request,jsonify
  namespace={'request':request,'jsonify':jsonify,'SUMMARIES_FOLDER_ORIGIN':'summaries-folder'}
  exec(compile(ast.fix_missing_locations(module),'folder-route-test','exec'),namespace)
  app=Flask(__name__)
  with app.test_request_context(method='POST',data={'origin':'summaries-folder'}):
   response,status=namespace['auto_process_audio']();self.assertEqual(status,409)
   self.assertIn('no paid fallback',response.json['error'])
 def test_watcher_only_dispatches_local_intake(self):
  import ast
  tree=ast.parse(Path('charlie_local_agent.py').read_text())
  fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='check_for_new_audio')
  with patch.object(m,'poll') as poll:
   namespace={'SUMMARIES_DIR':'folder','CHARLIE_API':'base','_agent_headers':lambda:{'Authorization':'test'}}
   exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'watcher-route-test','exec'),namespace)
   namespace['check_for_new_audio']();poll.assert_called_once_with('folder','base',{'Authorization':'test'})

class LocalTranscriptionTests(unittest.TestCase):
 def test_repetitive_decoder_output_is_withheld_not_summarized(self):
  import sys
  from types import SimpleNamespace
  import local_audio_transcribe as audio
  with tempfile.TemporaryDirectory() as d:
   engine=Mock(return_value={'text':'We are testing the cost of the service. '*40,'segments':[]})
   with patch.dict(sys.modules,{'mlx_whisper':SimpleNamespace(transcribe=engine)}):
    with self.assertRaises(ValueError):audio.require_quality(audio.extract(Path(d)/'audio.wav',d))
   self.assertFalse(engine.call_args.kwargs['condition_on_previous_text'])
 def test_complete_local_text_is_not_rewritten_or_given_invented_speakers(self):
  import sys
  from types import SimpleNamespace
  import local_audio_transcribe as audio
  text='Question: Has a transaction been signed? Answer: No transaction has been signed.'
  with tempfile.TemporaryDirectory() as d:
   engine=Mock(return_value={'text':text,'segments':[{'start':0,'end':8,'text':text}],'language':'en'})
   with patch.dict(sys.modules,{'mlx_whisper':SimpleNamespace(transcribe=engine)}):result=audio.extract(Path(d)/'audio.wav',d)
   self.assertEqual(result['text'],text);self.assertFalse(result['speakerIdentification']);self.assertEqual(result['segments'][0]['end'],8)

class TranscriptionQualityGateTests(unittest.TestCase):
 def test_wrong_language_and_local_loop_block_even_in_long_meeting(self):
  import local_audio_transcribe as audio
  with self.assertRaises(ValueError):audio.require_quality({'text':'A substantial meeting about the company.', 'language':'nn'})
  text='Femke '*40 + ' '.join('unique'+str(i) for i in range(10000))
  with self.assertRaises(ValueError):audio.require_quality({'text':text,'language':'en'})
 def test_jargon_numbers_and_natural_repetition_preserved(self):
  import local_audio_transcribe as audio
  value={'text':'LNG, FID and Permian production: 1.2 million barrels. No, no, no. That is not guidance.', 'language':'en'}
  audio.require_quality(value)
  self.assertIn('1.2 million',value['text'])
 def test_english_is_explicit_and_translation_never_requested(self):
  import sys
  from types import SimpleNamespace
  import local_audio_transcribe as audio
  with tempfile.TemporaryDirectory() as d:
   engine=Mock(return_value={'text':'Growth remains subject to demand.', 'language':'en'})
   with patch.dict(sys.modules,{'mlx_whisper':SimpleNamespace(transcribe=engine)}):
    result=audio.extract(Path(d)/'audio.wav',d)
   self.assertEqual(engine.call_args.kwargs['language'],'en')
   self.assertEqual(engine.call_args.kwargs['task'],'transcribe')
   self.assertEqual(result['quality']['issues'],[])
 def test_cached_bad_audio_cannot_bypass_gate(self):
  with tempfile.TemporaryDirectory() as d:
   folder=Path(d);(folder/'meeting.wav').write_bytes(b'audio');session=Mock()
   def extract(src,out):m.save(out,{'text':'Saved bad language source', 'engine':'mlx-whisper-local','language':'nn'})
   with self.assertRaises(ValueError):m.process(folder,'meeting.wav',{'status':'observed','historyChecked':True},session,'base',folder/'state',extract)
   session.post.assert_not_called()

 def test_extended_low_confidence_blocks_without_deleting_words(self):
  import local_audio_transcribe as audio
  text='These are twelve or more uncertain words about the future of this business.'
  value={'text':text,'language':'en','segments':[{'start':10,'end':30,'text':text,'avg_logprob':-1.5}]}
  with self.assertRaises(ValueError):audio.require_quality(value)
  self.assertEqual(value['text'],text)
