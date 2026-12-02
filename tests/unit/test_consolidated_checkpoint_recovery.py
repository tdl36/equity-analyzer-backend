"""A database failure must not trigger another paid call or lose a received reply."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from psycopg2 import OperationalError
import consolidated_notes as c
import summary_lab

class CheckpointRecoveryTests(unittest.TestCase):
 def test_retries_only_idempotent_checkpoint(self):
  write=Mock(side_effect=[OperationalError(),OperationalError(),None]);sleep=Mock();value={'calls':{'stage':{'status':'submitted'}}}
  c.persist_checkpoint(write,value,sleep)
  self.assertEqual(write.call_count,3);self.assertEqual(sleep.call_count,2)
  self.assertTrue(all(call.args[0] is value for call in write.call_args_list))
 def test_checkpoint_outage_remains_bounded(self):
  write=Mock(side_effect=OperationalError())
  with self.assertRaises(OperationalError):c.persist_checkpoint(write,{},lambda _:None)
  self.assertEqual(write.call_count,3)
 def test_non_database_errors_not_retried(self):
  write=Mock(side_effect=ValueError('cancel'))
  with self.assertRaises(ValueError):c.persist_checkpoint(write,{},lambda _:None)
  write.assert_called_once()
 def test_stream_and_usage_database_failure_preserves_reply(self):
  attempts=[];state={}
  class Client:
   def __init__(self,**kw):attempts.append(kw);self.messages=self
   def __enter__(self):return self
   def __exit__(self,*args):pass
   def stream(self,**kw):return self
   def __iter__(self):return iter([object()])
   def get_final_message(self):return SimpleNamespace(stop_reason='end_turn',model='test',usage=SimpleNamespace(input_tokens=10,output_tokens=5),content=[SimpleNamespace(type='text',text='saved reply')])
  broken=Mock(side_effect=OperationalError())
  with patch('time.monotonic',side_effect=[0,20,20]):
   reply=summary_lab.ask_with_recovery('fake','test','sys','source',100,state,broken,client_factory=Client,on_usage=broken,preserve_response=True)
  self.assertEqual(reply,'saved reply');self.assertEqual(len(attempts),1)
  self.assertIn('checkpointWarning',state);self.assertEqual(state['usageReconciliation'][0]['usage']['output_tokens'],5)

if __name__=='__main__':unittest.main()
