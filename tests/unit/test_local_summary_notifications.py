import tempfile,unittest
from pathlib import Path
from unittest.mock import Mock
import local_summary_notifications as n

class NotificationsTests(unittest.TestCase):
 def test_start_completion_and_failure_are_distinct_and_deduplicated(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);sender=Mock(return_value=True)
   row={'status':'observed','startedAlerted':True,'stamp':[123,456]};inv={'files':{'HUM_[CEO].m4a':row}}
   n.sync(inv,root,sender);n.sync(inv,root,sender)
   self.assertEqual(sender.call_count,1)
   row.update(status='complete',progress='Ready for review.',reviewUrl='/?reviewSummary=id#view=summary')
   n.sync(inv,root,sender);n.sync(inv,root,sender)
   self.assertEqual(sender.call_count,2);self.assertIn('https://charlie-deployment',sender.call_args.args[0])
   inv['files']['failed.m4a']={'status':'extracting','stamp':[1,2]}
   n.sync(inv,root,sender)
   inv['files']['failed.m4a'].update(status='attention',progress='Local processing stopped.')
   n.sync(inv,root,sender)
   self.assertEqual(sender.call_count,4);self.assertIn('needs attention',sender.call_args.args[0])
 def test_historical_outputs_not_backfilled_and_delivery_failure_does_not_raise(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);sender=Mock(side_effect=TimeoutError)
   inv={'files':{'old':{'status':'complete'},'failed-old':{'status':'attention'},'new':{'status':'queued','stamp':[1,2]}}}
   n.sync(inv,root,sender)
   self.assertEqual(sender.call_count,1)
   self.assertTrue(inv['files']['new']['telegramTracking'])
   self.assertNotIn('telegramTracking',inv['files']['old'])
