import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import scripts.run_direct_meeting_candidate as runner

class FinalCorrectionTests(unittest.TestCase):
 def test_legacy_blind_correction_is_disabled_without_mutating_parent(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'final.json').write_text('{"original":true}')
   with patch.object(runner,'Pilot',side_effect=AssertionError('No model or mutation')):
    with self.assertRaisesRegex(ValueError,'blind correction is disabled'):runner.final_correct(root)
   self.assertEqual((root/'final.json').read_text(),'{"original":true}')
   self.assertEqual(len(list(root.iterdir())),1)
