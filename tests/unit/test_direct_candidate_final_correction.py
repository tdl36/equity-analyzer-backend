import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import scripts.run_direct_meeting_candidate as runner
from direct_meeting_candidate import REQUIRED

SOURCE='How is demand? Demand could improve if supply stabilizes.'
def package():
 return {'sections':{k:'Distinct saved '+k for k in REQUIRED},'qaEntries':[{'id':'Q1','question':'How is demand?','concise':'Demand will improve.','detailed':'Demand could improve if supply stabilizes.','working':'Demand could improve; supply matters.','question_anchor':'How is demand?','answer_anchor':'Demand could improve if supply stabilizes.','visibility':'public','source_uncertainties':[]}]}
class FinalCorrectionTests(unittest.TestCase):
 def test_saved_parent_unchanged_and_child_requires_independent_review(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);data=package()
   files={'result.json':{'automaticFinalVerification':False},'input.json':{'source':SOURCE,'title':'Synthetic','parentSummaryId':'p'},'final.json':data,'final-audit.json':{'allQuestionsCovered':True,'issues':[{'severity':'material','detail':'Overstated certainty','sourceAnchors':['Demand could improve if supply stabilizes.']}]},'terminology.json':{'review':{'corrections':[],'unresolved':[]}}}
   for name,value in files.items():(root/name).write_text(json.dumps(value))
   prior={p.name:p.read_bytes() for p in root.iterdir()}
   folder=root/'steps'/'final_correction'/'calls'/'a';folder.mkdir(parents=True)
   (folder/'receipt.json').write_text(json.dumps({'startedAt':10,'seconds':1,'usage':{}}))
   repair={'patches':[{'target':'qa:Q1:concise','before':'Demand will improve.','after':'Demand could improve if supply stabilizes.','sourceAnchors':['Demand could improve if supply stabilizes.']}],'qa_additions':[]}
   fake=SimpleNamespace(source=SOURCE,call=Mock(return_value=repair))
   with patch.object(runner,'Pilot',return_value=fake):result=runner.final_correct(root)
   for name,raw in prior.items():self.assertEqual((root/name).read_bytes(),raw)
   child=root/'final-correction';saved=json.loads((child/'final.json').read_text())
   self.assertEqual(saved['sections']['meeting_assessment'],data['sections']['meeting_assessment']);self.assertEqual(len(saved['qaEntries']),1)
   self.assertTrue(result['requiresBoundReview']);self.assertFalse(result['passed']);self.assertFalse((child/'final-audit.json').exists())
   (child/'final-audit.json').write_text(json.dumps({'allQuestionsCovered':True,'issues':[],'reviewedOutputHash':'wrong'}))
   with self.assertRaisesRegex(ValueError,'independent review'):runner.publish(child)
   fake.call.assert_called_once()
