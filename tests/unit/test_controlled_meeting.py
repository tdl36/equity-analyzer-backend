"""Synthetic automatic package tests. No provider calls or application database."""
import copy
import json
import unittest
from unittest.mock import Mock
import controlled_meeting as m
import consolidated_notes as c
import investor_meeting_note as note
import summary_lab
from test_consolidated_notes import SOURCE, responses
from test_investor_note_claims import SOURCE as CLAIM_SOURCE, claims, decisions, draft, final
from test_audio_lab_atomic import AtomicAudioLabTests


class ControlledAudioIntentTests(AtomicAudioLabTests):
    def prepare(self):
        return summary_lab.prepare_controlled_audio_branch(self.cur, 'summary-1', 'audio-1',
                    'Example', 'Complete synthetic source', {'title': 'Example'})

    def test_identity_is_the_saved_preview_and_source_only(self):
        jid=self.prepare()
        row=self.db.execute('SELECT * FROM summary_lab_experiments').fetchone()
        self.assertEqual(jid,c.identity('summary-1','Complete synthetic source')[0])
        self.assertEqual(json.loads(row['state'])['investorContext'],{'sourceOnly':True})
        self.assertEqual(row['source_job_id'],'controlled-audio:audio-1')


class ControlledPackageTests(unittest.TestCase):
    def supporting_responses(self):
        data=responses()
        for index,packet in enumerate(m.PACKETS.values(),2):
            data[index]['sections']={k:v for k,v in data[index]['sections'].items() if k in packet}
        return data

    def test_preserves_qa_assessment_and_old_profile(self):
        state=m.initial_state(c.identity('s',SOURCE)[1]);state.pop('meetingEdition')  # Frozen v1 fixture
        # A blocked claim inventory still leaves complete supporting notes reviewable.
        bad=decisions();bad['omissions']=[{'required':True,'reason':'Missing evidence','evidenceIds':['S1']}]
        ask=Mock(side_effect=[json.dumps(x) for x in self.supporting_responses()+[claims(),bad,{'updates':[],'additions':[]},{'decisions':[],'coverageChecks':[{'id':'R1','covered':False,'claimIds':[]}]}]])
        m.generate(SOURCE,state,ask,lambda _:None)
        self.assertEqual(state['reviewStatus'],'needs_review')
        self.assertNotIn('investor_note',state['sections'])
        self.assertEqual(set(state['sections']),set(m.KEYS)-{'investor_note','qa_private'})
        self.assertIn('qa_concise',state['sections']);self.assertIn('meeting_assessment',state['sections'])
        self.assertIn('expanded_brief',c.PACKETS['overview'])
        n=ask.call_count;m.generate(SOURCE,state,ask,lambda _:None);self.assertEqual(ask.call_count,n)

    def test_full_package_saves_both_phases_and_reuses_every_response(self):
        state=m.initial_state('hash');state.pop('meetingEdition')  # Frozen v1 fixture
        state.pop('editorialPolicy')  # Frozen pre-editorial response fixture.
        ask=Mock(side_effect=[json.dumps(x) for x in self.supporting_responses()+[claims(),decisions(),draft(),final()]])
        m.generate(SOURCE+' '+CLAIM_SOURCE,state,ask,lambda _:None)
        self.assertEqual(set(state['sections']),set(m.KEYS)-{'qa_private'})
        self.assertEqual(ask.call_count,11)
        self.assertTrue(state['supportingComplete']);self.assertTrue(state['investorComplete'])
        self.assertTrue(c.resumable(state))
        m.generate(SOURCE+' '+CLAIM_SOURCE,state,ask,lambda _:None)
        self.assertEqual(ask.call_count,11)

    def test_uncertain_note_call_does_not_repeat_supporting_or_itself(self):
        state=m.initial_state('hash');state.pop('meetingEdition')  # Frozen v1 fixture
        ask=Mock(side_effect=[json.dumps(x) for x in self.supporting_responses()]+[TimeoutError()])
        with self.assertRaises(TimeoutError):m.generate(SOURCE,state,ask,lambda _:None)
        self.assertTrue(state['supportingComplete']);self.assertFalse(c.resumable(state))
        n=ask.call_count
        with self.assertRaisesRegex(ValueError,'uncertain'):m.generate(SOURCE,state,ask,lambda _:None)
        self.assertEqual(ask.call_count,n)

    def test_source_only_writer_and_context_have_no_invented_approval(self):
        state=m.initial_state('hash');state.pop('meetingEdition')  # Frozen v1 fixture
        ask=Mock(side_effect=[json.dumps(x) for x in [claims(),decisions(),draft(),final()]])
        note.generate(CLAIM_SOURCE,state,ask,lambda _:None)
        self.assertEqual(note.context_items(state['investorContext']),[])
        self.assertEqual(set(state['claimEvidence']),{'S1'})
        self.assertIn('SOURCE-ONLY MODE',ask.call_args_list[2].args[1])
        self.assertTrue(all('SOURCE-ONLY MODE' in call.args[0] for call in ask.call_args_list))
        self.assertFalse(state['qualityGate']['investorAccepted'])
        self.assertIn('investor_note',state['sections'])
        with self.assertRaises(ValueError):note.normalize_context({'sourceOnly':True})

    def test_package_exports_only_shareable_views(self):
        row={'title':'Test','output_mode':c.VERSION,'state':m.initial_state('hash')}
        row['state']['sections']={k:'Private assessment' if k=='meeting_assessment' else k for k in m.KEYS}
        out=summary_lab.export_row(row)
        self.assertIn('Investor Meeting Note',out['summary'])
        self.assertIn('Concise Q&amp;A',out['summary'])
        self.assertNotIn('Private assessment',out['summary'])
        self.assertIn('Private assessment',summary_lab.export_row(row,'meeting_assessment')['summary'])
