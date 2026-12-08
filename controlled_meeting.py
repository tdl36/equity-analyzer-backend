"""Parallel, source-only meeting package using the existing Lab job and call ledger."""
import consolidated_notes as c
import investor_meeting_note as note
import meeting_quality as quality
import meeting_editorial
import meeting_terminology

PROFILE = 'automatic-controlled-meeting-v1'
KEYS = ('investor_note', 'quick_take', 'meeting_notes', 'qa_concise', 'qa_detailed',
        'qa_working', 'qa_private', 'followup_questions', 'meeting_assessment', 'private_review', 'corrections_log')
LABELS = {k: note.LABEL if k == 'investor_note' else c.LABELS[k] for k in KEYS}
PACKETS = {name: {k: v for k, v in packet.items() if k in KEYS}
           for name, packet in c.PACKETS.items()}


def initial_state(source_hash):
    return {'outputMode': c.VERSION, 'workflowProfile': PROFILE,
            'meetingEdition': 'meetings-v2', 'sourceHash': source_hash, 'sections': {}, 'issues': [],
            'editorialPolicy': meeting_editorial.POLICY, 'automaticQualityPolicy': quality.VERSION, 'generationRecipe': note.RECIPE, 'investorContext': {'sourceOnly': True},
            'contextPolicy': 'Source-only draft. No investor thesis or estimates have been approved for this meeting.'}


def generate(source, state, ask, save, baseline=None):
    if state.get('workflowProfile') != PROFILE:
        raise ValueError('Unknown controlled meeting profile.')
    meeting_terminology.prepare(source,state,ask,save)
    if not state.get('supportingComplete'):
        c.generate(source, state, ask, save, baseline, packets=PACKETS)
        state['supportingIssues'] = list(state.get('issues', []))
        state['supportingComplete'] = True
        save(state)
    if state.get('revision'):
        import meeting_revision
        meeting_revision.revise(source, state, ask, save)
    if quality.enabled(state):
        quality.supporting(source, state, ask, save, note)
    # Same flat call journal: an ambiguous call in either phase blocks resubmission.
    if not state.get('investorComplete'):
        note.generate(source, state, ask, save, baseline)
        state['investorIssues'] = list(state.get('issues', []))
        state['investorComplete'] = True
        save(state)
    meeting_editorial.generate(source,state,ask,save,note)
    if state.get('meetingEdition')=='meetings-v2':
        c.route_private_qa(state)
        state.setdefault('terminologyOriginalLog',state.get('sections',{}).get('corrections_log',''))
        meeting_terminology.append_log(state)
    state['issues'] = state.get('supportingIssues', []) + state.get('investorIssues', []) + state.get('editorialIssues', [])
    if state.get('revision'):
        state['revisionComplete'] = True
    state['completedSections'] = list(state['sections'])
    state['reviewStatus'] = 'needs_review' if state['issues'] or not state['sections'].get('investor_note') else 'ready_for_review'
    state['progress'] = ('Supporting notes saved; Investor Meeting Note withheld for evidence review'
                         if not state['sections'].get('investor_note') else 'Controlled meeting package saved for your review')
    save(state)
