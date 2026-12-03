"""Explicit source-bound editorial revisions on the existing durable Lab worker.

Never mutates original receipts or legacy notes. Each authorized revision has its own
call names; repeated requests reuse them. No automatic model repair/retry loop.
"""
import copy
import json
from thesis_imports import digest
import consolidated_notes as c
import investor_meeting_note as note

POLICY = '''Correct the saved draft against the ORIGINAL, not against its prior confidence.
Review directions identify suspected errors, not new evidence. Do not invent resolutions.
Preserve every question ID and order, every material answer, condition and nonanswer.
Distinguish long-run return requirements from guaranteed annual margins; hypothetical
examples from company facts; questioner premises from management confirmation; current
windows from conditional future political scenarios. Preserve exact comparison years.
If a number's denominator, unit, scope or period is unclear, state the supported qualitative
point and put exact unresolved wording in private_review. Never choose a plausible unit.
Keep post-meeting investor speculation, logistics, broker references and source-process
comments out of shareable views. No generic speaker labels. Confirmed meeting metadata
can identify the meeting; it cannot corroborate financial claims. Use quotations only when
wording itself is essential. No em dashes. Use compact bullets and natural investor prose.
Complete Q&A remains separate from the Meeting Assessment (answer quality, evasions,
questioning effectiveness and dynamics, not an investment recommendation).
'''


def prepare(state, source, body):
    findings = body.get('findings')
    if not isinstance(findings, str) or not findings.strip() or len(findings) > 20000:
        raise ValueError('Provide source-review findings, up to 20,000 characters.')
    metadata = body.get('meetingMetadata', '')
    if not isinstance(metadata, str) or len(metadata) > 1000:
        raise ValueError('Meeting metadata must be text, up to 1,000 characters.')
    if not state.get('supportingComplete') or not state.get('qaEntries'):
        raise ValueError('A complete saved supporting package is required before revision.')
    if not c.resumable(state):
        raise ValueError('An earlier paid call has an uncertain outcome; no revision submitted.')
    request = {'sourceHash': digest(source), 'findings': findings.strip(), 'meetingMetadata': metadata.strip()}
    ident = digest(request)[:20]
    if state.get('revision', {}).get('id') == ident:
        return False
    if state.get('revision') and not state.get('revisionComplete'):
        raise ValueError('Finish or diagnose the current revision before requesting another.')
    snapshot = {k: copy.deepcopy(state[k]) for k in ('sections','qaEntries','issues','inventory','audit','atomicClaims','allowedClaims','qualityGate','automaticSupportingReview','automaticNoteCorrection','automaticNoteReview','automaticClaimCorrection') if k in state}
    state.setdefault('revisionHistory', []).append({'beforeRevision': ident, 'snapshot': snapshot})
    state['revision'] = dict(request, id=ident)
    # A previous investor note remains in history, never masquerades as the revision.
    state.setdefault('sections', {}).pop('investor_note', None)
    for key in ('revisionComplete','revisionSupportingComplete','investorComplete','automaticSupportingComplete','automaticSupportingInputHash','automaticSupportingReview','automaticNoteCorrection','automaticNoteReview','automaticClaimCorrection'):
        state.pop(key, None)
    state['revisionIssues'] = []
    return True


def directions(state):
    r = state.get('revision')
    if not r:
        return ''
    return POLICY+'\nCONFIRMED MEETING METADATA (not financial evidence):\n'+r['meetingMetadata']+'\nREVIEW FINDINGS (verify against original):\n'+r['findings']


def revise(source, state, ask, save):
    r = state['revision']
    if digest(source) != r['sourceHash']:
        raise ValueError('Revision source changed; no call submitted.')
    if state.get('revisionSupportingComplete'):
        return
    original = state['revisionHistory'][-1]['snapshot']
    context = directions(state)+'\nORIGINAL SOURCE:\n'+source
    packets = [
        ('reader', {'quick_take':'120–200 words, 5–7 bullets; strict upper bound.',
                    'meeting_notes':'Compact thematic human notes, about 1,200–1,700 words; preserve all substantive topics, no private appendices.'}),
        ('assessment', {k:c.PACKETS['assessment'][k] for k in ('followup_questions','meeting_assessment','private_review','corrections_log')})]
    sections = {}
    for name, spec in packets:
        previous = {k:original['sections'].get(k,'') for k in spec}
        prompt = context+'\nRevise ONLY these sections: '+json.dumps(spec)+'\nPRIOR DRAFT (not evidence):\n'+json.dumps(previous)+'\nReturn {"sections":{"key":"Markdown"}}. All requested keys required. Follow-up questions: concise actionable bullets, no repetitive known/missing templates. Private assessment: 400–650 words. Private issues keep every unresolved financial ambiguity, not routine copyediting commentary.'
        result = note.saved_call(state, 'Revise '+name, prompt, ask, save, 14000)
        values = result.get('sections', {})
        if set(values) != set(spec) or any(not isinstance(v,str) or not v.strip() for v in values.values()):
            raise ValueError('Revision omitted a required section; original remains available.')
        sections.update(values)
    entries = []
    old = original['qaEntries']
    # Bound each response, not the source or the number of questions.
    for start in range(0,len(old),15):
        batch = old[start:start+15]
        prompt = context+'\nRevise these exact exchanges, in order, all three variants:\n'+json.dumps(batch)+'\nReturn {"exchanges":[{"id":"unchanged","question":"faithful compact question preserving all asks","concise":"short answer retaining material numbers, caveats and explicit nonanswers","detailed":"complete faithful answer, including examples and qualifications","working":"compact human shorthand bullets"}]}. Concise answers usually 30–70 words, at most 110 unless necessary for a genuinely complex multi-part question. Preserve substance over caps; remove biographies, repeated framing and filler. Do not omit an exchange or falsely answer an unanswered ask.'
        result = note.saved_call(state, 'Revise Q&A '+str(start+1), prompt, ask, save, 20000)
        rows = result.get('exchanges')
        if not isinstance(rows,list) or [v.get('id') for v in rows if isinstance(v,dict)] != [v['id'] for v in batch]:
            raise ValueError('Revised Q&A changed exchange coverage; originals remain available.')
        if any(any(not isinstance(v.get(k),str) or not v[k].strip() for k in ('question','concise','detailed','working')) for v in rows):
            raise ValueError('Revised exchange missing an answer variant.')
        entries.extend(rows)
    for view,key in [('concise','qa_concise'),('detailed','qa_detailed'),('working','qa_working')]:
        sections[key]='\n\n'.join('### '+v['id']+'\n\n**Q:** '+v['question']+'\n\n**A:**\n\n'+v[view] for v in entries)
    audit = note.saved_call(state, 'Revised supporting source check', context+
        '\nCheck ONLY the following NEW sections against the original and review findings. '
        'Do not assess legacy drafts or invent absent section names. Return '
        '{"issues":[{"section":"exact key","detail":"specific unresolved defect, not a nonissue",'
        '"severity":"material|editorial"}],"coverageNotes":["remaining loss or uncertainty"]}. '
        'Check year/units/denominators, hypothetical vs company facts, conditional margins, '
        'private commentary separation, and every explicit nonanswer. Never justify an ambiguous '
        'number by saying a plausible interpretation seems most consistent.\nNEW SECTIONS:\n'+json.dumps(sections), ask, save, 10000)
    if not isinstance(audit.get('issues'),list) or any(not isinstance(v,dict) or v.get('section') not in sections or not isinstance(v.get('detail'),str) for v in audit['issues']):
        raise ValueError('Revision audit refers to an absent view or has invalid findings.')
    state['revisionAudit'] = audit
    # Publish the supporting revision atomically only after every question/view exists.
    state['sections'].update(sections)
    state['qaEntries'] = entries
    issues = c.editorial_issues(sections, state.get('inventory',{}).get('broker_names',[]))
    if len(sections['quick_take'].split()) > 200:
        issues.append('Quick Take exceeds 200 words; editorial review required.')
    issues += ['Source review: '+v['section']+': '+v['detail'] for v in audit['issues']]
    state['revisionIssues'] = issues
    state['supportingIssues'] = issues
    state['revisionSupportingComplete'] = True
    save(state)


def editorial_corrections(state, source, body):
    """Apply explicit, source-anchored editorial patches; never investor acceptance.

    Receipts stay immutable. Exact old text and source fingerprints guard stale edits.
    Q&A patches update the canonical entries and all rendered variants together.
    """
    if body.get('sourceHash') != digest(source):
        raise ValueError('Source fingerprint differs; no edit applied.')
    patches=body.get('patches')
    if not isinstance(patches,list) or not 1<=len(patches)<=100:
        raise ValueError('Provide 1–100 exact editorial corrections.')
    ident=digest(body)
    if any(v.get('id')==ident for v in state.get('editorialCorrections',[])):
        return False
    if body.get('sectionsHash')!=digest(state.get('sections',{})):
        raise ValueError('Draft changed; reread before applying corrections.')
    sections=copy.deepcopy(state['sections']);entries=copy.deepcopy(state.get('qaEntries',[]))
    before=copy.deepcopy(sections)
    for patch in patches:
        if not isinstance(patch,dict) or any(not isinstance(patch.get(k),str) for k in ('section','before','after','reason','sourceAnchor')):
            raise ValueError('Each correction needs exact text, reason and source anchor.')
        key=patch['section'];old=patch['before'];new=patch['after']
        if key not in sections or not old or not patch['reason'].strip() or len(patch['sourceAnchor'])<8 or patch['sourceAnchor'] not in source:
            raise ValueError('Correction is not bound to this source and view.')
        if sections[key].count(old)!=1:
            raise ValueError('Correction target is absent or ambiguous.')
        sections[key]=sections[key].replace(old,new,1)
        view={'qa_concise':'concise','qa_detailed':'detailed','qa_working':'working'}.get(key)
        if view:
            matches=[v for v in entries if old in v.get(view,'')]
            if len(matches)!=1 or matches[0][view].count(old)!=1:
                raise ValueError('Q&A correction must target one answer, not a question or exchange ID.')
            matches[0][view]=matches[0][view].replace(old,new,1)
            if not matches[0][view].strip(): raise ValueError('Cannot remove an answer.')
        if not sections[key].strip(): raise ValueError('Cannot remove a view.')
    state.setdefault('editorialCorrections',[]).append({'id':ident,'kind':'assistant_source_review',
        'patches':copy.deepcopy(patches),'beforeSections':before,'beforeQaEntries':copy.deepcopy(state.get('qaEntries',[]))})
    state['sections']=sections;state['qaEntries']=entries
    state['reviewStatus']='needs_review'
    # Earlier model judgments describe pre-edit text; keep them, never imply revalidation.
    state['editorialReviewNotice']='Includes source-checked editorial corrections. Original model drafts retained; investor approval still required.'
    state['issues']=['Editorial corrections applied after generation; earlier model observations describe the prior draft.']+state.get('issues',[])
    return True


def correct_claims(state, source, body):
    """Freeze explicit source-review corrections, then recheck them with the model.

    This cannot mark a claim accepted/supported or remove required materiality.
    Original extraction and checks remain immutable; only the affected downstream
    stages get new call identities. Supporting Q&A is never regenerated here.
    """
    if body.get('sourceHash') != digest(source) or not c.resumable(state):
        raise ValueError('Changed source or uncertain paid call; no correction submitted.')
    ident=digest(body)
    if state.get('claimCorrectionId')==ident:return False
    if body.get('claimsHash')!=digest(state.get('atomicClaims',{})):
        raise ValueError('Claims changed; reread the saved inventory.')
    patches=body.get('patches')
    if not isinstance(patches,list) or not 1<=len(patches)<=50:
        raise ValueError('Provide explicit claim corrections.')
    allowed={'statement','subject','metric','value','unit','period','status','attribution','qualification','restricted'}
    overrides=copy.deepcopy(state.get('claimCorrections',{}))
    for p in patches:
        if not isinstance(p,dict) or p.get('id') not in state['atomicClaims'] or not isinstance(p.get('changes'),dict) or not p['changes'] or set(p['changes'])-allowed:
            raise ValueError('Unknown claim or prohibited correction field.')
        if not isinstance(p.get('reason'),str) or not p['reason'].strip() or not isinstance(p.get('sourceAnchor'),str) or len(p['sourceAnchor'])<8 or p['sourceAnchor'] not in source:
            raise ValueError('Claim correction requires a source anchor and reason.')
        if 'restricted' in p['changes'] and p['changes']['restricted'] is not True:
            raise ValueError('Cannot remove a disclosure restriction.')
        overrides.setdefault(p['id'],{}).update(p['changes'])
    additions=copy.deepcopy(state.get('claimAdditions',{}))
    for item in body.get('additions',[]):
        if not isinstance(item,dict) or not isinstance(item.get('claim'),dict) or not isinstance(item.get('sourceAnchor'),str) or len(item['sourceAnchor'])<8 or item['sourceAnchor'] not in source or not isinstance(item.get('reason'),str) or not item['reason'].strip():
            raise ValueError('Additional claim needs an exact source anchor and reason.')
        claim=item['claim'];cid=claim.get('id')
        if not isinstance(cid,str) or cid in state['atomicClaims'] or cid in additions:
            raise ValueError('Additional claim ID already exists.')
        additions[cid]=copy.deepcopy(claim)
    # Reuse the same schema/evidence checks; no direct support verdict can be supplied.
    import investor_note_claims
    combined={**state['atomicClaims'],**additions}
    trial={'claims':[dict(row,**overrides.get(k,{})) for k,row in combined.items()]}
    investor_note_claims.inventory(trial,state['claimEvidence'])
    state.setdefault('claimCorrectionHistory',[]).append({'id':ident,'patches':copy.deepcopy(patches),
        'beforeClaims':copy.deepcopy(state['atomicClaims']),'beforeGate':copy.deepcopy(state.get('qualityGate')),
        'beforeCheck':copy.deepcopy(state.get('claimSourceCheck')) if state.get('investorComplete') else None,
        'beforeCheckedClaimsHash':digest(state['atomicClaims']) if state.get('investorComplete') else None})
    state['claimCorrections']=overrides;state['claimAdditions']=additions;state['claimCorrectionId']=ident
    state.pop('investorComplete',None);state.pop('revisionComplete',None)
    if state.get('sections',{}).get('investor_note'):
        state['claimCorrectionHistory'][-1]['beforeNote']=state['sections'].pop('investor_note')
    return True
