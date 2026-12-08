"""Bounded editorial compression with frozen before/after coverage and no QA mutation."""
import copy
import json
import re
from thesis_imports import digest

POLICY='investor-editorial-v1'
RULES='''Write like an experienced investor sharing useful meeting notes.
Remove repetitive caution, repeated attribution, generic transitions and boilerplate such as
"remains unquantified" when no material estimate was requested or needed. State each real
uncertainty once, close to the relevant proposition; preserve conditional language and explicit
nonanswers to material questions. Never upgrade expectations to facts or erase downside.
Merge repeated facts, not distinct facts. Retain all unique material figures, periods, units,
comparisons, examples, causal mechanisms, qualifications, disagreements and unresolved debates.
Do not invent investor conviction, personal attendance, estimates or thesis changes.
No broker names, recording/transcript language or unidentified-speaker labels in shareable prose.
Investor Note: short thesis-relevant headings, readable bullets, minimal quotes; normally
850–1050 words for a long meeting. Meeting Notes: natural working-note bullets grouped by topic,
short fragments where clear, normally 1000–1350 words. This is not another executive summary.
Retain the breadth and useful detail of the existing notes; consolidate repetitions rather than
replacing substance with vague summaries. Preserve substance over a hard length cap.
The complete Q&A and separate Meeting Assessment are protected and are not editing targets.
'''


def paragraphs(text):
    return {f'P{i+1}':v for i,v in enumerate(re.split(r'\n\s*\n',text.strip())) if v.strip()}


def validate_review(review,blocks,keys):
    rows=review.get('sections')
    if not isinstance(rows,list) or len(rows)!=len(keys) or {r.get('key') for r in rows}!=set(keys):raise ValueError('Both editorial sections require independent decisions.')
    for row in rows:
        k=row['key'];checks=row.get('coverageChecks')
        fields=('meaningPreserved','materialDetailsPreserved','noNewClaims','editorialImproved')
        if any(type(row.get(f)) is not bool for f in fields) or not isinstance(row.get('issues'),list) or any(not isinstance(x,str) for x in row['issues']):raise ValueError('Editorial decision incomplete.')
        if not isinstance(checks,list) or len(checks)!=len(blocks[k]) or {x.get('beforeId') for x in checks}!=set(blocks[k]) or any(type(x.get('preserved')) is not bool or not isinstance(x.get('reason'),str) or not x['reason'].strip() for x in checks):raise ValueError('Every original paragraph needs an independent coverage judgment.')
    return rows


def merge_fallback_review(previous,fresh,affected):
    """Only changed coverage can replace an earlier judgment on frozen source/text."""
    old={r['key']:r for r in previous};result=[];reused={}
    for row in fresh:
        k=row['key'];prior={c['beforeId']:c for c in old[k]['coverageChecks']}
        merged=copy.deepcopy(row)
        merged['coverageChecks']=[copy.deepcopy(c if c['beforeId'] in affected[k] else prior[c['beforeId']]) for c in row['coverageChecks']]
        reused[k]=[c['beforeId'] for c in row['coverageChecks'] if c['beforeId'] not in affected[k]]
        covered=all(c['preserved'] for c in merged['coverageChecks'])
        merged['meaningPreserved']=covered
        merged['materialDetailsPreserved']=covered
        # New-claim and editorial judgments remain required; never promote those.
        result.append(merged)
    return result,reused


def generate(source,state,ask,save,api):
    if state.get('editorialPolicy')!=POLICY or state.get('editorialComplete'):return
    keys=('investor_note','meeting_notes')
    if not all(state.get('sections',{}).get(k) for k in keys):return
    if not state.get('editorialInput'):
        state['editorialInput']={k:state['sections'][k] for k in keys};save(state)
    before=state['editorialInput'];blocks={k:paragraphs(v) for k,v in before.items()}
    fingerprint=digest({'source':source,'before':before,'policy':POLICY})
    candidate=api.saved_call(state,'Editorial compression '+fingerprint[:12],RULES+('\nMeeting Notes: preserve raw working-note bullets/fragments, abbreviations and topic order. No polished introduction, ranked conclusions, stock stance or report-like paragraphs. Investor Note remains polished.\n' if state.get('meetingEdition')=='meetings-v2' else '')+'''
Return {"sections":{"investor_note":{"paragraphs":[{"id":"N1","text":"Markdown paragraph"}],"coverage":[{"beforeId":"P1","afterIds":["N1"],"reason":"retained / merged duplicate / removed empty boilerplate"}]},"meeting_notes":{...}}}.
Each original paragraph ID needs exactly one coverage row. Every substantive original point
must map to new paragraphs. Empty afterIds is allowed only for a redundant heading or empty
boilerplate, never a unique material fact, qualification or nonanswer. Include all preserved
information in the returned prose; coverage explanations are private and do not replace it.
No new numbers, facts, implications or themes. Do not copy facts from an unrelated benchmark.
BEFORE:\n'''+json.dumps(blocks),ask,save,12000)
    proposed={};issues=[]
    for k in keys:
        row=candidate.get('sections',{}).get(k,{})
        ps=row.get('paragraphs',[]);coverage=row.get('coverage',[])
        if not isinstance(ps,list) or not ps or any(not isinstance(p,dict) or not isinstance(p.get('id'),str) or not isinstance(p.get('text'),str) or not p['text'].strip() for p in ps):raise ValueError('Editorial paragraphs invalid.')
        ids={p['id'] for p in ps}
        if len(ids)!=len(ps):raise ValueError('Editorial paragraph IDs duplicated.')
        if not isinstance(coverage,list) or any(not isinstance(c,dict) or c.get('beforeId') not in blocks[k] or not isinstance(c.get('afterIds'),list) or any(i not in ids for i in c['afterIds']) or not isinstance(c.get('reason'),str) or not c['reason'].strip() for c in coverage):raise ValueError('Editorial coverage links invalid.')
        if len(coverage)!=len(blocks[k]) or {c['beforeId'] for c in coverage}!=set(blocks[k]):raise ValueError('Editorial coverage must account for every original paragraph once.')
        text='\n\n'.join(p['text'] for p in ps)
        from investor_note_claims import numbers
        if numbers(text)-numbers(before[k]):issues.append(k+': editorial draft introduced a numerical token.')
        proposed[k]=text
    review_prompt='''Independently assess each edited section. Do not rewrite or invent new coverage requirements.
Return {"sections":[{"key":"investor_note","meaningPreserved":true,"materialDetailsPreserved":true,"noNewClaims":true,"editorialImproved":true,"coverageChecks":[{"beforeId":"P1","preserved":true,"reason":"specific comparison"}],"issues":[]}]} with both section keys and every original paragraph checked exactly once.
Compare actual prose, not the editor's assurances or coverage explanations. Check numerical
scope, attribution, timing, qualifications, uncertainty, disagreement, examples and meaningful
nonanswers. Merging duplicates and removing empty boilerplate is desirable. Do not require
repeating uncertainty already clear in the same topic. Do not demand every adjacent source fact;
coverage is frozen to the original sections. Original evidence resolves whether a wording change
alters meaning. Flag new inaccuracies or newly lost qualifications; pre-existing issues do not
become permission to add or fabricate facts. A section that loses substance must fail.
Judge whether repetition and length materially improve while keeping the usable detail.
'''+RULES+'\nBEFORE:\n'+json.dumps(blocks)+'\nPROPOSED:\n'+json.dumps(candidate)+'\nORIGINAL EVIDENCE:\n'+source
    review=api.saved_call(state,'Editorial preservation check '+fingerprint[:12],review_prompt,ask,save,10000)
    rows=validate_review(review,blocks,keys)
    targets={}
    for row in rows:
        k=row['key'];bad={x['beforeId'] for x in row['coverageChecks'] if not x['preserved']}
        ids={i for c in candidate['sections'][k]['coverage'] if c['beforeId'] in bad for i in c['afterIds']}
        for para in candidate['sections'][k]['paragraphs']:
            if para['id'] in ids or numbers(para['text'])-numbers(before[k]):targets[k+':'+para['id']]=para['text']
    if targets:
        repairs=api.saved_call(state,'Editorial targeted repair '+fingerprint[:12],RULES+'\nRepair ONLY these paragraph IDs; leave all other prose and all coverage links unchanged. Restore omitted material details and original strength/timing of claims. Keep existing cuts elsewhere. Use original numerical notation exactly, including abbreviated years. Do not resolve pre-existing source disputes by inventing attribution. Return {"edits":[{"id":"section:paragraph-id","text":"complete replacement paragraph"}]}, exactly one for every target.\nTARGETS:\n'+json.dumps(targets)+'\nBEFORE:\n'+json.dumps(blocks)+'\nCANDIDATE:\n'+json.dumps(candidate)+'\nFROZEN FINDINGS:\n'+json.dumps(review),ask,save,6500)
        edits=repairs.get('edits')
        if not isinstance(edits,list) or len(edits)!=len(targets) or any(not isinstance(x,dict) or x.get('id') not in targets or not isinstance(x.get('text'),str) or not x['text'].strip() for x in edits) or {x['id'] for x in edits}!=set(targets):raise ValueError('Targeted editorial repair must address exactly the flagged paragraphs.')
        candidate=copy.deepcopy(candidate);lookup={x['id']:x['text'] for x in edits}
        for k in keys:
            for para in candidate['sections'][k]['paragraphs']:
                para['text']=lookup.get(k+':'+para['id'],para['text'])
            proposed[k]='\n\n'.join(p['text'] for p in candidate['sections'][k]['paragraphs'])
        state['editorialRepair']={'targets':list(targets),'beforeReview':review,'edits':edits}
        save(state)
        review=api.saved_call(state,'Editorial repaired preservation check '+fingerprint[:12],review_prompt.split('\nPROPOSED:\n')[0]+'\nPROPOSED:\n'+json.dumps(candidate)+'\nORIGINAL EVIDENCE:\n'+source+'\nEarlier findings define the repair scope; do not expand coverage. Check the repaired text independently. Known source issues carried unchanged from the original are separate review warnings, not editorial regressions.\nEARLIER FINDINGS:\n'+json.dumps(review),ask,save,10000)
        rows=validate_review(review,blocks,keys)
        issues=[k+': editorial draft introduced a numerical token.' for k in keys if numbers(proposed[k])-numbers(before[k])]
    restorations={}
    for row in rows:
        k=row['key'];bad={x['beforeId'] for x in row['coverageChecks'] if not x['preserved']}
        links={x['beforeId']:x['afterIds'] for x in candidate['sections'][k]['coverage']}
        # Conservative fallback is only defined for directly addressable paragraphs.
        # Multi-paragraph restructuring remains withheld rather than guessed.
        if bad and all(len(links[x])==1 for x in bad):
            for ident in {links[x][0] for x in bad}:
                restorations[k+':'+ident]='\n\n'.join(text for bid,text in blocks[k].items() if bid in bad and links[bid]==[ident])
    if restorations:
        candidate=copy.deepcopy(candidate)
        for k in keys:
            for para in candidate['sections'][k]['paragraphs']:
                key=k+':'+para['id']
                if key in restorations:
                    original=restorations[key]
                    heading=re.match(r'^(#{1,6}[^\n]+)\n',para['text'])
                    para['text']=(heading.group(1)+'\n\n' if heading and not original.lstrip().startswith('#') else '')+original
            proposed[k]='\n\n'.join(p['text'] for p in candidate['sections'][k]['paragraphs'])
        state['editorialFallback']={'beforeReview':review,'restoredParagraphs':list(restorations),'method':'exact_original_text'};save(state)
        changed_keys=[k for k in keys if any(x.startswith(k+':') for x in restorations)]
        spec=review_prompt.split('\nBEFORE:\n')[0].replace('with both section keys','with only these section keys: '+', '.join(changed_keys))
        checked=api.saved_call(state,'Editorial conservative fallback check '+fingerprint[:12],spec+'\nBEFORE:\n'+json.dumps({k:blocks[k] for k in changed_keys})+'\nPROPOSED:\n'+json.dumps({'sections':{k:candidate['sections'][k] for k in changed_keys}})+'\nORIGINAL EVIDENCE:\n'+source+'\nFailed passages were restored verbatim from the original. Verify that surrounding compression still preserves coverage. Do not require solving a pre-existing source issue to accept an editorial improvement. Report those separately in issues.',ask,save,10000)
        affected={k:{c['beforeId'] for c in candidate['sections'][k]['coverage'] if any(k+':'+pid in restorations for pid in c['afterIds'])} for k in changed_keys}
        checked_rows=validate_review(checked,blocks,changed_keys)
        merged,reused=merge_fallback_review(rows,checked_rows,affected)
        state['editorialFallback'].update(rawReview=checked,reusedCoverageIds=reused,changedCoverageIds={k:sorted(v) for k,v in affected.items()},headingPreserved=True)
        updated={r['key']:r for r in merged}
        rows=[updated.get(row['key'],row) for row in rows]
        review={'sections':rows}
        issues=[k+': editorial draft introduced a numerical token.' for k in keys if numbers(proposed[k])-numbers(before[k])]
    accepted=[]
    fields=('meaningPreserved','materialDetailsPreserved','noNewClaims','editorialImproved')
    for row in rows:
        k=row['key'];checks=row['coverageChecks']
        if all(row[f] for f in fields) and all(x['preserved'] for x in checks) and not any(i.startswith(k+':') for i in issues):
            state['sections'][k]=proposed[k];accepted.append(k)
        else:issues.append(k+': editorial candidate withheld; previous version retained.')
        issues.extend(k+': '+x for x in row['issues'])
    state['editorialReview']={'policy':POLICY,'inputHash':fingerprint,'review':review,'acceptedSections':accepted,'outputHashes':{k:digest(state['sections'][k]) for k in keys},'beforeWords':{k:len(before[k].split()) for k in keys},'afterWords':{k:len(state['sections'][k].split()) for k in keys},'priorClaimChecksApplyToPreEditorialText':True,'investorAccepted':False}
    state['editorialIssues']=issues;state['editorialComplete']=True;save(state)
