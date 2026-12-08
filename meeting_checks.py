"""Independent correction groups and frozen, source-bound note coverage.

Uses the existing call journal. Never accepts research, retries or changes old receipts.
"""
import copy
import json
import re
from thesis_imports import digest

POLICY='source-correction-v3'



def contextual_evidence(source, evidence, api):
    """Attach exact preceding turn labels without changing passage bytes or identity.

    A label is source metadata, not verified identity. Never resolve generic speakers
    by inference. The opening label applies only until the next label in the passage.
    """
    passages={p['id']:p for p in api.evidence_passages(source)}
    labels=list(re.finditer(r'(?m)^([^\n:]{1,60}):[ \t]*',source))
    result=copy.deepcopy(evidence)
    for ident,row in result.items():
        passage=passages.get(ident)
        if row.get('origin')!='meeting' or not passage or row.get('text')!=passage['text']:
            continue
        preceding=next((m for m in reversed(labels) if m.start()<=passage['start']),None)
        if preceding:
            row['openingTurn']={'label':preceding.group(0),'sourceStart':preceding.start(),
                                'appliesUntilNextLabel':True,'identityInferred':False}
    return result


TURN_RULES = """Source excerpts may start inside an answer. openingTurn is the exact
preceding source label and its character offset; use it for the opening continuation
until a subsequent label in the excerpt changes the turn. Generic Speaker labels
remain unidentified; never map them to a named person by guesswork. Do not reject a
named attribution merely because its label precedes the excerpt when openingTurn
supplies that exact name. If identity remains unclear, preserve the supported point
without an unsupported personal attribution. Coverage must be judged against the
current repaired claims, not the wording of the old omission finding. A required
point is covered only by supported claims retaining its material qualifications.
"""

def freeze(claims, checked, source_hash):
    return {'sourceHash':source_hash,'requiredClaimIds':[k for k,v in claims.items() if v['required'] and not v['restricted']],
            'requirements':[dict(copy.deepcopy(v),id='R'+str(i+1)) for i,v in enumerate(checked['omissions']) if v['required']]}


def merge_check(claims, before, checked, changed, contract):
    """Reuse only byte-identical decisions; coverage IDs must be fully accounted for."""
    rows=checked.get('decisions',[])
    if not isinstance(rows,list) or any(not isinstance(d,dict) for d in rows):raise ValueError('Invalid changed-claim decisions.')
    ids=[d.get('id') for d in rows]
    if len(ids)!=len(set(ids)) or set(ids)!=set(changed):raise ValueError('Changed claims must be checked exactly once.')
    old={d['id']:d for d in before['decisions']}
    combined=rows+[copy.deepcopy(old[k]) for k in claims if k not in changed]
    supported={d['id'] for d in combined if d['verdict']=='supported' and all(d['checks'].values()) and not claims[d['id']]['restricted'] and claims[d['id']]['status']!='unclear'}
    requirements={r['id']:r for r in contract['requirements']}
    checks=checked.get('coverageChecks')
    if not isinstance(checks,list) or any(not isinstance(v,dict) for v in checks):raise ValueError('Missing frozen coverage checks.')
    ids=[v.get('id') for v in checks]
    if len(ids)!=len(set(ids)) or set(ids)!=set(requirements):raise ValueError('Every frozen coverage requirement needs a decision.')
    omissions=[]
    for v in checks:
        links=v.get('claimIds');covered=v.get('covered')
        if type(covered) is not bool or not isinstance(links,list) or any(x not in claims for x in links):raise ValueError('Invalid coverage decision.')
        if not covered or not links or not set(links)<=supported:
            omissions.append({k:x for k,x in requirements[v['id']].items() if k!='id'})
        else:
            for ident in links:claims[ident]['required']=True
    return {'decisions':combined,'omissions':omissions}


def prepare_claims(source,state,ask,save,api,c,q):
    baseline=state.get('qualityResume',{}).get('claims')
    evidence=contextual_evidence(source,state['claimEvidence'],api)
    if baseline:
        claims=copy.deepcopy(baseline['inventory']);checked=copy.deepcopy(baseline['check'])
    else:
        raw=api.saved_call(state,'Investor note atomic claims',c.EXTRACT+'\n'+q.RULES+'\n'+TURN_RULES+'\nEVIDENCE:\n'+json.dumps(evidence),ask,save,20000)
        claims=c.inventory(raw,evidence)
        checked=api.saved_call(state,'Investor note claim source check',c.CHECK+'\n'+q.RULES+'\n'+TURN_RULES+'\nCLAIMS:\n'+json.dumps(claims)+'\nEVIDENCE:\n'+json.dumps(evidence),ask,save,14000)
    # Validate the baseline before freezing anything, including all prior decisions.
    _,_,blocked=c.adjudicate(checked,claims,evidence)
    contract=copy.deepcopy(state.get('coverageContract') or freeze(claims,checked,digest(source)))
    if contract['sourceHash']!=digest(source):raise ValueError('Frozen note source changed.')
    state['coverageContract']=contract;save(state)
    if not blocked:return claims,checked
    failed={d['id']:d for d in checked['decisions'] if claims[d['id']]['required'] and not claims[d['id']]['restricted'] and (d['verdict']!='supported' or not all(d['checks'].values()))}
    evidence_ids={x for k in failed for x in claims[k]['evidenceIds']}
    evidence_ids.update(x for r in contract['requirements'] for x in r['evidenceIds'])
    selected={k:v for k,v in evidence.items() if k in evidence_ids}
    revision=digest({'claims':claims,'check':checked,'contract':contract,'turnContext':selected,'qualitativeFallback':'no-rejected-number-v1'})[:12]
    result=api.saved_call(state,'Scoped claim repairs v3 '+revision,q.RULES+'\n'+TURN_RULES+'\nRepair ONLY failed claims below and add ONLY claims needed for still-uncovered frozen requirements. Preserve unaffected fields; change rejected dimensions only. Do not append adjacent context or another claim to a qualification. Remove unrelated qualifications rather than rebundling them. Existing coverage candidates below may already fully cover requirements; do not duplicate them. Return {"updates":[complete original claim objects with the same IDs and flags],"additions":[complete new claim objects with unused IDs]}. No new coverage agenda, no rewriting unaffected claims. Original evidence governs. Preserve source uncertainty.\nFAILED:\n'+json.dumps({k:claims[k] for k in failed})+'\nFINDINGS:\n'+json.dumps(failed)+'\nFROZEN REQUIREMENTS:\n'+json.dumps(contract['requirements'])+'\nEXISTING COVERAGE CANDIDATES:\n'+json.dumps({k:v for k,v in claims.items() if set(v['evidenceIds']) & evidence_ids})+'\nCLAIM SCHEMA:\n'+c.EXTRACT+'\nEXISTING IDS:\n'+json.dumps(list(claims))+'\nORIGINAL EVIDENCE:\n'+json.dumps(selected),ask,save,10000)
    updates=result.get('updates');additions=result.get('additions')
    if not isinstance(updates,list) or not isinstance(additions,list):raise ValueError('Missing scoped repairs.')
    update_ids=[v.get('id') for v in updates];addition_ids=[v.get('id') for v in additions]
    if len(update_ids)!=len(set(update_ids)) or set(update_ids)!=set(failed) or len(addition_ids)!=len(set(addition_ids)) or set(addition_ids)&set(claims):raise ValueError('Scoped repair changed claim identity.')
    raw={**copy.deepcopy(claims),**{v['id']:v for v in updates+additions}}
    validated=c.inventory({'claims':list(raw.values())},evidence)
    changed={k:validated[k] for k in update_ids+addition_ids}
    for k in failed:
        if changed[k]['required']!=claims[k]['required'] or (claims[k]['restricted'] and not changed[k]['restricted']):raise ValueError('Claim protection weakened.')
    after={**copy.deepcopy(claims),**changed};c.inventory({'claims':list(after.values())},evidence)
    relevant={x for v in changed.values() for x in v['evidenceIds']}|evidence_ids
    review=api.saved_call(state,'Scoped claim checks v3 '+revision,c.CHECK+'\n'+q.RULES+'\n'+TURN_RULES+'\nCheck only changed claims. Also return coverageChecks:[{id:R1,covered:true,claimIds:[F1]}] for EVERY frozen requirement. A covered requirement must be fully represented by supported claim text or qualification. No new required scope: put additional discoveries in advisoryFindings, not new requirements. Factual defects in changed claims still fail.\nCHANGED CLAIMS:\n'+json.dumps(changed)+'\nFROZEN REQUIREMENTS:\n'+json.dumps(contract['requirements'])+'\nEXISTING COVERAGE CANDIDATES:\n'+json.dumps({k:v for k,v in claims.items() if set(v['evidenceIds']) & evidence_ids})+'\nORIGINAL EVIDENCE:\n'+json.dumps({k:v for k,v in evidence.items() if k in relevant}),ask,save,10000)
    merged=merge_check(after,checked,review,changed,contract)
    state['scopedClaimReview']={'beforeClaims':claims,'beforeCheck':checked,'changedIds':list(changed),'check':review,'advisoryFindings':review.get('advisoryFindings',[])}
    save(state);return after,merged


def _supporting_pass(source,state,ask,save,api,q,residual=False):
    import consolidated_notes as c
    from meeting_revision import editorial_corrections
    done='residualSupportingComplete' if residual else 'independentSupportingComplete'
    report='residualSupportingReview' if residual else 'independentSupportingReview'
    if state.get(done):return
    old={} if residual else (state.get('automaticSupportingReview') or {})
    if not old and not state.get('supportingIssues') and not q.length_findings(state['sections']) and not c.editorial_issues(state['sections']):
        state[done]=True;save(state);return
    before=copy.deepcopy(old.get('beforeSections',state['sections']));entries=copy.deepcopy(old.get('beforeQaEntries',state.get('qaEntries',[])))
    base=copy.deepcopy(state);base['sections']=before;base['qaEntries']=entries
    targets=q.correction_targets(before,entries)
    patches=old.get('patches')
    if patches is None:
        result=api.saved_call(state,('Residual correction proposals v3' if residual else 'Propose independent corrections v3'),q.RULES+'\nReturn {"patches":[{"targetId":"exact TARGETS ID","after":"complete replacement","reason":"defect fixed","sourceAnchor":"exact source substring"}]}. Fix listed defects only. Retain all material answer qualifications; do not invent questions or add discussion to the next answer.\nFINDINGS:\n'+json.dumps(state.get('supportingIssues',[])+q.length_findings(before))+'\nTARGETS:\n'+json.dumps(targets)+'\nSOURCE:\n'+source,ask,save,18000)
        patches=result.get('patches')
    if not isinstance(patches,list) or len(patches)>100:raise ValueError('Invalid correction proposals.')
    groups={};rejected=[]
    for i,p in enumerate(patches):
        try:
            r=q.resolve_correction_target(p,targets)
            group=r.get('exchangeId')
            if not group and r['section'].startswith('qa_'):
                view={'qa_concise':'concise','qa_detailed':'detailed','qa_working':'working'}.get(r['section'])
                matches=[e['id'] for e in entries if view and r['before'] in e[view]]
                if len(matches)!=1:raise ValueError('Ambiguous Q&A patch.')
                group=matches[0]
            group=group or r['section']+':'+digest(r['before'])[:12]
            groups.setdefault(group,[]).append(r)
        except (ValueError,KeyError) as exc:rejected.append({'index':i,'reason':str(exc)})
    def apply(target,patches):
        for r in patches:
            if r['section']=='qa_question':q.apply_question_correction(target,source,r)
            else:editorial_corrections(target,source,{'sourceHash':digest(source),'sectionsHash':digest(target['sections']),'patches':[r]})
    valid={}
    for gid,items in groups.items():
        try:trial=copy.deepcopy(base);apply(trial,items);valid[gid]=items
        except ValueError as exc:rejected.append({'group':gid,'reason':str(exc)})
    review=api.saved_call(state,('Residual correction checks v3' if residual else 'Independent correction checks v3'),q.RULES+'\nReview EACH group independently. Return {"groups":[{"id":"group ID","sourceSupported":true,"coveragePreserved":true,"reason":"specific decision"}],"remainingIssues":["unfixed issue"]}. Approve only edits supported by source that preserve useful facts and qualifications. A defect in one group must not veto another. Each Q&A group includes linked answer variants; reject inconsistent edits together. Intentional removal of unsupported precision is not loss of supported content. An unrelated pre-existing defect belongs in remainingIssues, not a failed decision for a good patch. Every group needs exactly one decision.\nGROUPS:\n'+json.dumps(valid)+'\nBEFORE:\n'+json.dumps(before)+'\nSOURCE:\n'+source,ask,save,12000)
    decisions=review.get('groups');ids=[d.get('id') for d in decisions] if isinstance(decisions,list) else []
    if len(ids)!=len(set(ids)) or set(ids)!=set(valid):raise ValueError('Every correction group needs one decision.')
    candidate=copy.deepcopy(base);accepted=[]
    for d in decisions:
        if any(type(d.get(k)) is not bool for k in ('sourceSupported','coveragePreserved')) or not isinstance(d.get('reason'),str):raise ValueError('Invalid independent correction decision.')
        if d['sourceSupported'] and d['coveragePreserved']:
            trial=copy.deepcopy(candidate)
            try:apply(trial,valid[d['id']])
            except ValueError as exc:rejected.append({'group':d['id'],'reason':str(exc)});continue
            candidate=trial;accepted.append(d['id'])
    if [e['id'] for e in candidate['qaEntries']]!=[e['id'] for e in entries] or not candidate['sections'].get('meeting_assessment'):raise ValueError('Required views lost.')
    remaining=review.get('remainingIssues',[])
    if not isinstance(remaining,list) or any(not isinstance(x,str) for x in remaining):raise ValueError('Invalid remaining issues.')
    state['sections']=candidate['sections'];state['qaEntries']=candidate['qaEntries']
    state[report]={'groups':valid,'decisions':decisions,'acceptedGroups':accepted,'rejectedTargets':rejected,'remainingIssues':remaining,'beforeSections':before,'beforeQaEntries':entries}
    state['supportingIssues']=remaining+[d['reason'] for d in decisions if d['id'] not in accepted]+[r['reason'] for r in rejected]+q.length_findings(state['sections'])+c.editorial_issues(state['sections'])
    state[done]=True;save(state)


def note_selection(allowed,state,ask,save,api):
    """Prioritize the note, without changing the complete evidence inventory or Q&A."""
    if state.get('noteCoveragePlan',{}).get('allowedClaimsHash',digest(allowed))!=digest(allowed):raise ValueError('Frozen note evidence changed.')
    if sum(v['required'] for v in allowed.values())<=45:return copy.deepcopy(allowed)
    required_links=set()
    for row in state.get('scopedClaimReview',{}).get('check',{}).get('coverageChecks',[]):
        if row.get('covered'):required_links.update(row.get('claimIds',[]))
    prompt='''Plan a concise professional Investor Meeting Note from source-checked claims.
The complete evidence inventory, all Q&A and separate Meeting Assessment remain available.
Do not make the note repeat every detail. Return {"themes":[{"title":"decision-relevant theme","claimIds":["F1"]}],"omittedDetailRationale":"what remains in the complete record and why"}.
Choose 6–12 themes and at most 45 distinct claims for a roughly 900–1400 word note.
Balance earnings/guidance, operating drivers, policy/capital constraints, material downside,
qualifications, explicit nonanswers and what remains unknown. Do not cherry-pick positives.
Choose complete, supported propositions; retain qualifiers already in the claims. Preserve
all mandatory coverage links below. No new facts or claims. This is an editorial coverage
plan, not investor acceptance. Once frozen, later writing may not expand its requirements.
'''
    plan=api.saved_call(state,'Freeze concise note coverage v3',prompt+'\nMANDATORY COVERAGE LINKS:\n'+json.dumps(sorted(required_links))+'\nCHECKED CLAIMS:\n'+json.dumps(allowed),ask,save,5000)
    themes=plan.get('themes')
    if not isinstance(themes,list) or not 6<=len(themes)<=12:raise ValueError('Expected 6–12 note themes.')
    ids=[]
    for theme in themes:
        if not isinstance(theme,dict) or not isinstance(theme.get('title'),str) or not theme['title'].strip() or not isinstance(theme.get('claimIds'),list) or not theme['claimIds'] or any(k not in allowed for k in theme['claimIds']):raise ValueError('Note plan cites absent or unsupported claims.')
        ids.extend(theme['claimIds'])
    chosen=set(ids)
    if len(chosen)>45 or not required_links<=chosen:raise ValueError('Note plan exceeds scope or drops mandatory coverage.')
    state['noteCoveragePlan']={'plan':plan,'allowedClaimsHash':digest(allowed),'selectedClaimIds':sorted(chosen),'completeEvidencePreserved':True}
    result={k:copy.deepcopy(v) for k,v in allowed.items() if k in chosen}
    for value in result.values():value['required']=True
    save(state);return result


def supporting(source,state,ask,save,api,q):
    _supporting_pass(source,state,ask,save,api,q)
    # One bounded residual pass, never an open-ended reviewer loop.
    _supporting_pass(source,state,ask,save,api,q,residual=True)


def targeted_note_fix(written,selected,evidence,findings,state,ask,save,api,q):
    targets={}
    for block in written['blocks']:
        ident=block['id']
        for key,text in [(ident+':heading',block['heading'])]+[(ident+':'+str(i),r['text']) for i,r in enumerate(block['sentences'])]:
            if any(f.startswith(key+':') for f in findings):targets[key]=text
    if not targets:return copy.deepcopy(written)
    relevant=set()
    for block in written['blocks']:
        if any(k.startswith(block['id']+':') for k in targets):
            for row in block['sentences']:
                for cid in row['claimIds']:relevant.update(state['noteAllowedClaims'][cid]['evidenceIds'])
    revision=digest({'draft':written,'findings':findings})[:12]
    result=api.saved_call(state,'Targeted note edits v3 '+revision,q.RULES+'\nReturn {"edits":[{"id":"exact target assertion ID","text":"corrected full text"}]}. Return exactly one edit for every listed target and edit ONLY those targets. Preserve all original linked propositions, figures and qualifications. Fix the specific source defects without rewriting other text or introducing new facts. Original evidence overrides imprecise wording in extracted claims. No new claims or themes. Headings must retain planned/expected timing.\nTARGETS:\n'+json.dumps(targets)+'\nFINDINGS:\n'+json.dumps(findings)+'\nDRAFT:\n'+json.dumps(written)+'\nORIGINAL EVIDENCE:\n'+json.dumps({k:v for k,v in evidence.items() if k in relevant}),ask,save,6000)
    edits=result.get('edits')
    if not isinstance(edits,list) or any(not isinstance(v,dict) or v.get('id') not in targets or not isinstance(v.get('text'),str) or not v['text'].strip() for v in edits):raise ValueError('Invalid targeted note edit.')
    if len({v['id'] for v in edits})!=len(edits) or {v['id'] for v in edits}!=set(targets):raise ValueError('Every targeted assertion needs exactly one edit.')
    updated=copy.deepcopy(written);lookup={v['id']:v['text'] for v in edits}
    for b in updated['blocks']:
        b['heading']=lookup.get(b['id']+':heading',b['heading'])
        for i,row in enumerate(b['sentences']):row['text']=lookup.get(b['id']+':'+str(i),row['text'])
    state['targetedNoteEdits']={'inputHash':digest(written),'edits':edits,'result':copy.deepcopy(updated)}
    save(state);return updated


def incremental_note_check(before,old_check,after,note,selected,evidence,state,ask,save,api,c,q):
    old={a['id']:a for a in before};prior={d['id']:d for d in old_check['checks']}
    changed=[a for a in after if old.get(a['id'])!=a or a['id'] not in prior]
    if not changed:return copy.deepcopy(old_check)
    relevant={eid for a in changed for cid in a['claimIds'] for eid in state['noteAllowedClaims'][cid]['evidenceIds']}
    result=api.saved_call(state,'Changed note source check v3 '+digest(changed)[:12],q.final_prompt(c.FINAL,changed,selected,note,{k:v for k,v in evidence.items() if k in relevant})+'\nCheck ONLY the supplied changed assertion IDs. Do not issue judgments for other text. Unchanged assertion decisions are preserved separately.',ask,save,8000)
    c.verify(result,changed)
    changed_ids={a['id'] for a in changed}
    merged={'checks':copy.deepcopy(result['checks'])+[copy.deepcopy(prior[a['id']]) for a in after if a['id'] not in changed_ids]}
    c.verify(merged,after)
    state['noteCheckReuse']={'checkedIds':sorted(changed_ids),'reusedIds':[a['id'] for a in after if a['id'] not in changed_ids]};save(state)
    return merged


def reconcile_note_checks(assertions, checked, issues, claims, evidence, state, ask, save, api, c):
    """Separate source fidelity from stale extracted-claim disagreements; retain audit."""
    prior={r['id']:r for r in checked['checks']}
    numeric={a['id']: next((x for x in issues if x.startswith(a['id']+': number not present')), None) for a in assertions}
    targets=[a for a in assertions if numeric[a['id']] or not all(prior[a['id']][k] for k in ('meaningPreserved','qualificationsPreserved','attributionPreserved'))]
    if not targets:return checked,issues
    eids={e for a in targets for cid in a['claimIds'] for e in claims[cid]['evidenceIds']}
    payload={'assertions':targets,'linkedClaims':{k:v for k,v in claims.items() if any(k in a['claimIds'] for a in targets)},'evidence':{e:evidence[e] for e in eids}}
    prompt=c.FINAL+"\nOriginal evidence is authoritative. Evaluate whether the NOTE is correct against that evidence, not whether it repeats an error in an extracted claim. If the note corrects an extracted claim, assess the note as correct and explain the extraction discrepancy in reason. Do not introduce new coverage requirements or demand every adjacent fact. Material conditions on the assertion must remain. For numerical additions verify exact figure, referent, units, period and attribution against its linked original evidence; matching digits alone are insufficient. Preserve uncertainty when original attribution is unclear. No rewriting.\n"+json.dumps(payload)
    result=api.saved_call(state,'Note source adjudication v1 '+digest(payload)[:12],prompt,ask,save,6000)
    c.verify(result,targets)
    changes={r['id']:r for r in result['checks']}
    merged={'checks':[copy.deepcopy(changes.get(a['id'],prior[a['id']])) for a in assertions]}
    clean=[];resolved=[]
    for issue in issues:
        match=next((a for a in targets if numeric[a['id']]==issue),None)
        if match:
            row=changes[match['id']]
            source_numbers=c.numbers(' '.join(evidence[e]['text'] for cid in match['claimIds'] for e in claims[cid]['evidenceIds']))
            if all(row[k] for k in ('meaningPreserved','qualificationsPreserved','attributionPreserved')) and c.numbers(match['text'])<=source_numbers:
                resolved.append({'issue':issue,'reason':row['reason']});continue
        clean.append(issue)
    state['noteSourceAdjudication']={'beforeCheck':copy.deepcopy(checked),'check':result,'resolvedNumericLinks':resolved,'sourceTruthVerified':False};save(state)
    return merged,clean
