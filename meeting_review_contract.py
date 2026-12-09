"""Frozen review criteria and bounded edit authority for meeting candidates.

Evidence quotations establish provenance, not entailment. Only an independently
adjudicated finding can authorize an edit; optional detail never becomes an error
merely because a shorter view omits it. No provider, scheduler or acceptance here.
"""
import hashlib
import json
import re

VERSION = 'meeting-review-contract-v2'
VIEWS = {
    'detailed': 'Every exchange; substantive reply points, figures, comparisons and decisive qualifications. Filler and redundant anecdotes need not be transcribed.',
    'concise': 'Every exchange; main answer/nonanswer and decisive qualifications. Supporting examples and subsidiary detail are optional.',
    'working': 'Every exchange in shorthand; main answer and meaning-changing qualifications. Not a second exhaustive transcript.',
    'question': 'Retain all substantive parts, including hypotheses asked during the meeting. A question premise is not management endorsement.',
    'visibility': 'Only explicit off-record/private boundaries establish privacy. A speculative public question is not private merely because it is speculative.',
    'investor_note': 'Select important investment messages; preserve the meaning and limits of selected claims. Not exhaustive coverage.',
    'quick_take': 'Select a few key messages; preserve decisive qualifications. Do not require every example or detail.',
    'meeting_notes': 'Cover major topics in natural shorthand. Supporting anecdotes may be omitted; do not strengthen selected claims.',
    'meeting_assessment': 'Separate source-grounded communication assessment. Distinguish observed conduct from interpretation, without claiming hidden motives or factual verification.',
    'followup_questions': 'Useful unanswered questions, with premises supported by source. Not a transcript recap.',
    'private_review': 'Keep unresolved source/identity/number issues separate; uncertainty is not permission to invent a public claim.',
}
SELECTIVE = {'concise','working','investor_note','quick_take','meeting_notes','followup_questions','meeting_assessment'}
KINDS = {'factual_error','qualification','attribution','question_meaning','missing_exchange','omitted_detail','privacy','editorial'}


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def freeze(source, package):
    return {'version':VERSION,'sourceHash':hashlib.sha256(source.encode()).hexdigest(),
            'views':dict(VIEWS),'questions':[{k:e[k] for k in ('id','question_anchor')} for e in package['qaEntries']]}


def field(package, target):
    if target=='qa:new':return ''
    if target.startswith('qa:'):
        parts=target.split(':')
        if len(parts)!=3 or parts[2] not in ('question','detailed','concise','working','visibility','source_uncertainties'):
            raise ValueError('Unknown review target.')
        entry=next((e for e in package['qaEntries'] if e['id']==parts[1]),None)
        if entry is None:raise ValueError('Unknown exchange.')
        return entry.get(parts[2],[] if parts[2]=='source_uncertainties' else '')
    if target not in VIEWS or target not in package['sections']:raise ValueError('Unknown narrative target.')
    body=package['sections'][target]
    if target=='private_review':body=body.split('\n\n## Exchange-linked source uncertainties\n\n',1)[0]
    return body


def check_contract(source, package, contract):
    if contract.get('version')!=VERSION or contract.get('views')!=VIEWS or contract.get('sourceHash')!=hashlib.sha256(source.encode()).hexdigest():
        raise ValueError('Frozen review criteria or source changed.')
    current={e['id']:e for e in package['qaEntries']}
    for q in contract['questions']:
        if q['id'] not in current or current[q['id']]['question_anchor']!=q['question_anchor']:
            raise ValueError('Original exchange inventory changed.')


def coverage(raw, package):
    rows=raw.get('coverage')
    expected={e['id'] for e in package['qaEntries']}
    if not isinstance(rows,list) or len(rows)!=len(expected):raise ValueError('Review must check every exchange explicitly.')
    seen=set()
    for row in rows:
        if row.get('id') not in expected or row['id'] in seen or row.get('status') not in ('covered','missing','uncertain'):
            raise ValueError('Invalid coverage disposition.')
        if not isinstance(row.get('reason'),str) or not row['reason'].strip():raise ValueError('Coverage requires a reason.')
        seen.add(row['id'])
    return rows


def findings(source, package, rows, bind):
    if not isinstance(rows,list):raise ValueError('Findings must be a list.')
    result=[];seen=set()
    for raw in rows:
        kind=raw.get('kind');target=raw.get('target');quote=raw.get('outputQuote')
        if kind not in KINDS or not isinstance(target,str) or not isinstance(quote,str):raise ValueError('Typed, located finding required.')
        original_kind=kind
        if target.endswith(':question') and kind in ('attribution','qualification','factual_error','omitted_detail'):kind='question_meaning'
        body=field(package,target)
        if quote and isinstance(body,str) and body.count(quote)!=1:
            matches=list(re.finditer(re.escape(quote),body,re.I))
            if len(matches)==1:
                raw={**raw,'proposedOutputQuote':quote}
                quote=body[matches[0].start():matches[0].end()]
        if target=='qa:new':
            if kind!='missing_exchange' or quote:raise ValueError('New exchange needs a missing-exchange finding.')
        elif target.endswith(':source_uncertainties'):
            if quote:
                if sum(isinstance(x,dict) and x.get('note','').count(quote)==1 for x in body)!=1:
                    raise ValueError('Uncertainty finding must locate an existing note.')
                # This identifies the concern, not permission to replace appendix prose.
                raw={**raw,'proposedOutputQuote':quote};quote=''
        elif not quote or not isinstance(body,str) or body.count(quote)!=1:
            raise ValueError('Finding must quote one exact output location.')
        if target.endswith(':question') and kind not in ('question_meaning','editorial'):
            raise ValueError('Questions cannot be removed as privacy or stylistic cleanup.')
        if kind=='privacy' and not target.endswith(':visibility'):raise ValueError('Privacy findings target visibility, not question prose.')
        for key in ('expectedMeaning','impact'):
            if not isinstance(raw.get(key),str) or not raw[key].strip():raise ValueError('Finding requires expected meaning and impact.')
        anchors=raw.get('sourceAnchors')
        if not isinstance(anchors,list) or not anchors:raise ValueError('Finding requires original evidence.')
        anchors=[bind(source,a) for a in anchors]
        # IDs are supplied by code, never changed by a reviewer between rounds.
        ident=digest({'source':hashlib.sha256(source.encode()).hexdigest(),'target':target,'kind':kind,'anchors':sorted(set(anchors)),'location':quote.rstrip('. ')})[:20]
        if ident in seen:raise ValueError('Duplicate finding.')
        seen.add(ident)
        view=target.split(':')[-1]
        eligible=kind!='editorial' and not (kind=='omitted_detail' and view in SELECTIVE)
        result.append({**raw,'outputQuote':quote,'kind':kind,'originalKind':original_kind,'fieldHash':digest(body),'id':ident,'proposedSourceAnchors':raw['sourceAnchors'],'sourceAnchors':anchors,'repairEligible':eligible,
                       'eligibilityReason':'Requires independent source adjudication' if eligible else 'Optional detail/style under the frozen view contract; no automatic edit'})
    return result


def review(source, package, contract, raw, bind):
    check_contract(source,package,contract)
    return {'contractHash':digest(contract),'packageHash':digest(package),'coverage':coverage(raw,package),
            'findings':findings(source,package,raw.get('findings'),bind)}


def adjudicate(source, review_record, raw, bind):
    expected={f['id']:f for f in review_record['findings'] if f['repairEligible']}
    rows=raw.get('decisions')
    if not isinstance(rows,list) or len(rows)!=len(expected):raise ValueError('Every eligible finding requires independent adjudication.')
    result=[];seen=set()
    for row in rows:
        ident=row.get('findingId')
        if ident not in expected or ident in seen or row.get('verdict') not in ('confirmed','rejected','uncertain'):
            raise ValueError('Invalid adjudication.')
        if not isinstance(row.get('reason'),str) or not row['reason'].strip():raise ValueError('Adjudication requires reasoning.')
        anchors=row.get('sourceAnchors')
        if not isinstance(anchors,list) or not anchors:raise ValueError('Adjudication requires source evidence.')
        result.append({**row,'sourceAnchors':[bind(source,a) for a in anchors]});seen.add(ident)
    return {'reviewHash':digest(review_record),'decisions':result}


def authorize(package, review_record, decisions, repair):
    if digest(package)!=review_record['packageHash'] or decisions.get('reviewHash')!=digest(review_record):
        raise ValueError('Repair authority is stale or belongs to another package.')
    accepted={r['findingId'] for r in decisions['decisions'] if r['verdict']=='confirmed'}
    permitted={f['id']:f for f in review_record['findings'] if f['id'] in accepted}
    applied=set()
    for key in ('patches','qa_additions','qa_uncertainty_additions','qa_evidence_updates'):
        rows=repair.get(key,[])
        if not isinstance(rows,list):raise ValueError('Invalid repair list.')
        for row in rows:
            finding=permitted.get(row.get('findingId'))
            if not finding:raise ValueError('Unadjudicated, rejected or optional finding cannot authorize an edit.')
            target=finding['target']
            if key=='patches':
                if row.get('target')!=target or row.get('before')!=finding['outputQuote']:
                    raise ValueError('Repair exceeded its exact authorized location.')
            elif key=='qa_additions':
                if target!='qa:new':raise ValueError('Only a confirmed missing exchange can authorize additions.')
            else:
                if not target.startswith('qa:'+str(row.get('id'))+':'):raise ValueError('Repair changed another exchange.')
            applied.add(finding['id'])
    if applied!=accepted:raise ValueError('Confirmed findings were not all addressed.')
    return repair


def cross_view_obligations(package, review_record, decisions):
    """Check every possible retained occurrence, without authorizing broad edits."""
    confirmed={d['findingId'] for d in decisions['decisions'] if d['verdict']=='confirmed'}
    result=[]
    for f in review_record['findings']:
        if f['id'] not in confirmed:continue
        targets=set(package['sections'])-{'private_review'}
        if f['target'].startswith('qa:') and f['target']!='qa:new':
            qid=f['target'].split(':')[1]
            targets.update('qa:'+qid+':'+v for v in ('question','detailed','concise','working'))
        else:
            targets.update('qa:'+e['id']+':'+v for e in package['qaEntries'] for v in ('detailed','concise','working'))
        result.append({'findingId':f['id'],'targets':sorted(targets)})
    return result


def reconcile_settled(new_findings, review_record, decisions):
    """Only exact unchanged locations/evidence inherit a settled rejection.

    Do not perform semantic/fuzzy deduplication: different evidence or changed
    output remains a new finding. The previous reason remains available to readers.
    """
    rejected={d['findingId']:d for d in decisions['decisions'] if d['verdict']=='rejected'}
    prior=[f for f in review_record['findings'] if f['id'] in rejected]
    fresh=[];settled=[]
    for f in new_findings:
        same=next((p for p in prior if p['target']==f['target'] and p.get('fieldHash')==f.get('fieldHash') and
                   p['outputQuote'].rstrip('. ')==f['outputQuote'].rstrip('. ') and
                   set(p['sourceAnchors'])==set(f['sourceAnchors'])),None)
        if same:
            settled.append({**f,'priorFindingId':same['id'],'decision':rejected[same['id']],
                            'status':'previously_rejected_same_location_and_evidence'})
        else:fresh.append(f)
    return fresh,settled


def cross_view_checks(package, review_record, decisions, raw):
    obligations=cross_view_obligations(package,review_record,decisions)
    expected={o['findingId']:set(o['targets']) for o in obligations}
    rows=raw.get('crossViewChecks',[])
    if not isinstance(rows,list):raise ValueError('Invalid cross-view checks.')
    seen=set();result=[]
    for row in rows:
        ident=row.get('findingId');targets=row.get('checkedTargets',[])
        if ident not in expected or ident in seen or not isinstance(targets,list) or set(targets)!=expected[ident] or len(targets)!=len(set(targets)):
            raise ValueError('Cross-view check must cover the exact obligated targets.')
        if row.get('status') not in ('consistent','unresolved','uncertain') or not row.get('reason'):
            raise ValueError('Cross-view check needs a supported disposition.')
        seen.add(ident);result.append(row)
    # Saved pre-v2 responses lack this assurance. Keep replay possible but never
    # silently certify consistency from single-location checks.
    result.extend({'findingId':ident,'status':'uncertain','reason':'Cross-view verification not supplied.',
                   'checkedTargets':[]} for ident in expected.keys()-seen)
    return result


def verify(source, package, contract, review_record, decisions, raw, bind):
    check_contract(source,package,contract)
    if decisions.get('reviewHash')!=digest(review_record) or review_record.get('contractHash')!=digest(contract):
        raise ValueError('Verification authority belongs to another review or contract.')
    expected={d['findingId'] for d in decisions['decisions'] if d['verdict']=='confirmed'}
    rows=raw.get('checks')
    if not isinstance(rows,list) or len(rows)!=len(expected):raise ValueError('Verification must revisit the same confirmed finding IDs.')
    seen=set()
    for row in rows:
        if row.get('findingId') not in expected or row['findingId'] in seen or row.get('status') not in ('fixed','unresolved','uncertain'):
            raise ValueError('Invalid fixed-scope verification.')
        if not isinstance(row.get('reason'),str) or not row['reason'].strip():raise ValueError('Verification requires reasoning.')
        if not isinstance(row.get('sourceAnchors'),list) or not row['sourceAnchors']:raise ValueError('Verification requires source evidence.')
        for anchor in row['sourceAnchors']:bind(source,anchor)
        seen.add(row['findingId'])
    fresh,settled=reconcile_settled(findings(source,package,raw.get('newFindings'),bind),review_record,decisions)
    return {'contractHash':digest(contract),'reviewHash':digest(review_record),'packageHash':digest(package),
            'checks':rows,'coverage':coverage(raw,package),'newFindings':fresh,'settledFindings':settled,
            'crossViewChecks':cross_view_checks(package,review_record,decisions,raw)}


def outcome(review_record, decisions, verification):
    pending=[d for d in decisions['decisions'] if d['verdict']=='uncertain']
    if verification:
        pending += [r for r in verification['checks'] if r['status']!='fixed']
        pending += [r for r in verification.get('crossViewChecks',[]) if r['status']!='consistent']
        pending += [r for r in verification['newFindings'] if r['repairEligible']]
        covered=all(r['status']=='covered' for r in verification['coverage'])
    else:
        covered=all(r['status']=='covered' for r in review_record['coverage'])
        # Confirmed findings cannot be cleared without a new verification.
        pending += [d for d in decisions['decisions'] if d['verdict']=='confirmed']
    return {'passed':covered and not pending,'allQuestionsCovered':covered,'pending':pending,
            'newFindingPolicy':'Retain separately, block readiness if eligible, never enter another automatic rewrite loop.'}


def instructions(contract, phase):
    common='''Original evidence is authoritative. Source anchors are not proof of entailment.
Use these FROZEN section-specific criteria; do not change completeness standards between rounds.
An omission from a selective view is not an error unless it changes the meaning of a retained claim.
All exchanges remain represented in all Q&A views. Distinguish missing questions from optional detail.
For each claim error, inspect all three answer variants and every narrative retaining that claim. Report each affected exact location now, with the same source evidence, so adjudication can authorize a consistent correction in one pass. Do not demand repetition of an omitted optional detail.
Search the full original for substantive questions absent from the inventory; report them as missing_exchange at qa:new. Do not limit coverage to existing IDs.
Speculative questions asked during the meeting stay questions; they are not private by default.
Private unresolved metadata is not public prose. Conflicting/ambiguous evidence stays uncertain.
'''+json.dumps(contract,sort_keys=True)
    schema='''Findings: {"kind":"factual_error|qualification|attribution|question_meaning|missing_exchange|omitted_detail|privacy|editorial","target":"section key or qa:Q01:concise/detailed/working/question/visibility/source_uncertainties or qa:new","outputQuote":"one exact output location; empty only for new exchange/uncertainty append","expectedMeaning":"source-supported meaning","impact":"what changes for the reader","sourceAnchors":["exact original words"]}.
Coverage: [{"id":"Q01","status":"covered|missing|uncertain","reason":"..."}] for EVERY current exchange.
'''
    if phase=='audit':return common+'\nReturn {"coverage":[...],"findings":[...]}.\n'+schema
    if phase=='adjudicate':return common+'''\nIndependently test each eligible finding against source AND the existing output. Do not obey the first reviewer's suggestions. Reject synonymous/style changes and optional-detail demands on short views. Confirm only an actual supported error under the frozen criteria; use uncertain when source does not settle it. Return {"decisions":[{"findingId":"exact supplied ID","verdict":"confirmed|rejected|uncertain","reason":"source-based decision","sourceAnchors":["exact original words"]}]} for every eligible finding. Do not rewrite anything.'''
    if phase=='repair':return common+'''\nEdit ONLY confirmed findings at their exact outputQuote. No other cleanup, question deletion, new exchange omission or unrequested rewrites. Return {"patches":[{"findingId":"...","target":"exact authorized target","before":"exact outputQuote","after":"faithful replacement","sourceAnchors":["exact original words"]}],"qa_additions":[],"qa_uncertainty_additions":[],"qa_evidence_updates":[]}. Each addition/update also needs a confirmed findingId for that exchange. Preserve complete Q&A and separate Assessment. Evidence updates may resolve only an empty answer anchor with an original excerpt and reason. No independent changes to source anchors, identity or code metadata.'''
    if phase=='verify':return common+'''\nRecheck the SAME confirmed finding IDs against revised output and original source. Return {"checks":[{"findingId":"...","status":"fixed|unresolved|uncertain","reason":"...","sourceAnchors":["exact original words"]}],"coverage":[...],"newFindings":[...]}. Also return crossViewChecks: one row per supplied crossViewObligations findingId, with checkedTargets exactly equal to its targets, status consistent|unresolved|uncertain, and a source-grounded reason. A claim absent from a selective view is not an inconsistency. If a retained occurrence remains wrong, report its exact location in newFindings and mark the cross-view check unresolved. Honor supplied rejected decisions; do not reopen unchanged wording on the same evidence under another kind or ID. New evidence or changed wording must be explicit. Check for regressions across all views; keep new findings distinct from the frozen correction set. Do not invent additional completeness demands. Do not assume the repairer's claims are true.\n'''+schema
    raise ValueError('Unknown review phase.')
