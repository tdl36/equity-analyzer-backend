"""Presentation drafts: evidence issues are review metadata, never wording gates.

No model calls, scheduler, acceptance or source mutation. Used by the existing
candidate runner and importer; historical strict recipes remain separate.
"""
import copy
import hashlib
import re

MODE='simple-draft-v1'
PROFILE='simple-meeting-draft-v1'
SECTIONS={'investor_note','quick_take','meeting_notes','meeting_assessment','followup_questions','private_review'}


def record(source, raw):
    entries=copy.deepcopy(raw.get('qaEntries'))
    if not isinstance(entries,list) or not 1<=len(entries)<=250:raise ValueError('Readable Q&A record missing; received response retained.')
    ids=set()
    for e in entries:
        if not isinstance(e,dict) or any(not isinstance(e.get(k),str) or not e[k].strip() for k in ('id','question','detailed')):
            raise ValueError('Readable question/answer or stable ID missing; received response retained.')
        if e['id'] in ids:raise ValueError('Duplicate Q&A identifier; received response retained.')
        ids.add(e['id'])
        if e.get('visibility') not in ('public','private'):
            e['visibility']='private';e['visibilityReviewRequired']=True
        e['answerStatus']=e.get('answerStatus') if e.get('answerStatus') in ('answered','not_answered','unclear') else ('not_answered' if e.get('answerMissing') else 'unclear')
        evidence={}
        for key in ('question_anchor','answer_anchor'):
            proposed=e.get(key) if isinstance(e.get(key),str) else ''
            # Keep proposed text untouched. Only an exact original match is a link.
            positions=[m.start() for m in re.finditer(re.escape(proposed),source)] if len(proposed)>=8 else []
            evidence[key]={'status':'matched' if len(positions)==1 else 'ambiguous' if positions else 'unresolved',
                           'proposed':proposed,'sourceHash':hashlib.sha256(source.encode()).hexdigest()}
            if len(positions)==1:evidence[key].update(start=positions[0],end=positions[0]+len(proposed))
            e[key]=proposed
        e['evidence']=evidence
    return {'qaEntries':entries}


def assemble(source, canonical, views):
    corrected=copy.deepcopy(canonical)
    entries_by_id={e['id']:e for e in corrected['qaEntries']}
    edit_issues=[]
    for edit in views.get('qaEdits',[]) if isinstance(views.get('qaEdits'),list) else []:
        if not isinstance(edit,dict) or edit.get('id') not in entries_by_id:
            edit_issues.append('Unrecognized editorial correction retained in the raw response.');continue
        entry=entries_by_id[edit['id']]
        for key in ('question','detailed'):
            if isinstance(edit.get(key),str) and edit[key].strip():entry[key]=edit[key]
        # Editorial review may restrict sharing, never widen it.
        if edit.get('visibility')=='private':
            entry['visibility']='private'
            if isinstance(edit.get('visibilityReason'),str):entry['visibilityReason']=edit['visibilityReason']
        if isinstance(edit.get('source_uncertainties'),list):entry['source_uncertainties']=edit['source_uncertainties']
        if edit.get('answerStatus') in ('answered','not_answered','unclear'):entry['answerStatus']=edit['answerStatus']
    entries=record(source,corrected)['qaEntries']
    sections=views.get('sections',{})
    if not isinstance(sections,dict):sections={}
    sections={k:v for k,v in sections.items() if k in SECTIONS and isinstance(v,str) and v.strip() and len(v)<=100000}
    projections=views.get('qaViews',[])
    if not isinstance(projections,list):projections=[]
    by={};issues=list(edit_issues);projection_error=bool(edit_issues)
    for e in projections:
        if not isinstance(e,dict) or e.get('id') not in {x['id'] for x in entries}:
            projection_error=True
            issues.append('Unrecognized short-answer entry retained in the raw response.');continue
        if e['id'] in by:projection_error=True;issues.append('Duplicate short-answer entry '+e['id']+'; first occurrence retained.');continue
        by[e['id']]=e
    for e in entries:
        short=by.get(e['id'],{}).get('briefQuestion')
        if isinstance(short,str) and short.strip():e['briefQuestion']=short.strip()
        for k in ('concise','working'):
            text=by.get(e['id'],{}).get(k)
            e[k]=text if isinstance(text,str) and text.strip() else ''
            if not e[k]:issues.append(e['id']+': '+k+' answer not generated.')
        if e.get('visibilityReviewRequired'):issues.append(e['id']+': privacy classification unavailable; retained in private review.')
        for key,value in e['evidence'].items():
            if value['status']!='matched':issues.append(e['id']+': '+key+' is '+value['status']+'. Check the original before relying on a source link.')
    # Preserve exchange-level uncertainty in the private reading view, idempotently.
    marker='\n\n## Exchange-linked source uncertainties\n\n'
    uncertainties=[]
    for e in entries:
        for item in e.get('source_uncertainties',[]) if isinstance(e.get('source_uncertainties'),list) else []:
            if isinstance(item,dict) and isinstance(item.get('note'),str):
                uncertainties.append('### '+e['id']+' — '+e['question']+'\n\nOriginal fragment: '+str(item.get('anchor',''))+'\n\nUnresolved: '+item['note'])
    if 'private_review' in sections:
        sections['private_review']=re.sub(re.escape(marker)+r'.*?(?=\n\n## |\Z)','',sections['private_review'],flags=re.S)
        if uncertainties:sections['private_review']+=marker+'\n\n'.join(uncertainties)
    missing=sorted(SECTIONS-set(sections))
    issues.extend('Section not generated: '+k for k in missing)
    complete=not projection_error and not missing and all(e['concise'] and e['working'] for e in entries)
    return {'sections':sections,'qaEntries':entries,'draftReview':{'status':'needs_review' if complete else 'partial',
            'complete':complete,'issues':issues,'sourceTruthVerified':False,'investorAccepted':False,
            'sourceAnchorsMatched':all(v['status']=='matched' for e in entries for v in e['evidence'].values())}}


def validate(source, package):
    """Recompute evidence on import; a client cannot claim a fabricated match."""
    return assemble(source,package,{'sections':package.get('sections'),
                    'qaViews':[{k:e.get(k) for k in ('id','concise','working','briefQuestion')} for e in package.get('qaEntries',[])]})


def terminology_review(source, raw):
    import meeting_terminology as terminology
    accepted=[];issues=[]
    if not isinstance(raw,dict):raw={}
    issues.extend(x for x in raw.get('unresolved',[]) if isinstance(x,str))
    for item in raw.get('corrections',[]) if isinstance(raw.get('corrections'),list) else []:
        try:
            checked=terminology.validate(source,{'corrections':[item],'unresolved':[]})
            accepted.extend(checked['corrections']);issues.extend(checked['unresolved'])
        except ValueError:issues.append('A proposed terminology correction could not be verified against the original and was not used.')
    if not isinstance(raw.get('corrections'),list):issues.append('Terminology review unavailable; original wording retained.')
    return terminology.validate(source,{'corrections':accepted,'unresolved':issues})


def brief(state):
    """Read-only composition for exports; old source/questions remain untouched."""
    sections=state.get('sections') or {}
    entries=[e for e in state.get('qaEntries',[]) if e.get('visibility') in (None,'public') and not e.get('visibilityReviewRequired')]
    qa='\n\n'.join('**Q:** '+re.sub(r'^Q:\s*','',e.get('briefQuestion') or e['question'],flags=re.I)+'\n\n**A:** '+re.sub(r'^A:\s*','',e.get('concise') or e.get('detailed') or 'Answer not yet available.',flags=re.I) for e in entries) if state.get('qaEntries') else sections.get('qa_concise','')
    if not sections.get('quick_take') and not qa:return ''
    return '## Key takeaways\n\n'+(sections.get('quick_take') or 'Key takeaways are not yet available.')+'\n\n## Brief Q&A\n\n'+(qa or 'Q&A is not yet available.')
