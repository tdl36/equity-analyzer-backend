"""Import an already-produced review as a new saved meeting; never invoke generation."""
import copy
import hashlib
import json
import uuid
from flask import jsonify, request
import consolidated_notes as c
import controlled_meeting
import meeting_draft

REQUIRED = {'investor_note','quick_take','meeting_notes','meeting_assessment','followup_questions','private_review'}

def prepare(parent_id, source, body):
    source_hash = hashlib.sha256(source.encode()).hexdigest()
    if not source.strip() or body.get('sourceHash') != source_hash:
        raise ValueError('Saved original changed; import stopped.')
    title = body.get('title')
    if not isinstance(title,str) or not 1 <= len(title.strip()) <= 240:
        raise ValueError('A review title of 1–240 characters is required.')
    candidate=body.get('candidateProfile')
    if candidate is not None and candidate not in ('direct-source-candidate-v1',meeting_draft.PROFILE):raise ValueError('Unknown comparison candidate.')
    simple=candidate==meeting_draft.PROFILE
    normalized=meeting_draft.validate(source,body) if simple else None
    if simple and not normalized['draftReview']['complete']:raise ValueError('Partial draft: preserve saved sections; do not label complete.')
    sections, entries = (normalized['sections'],normalized['qaEntries']) if simple else (body.get('sections'),body.get('qaEntries'))
    if not isinstance(sections,dict) or set(sections) != REQUIRED:
        raise ValueError('Provide all six review sections, including the separate assessment and private review.')
    if any(not isinstance(v,str) or not v.strip() or len(v)>100000 for v in sections.values()):
        raise ValueError('Invalid or oversized review section.')
    if not isinstance(entries,list) or not 1 <= len(entries) <= 250:
        raise ValueError('Provide the complete Q&A inventory.')
    ids=set()
    for entry in entries:
        if simple:continue  # Typed draft validation above; locator issues do not discard prose.
        if not isinstance(entry,dict) or any(not isinstance(entry.get(k),str) or (not entry[k].strip() and not (candidate and k=='answer_anchor' and entry.get('answerMissing') is True)) for k in ('id','question','concise','detailed','working','question_anchor','answer_anchor')):
            raise ValueError('Every exchange requires three answers and exact question/answer anchors.')
        if entry['id'] in ids:
            raise ValueError('Duplicate question ID.')
        ids.add(entry['id'])
        if candidate and entry.get('visibility') not in ('public','private'):raise ValueError('Candidate Q&A requires explicit privacy classification.')
        for key in ('question_anchor','answer_anchor'):
            if candidate and key=='answer_anchor' and entry.get('answerMissing') is True and entry[key]=='':
                import re
                if not all(len(entry[k].split())<=15 and re.search(r'not captured|no (?:substantive |clear )?(?:answer|response|position)',entry[k],re.I) for k in ('concise','detailed','working')):raise ValueError('Missing-answer record cannot carry unsupported answer claims.')
                continue
            if len(entry[key])<8 or entry[key] not in source:
                raise ValueError('Question or answer anchor is not in the saved original: '+entry['id'])
    frozen={'parentSummaryId':parent_id,'sourceHash':source_hash,'title':title.strip(),'sections':sections,'qaEntries':entries}
    if candidate:frozen['candidateProfile']=candidate
    review=body.get('candidateReview')
    if review is not None:
        if not candidate or not isinstance(review,dict) or set(review)!={'passed','allQuestionsCovered','materialIssues','editorialIssues'} or any(type(review[k]) is not bool for k in ('passed','allQuestionsCovered')) or any(type(review[k]) is not int or not 0<=review[k]<=1000 for k in ('materialIssues','editorialIssues')):
            raise ValueError('Invalid candidate audit receipt.')
        if review['passed'] and (not review['allQuestionsCovered'] or review['materialIssues']):raise ValueError('Candidate audit result is inconsistent.')
        frozen['candidateReview']=copy.deepcopy(review)
    usage = body.get('subscriptionUsage')
    if usage is not None:
        fields = {'receivedCalls','inputTokens','cachedInputTokens','outputTokens'}
        if not isinstance(usage,dict) or set(usage)!=fields or any(type(v) is not int or not 0<=v<=100000000 for v in usage.values()) or not 1<=usage['receivedCalls']<=24:
            raise ValueError('Invalid subscription usage receipt summary.')
        frozen['subscriptionUsage']=copy.deepcopy(usage)
    preserved=body.get('_preservedSections')
    if preserved is not None:
        editable={'brief','quick_take','meeting_notes','meeting_assessment','qa_concise','qa_detailed','qa_working'}
        if not isinstance(preserved,dict) or any(k in editable or not isinstance(v,str) or len(v)>100000 for k,v in preserved.items()):
            raise ValueError('Invalid preserved sections.')
        for key in ('investor_note','followup_questions'):
            if key in preserved and sections.get(key)!=preserved[key]:raise ValueError('Unrequested section changed: '+key)
        frozen['preservedSections']=copy.deepcopy(preserved)
    fingerprint=hashlib.sha256(json.dumps(frozen,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    sid=str(uuid.uuid5(uuid.NAMESPACE_URL,'charlie:review-import:'+fingerprint))
    jid,_=c.identity(sid,source)
    state={'outputMode':c.VERSION,'workflowProfile':controlled_meeting.PROFILE,
           'sourceHash':source_hash,'sections':copy.deepcopy(sections),'qaEntries':copy.deepcopy(entries),
           'reviewStatus':'needs_review','supportingComplete':True,'investorComplete':True,
           'issues':['Imported subscription-assisted draft; investor review is required. This is not a production-provider generation or investor approval.'],
           'progress':'Imported review saved. Existing versions preserved. No generation was run.',
           'qualityGate':{'sourceAnchorsMatched':True,'sourceTruthVerified':False,'investorAccepted':False},
           'investorContext':{'sourceOnly':True},'calls':{},'callUsage':[],
           'reviewImport':{'fingerprint':fingerprint,'parentSummaryId':parent_id,'method':'subscription-assisted-review','paidApiCalls':0}}
    if usage is not None:
        state['subscriptionUsage']=copy.deepcopy(usage)
        state['progress']='Subscription-generated review saved. Existing versions preserved. No server generation was run.'
    for field,key in [('concise','qa_concise'),('detailed','qa_detailed'),('working','qa_working')]:
        state['sections'][key]='\n\n'.join('### '+e['id']+'\n\n**Q:** '+e['question']+'\n\n**A:**\n\n'+e[field] for e in entries)
    state['inventory']={'exchanges':[{k:e[k] for k in ('id','question','question_anchor','answer_anchor')} for e in entries], 'facts':[], 'broker_names':[]}
    state['sections']['corrections_log']='Imported as a separate review version. Exact question and answer anchors were checked against the saved original. Existing meeting versions remain unchanged. Investor review is still required.'
    if simple:
        state['draftReview']=copy.deepcopy(normalized['draftReview'])
        state['qualityGate']['sourceAnchorsMatched']=normalized['draftReview']['sourceAnchorsMatched']
        state['issues'].extend(normalized['draftReview']['issues'])
        state['sections']['corrections_log']='Original source preserved. Source links are navigation aids, not factual verification. Unmatched links are listed separately; no note prose was changed.'
        state['sections']['private_review']+='\n\n### Source links and completeness\n'+'\n'.join('- '+x for x in normalized['draftReview']['issues'])
    if candidate:
        state['qualityGate']['missingAnswerClaims']=[e['id'] for e in entries if e.get('answerMissing')]
        state['candidateProfile']=candidate
        if review is not None:
            state['candidateReview']=copy.deepcopy(review)
            state['qualityGate']['independentAuditPassed']=review['passed']
            if not review['passed']:
                state['issues'].insert(0,'Comparison candidate did not pass its independent audit: '+str(review['materialIssues'])+' material and '+str(review['editorialIssues'])+' editorial findings. Read Private Review before using these outputs.')
        state['meetingEdition']='meetings-v2'
        state['reviewImport']['candidateProfile']=candidate
        state['inventory']['exchanges']=[{k:e[k] for k in ('id','question','question_anchor','answer_anchor','visibility')} for e in entries]
        c.route_private_qa(state)
        state['issues'].append('Opt-in comparison candidate; production generation and the default meeting version are unchanged.')
    if preserved is not None:
        state['sections'].update(copy.deepcopy(preserved))
        state['reviewImport']['preservedSectionKeys']=sorted(preserved)
    state['completedSections']=list(state['sections'])
    return sid,jid,state


def register(bp,get_db,ensure,invalidate=None):
    @bp.post('/api/summary-lab/review-import/<parent_id>')
    def import_review(parent_id):
        if request.content_length and request.content_length>3000000:
            return jsonify(error='Review import is too large.'),413
        body=request.get_json(silent=True)
        if not isinstance(body,dict):return jsonify(error='Expected a review package.'),400
        ensure()
        with get_db(commit=True) as (_,cur):
            cur.execute('SELECT title,raw_notes,topic,topic_type FROM meeting_summaries WHERE id=%s FOR SHARE',(parent_id,))
            parent=cur.fetchone()
            if not parent:return jsonify(error='Original meeting not found.'),404
            source=parent.get('raw_notes') or ''
            # Preservation comes only from the saved server baseline, never client prose.
            body.pop('_preservedSections',None)
            if body.get('preserveOtherSections') is True:
                cur.execute('SELECT state,source FROM summary_lab_experiments WHERE summary_id=%s ORDER BY created_at DESC LIMIT 1 FOR SHARE',(parent_id,))
                baseline=cur.fetchone()
                if not baseline or baseline.get('source')!=source:return jsonify(error='Saved baseline source unavailable or changed.'),409
                keep={k:v for k,v in (baseline.get('state') or {}).get('sections',{}).items() if k not in {'brief','quick_take','meeting_notes','meeting_assessment','qa_concise','qa_detailed','qa_working'}}
                body['_preservedSections']=keep
            try:sid,jid,state=prepare(parent_id,source,body)
            except ValueError as exc:return jsonify(error=str(exc)),409
            cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('review-import:'+sid,))
            cur.execute('SELECT id FROM summary_lab_experiments WHERE id=%s',(jid,))
            reused=bool(cur.fetchone())
            if not reused:
                # New IDs only. Never update an original or start an audio/model worker.
                cur.execute('''INSERT INTO meeting_summaries
                    (id,title,raw_notes,topic,topic_type,source_type,doc_type,source_meta)
                    VALUES (%s,%s,%s,%s,%s,'review-import','meeting',%s::jsonb)''',
                    (sid,body['title'].strip(),source,parent.get('topic') or 'General',parent.get('topic_type') or 'other',json.dumps(state['reviewImport'])))
                cur.execute('''INSERT INTO summary_lab_experiments
                    (id,title,source,source_hash,baseline,focus,version,model,state,summary_id,
                     output_mode,status,automatic,recovery_enabled)
                    VALUES (%s,%s,%s,%s,'{}'::jsonb,'','review-import-v1',
                    'ChatGPT subscription assisted review',%s::jsonb,%s,%s,'needs_review',FALSE,FALSE)''',
                    (jid,body['title'].strip(),source,state['sourceHash'],json.dumps(state),sid,c.VERSION))
        if invalidate:invalidate()
        return jsonify(summaryId=sid,experimentId=jid,reused=reused,
                       reviewUrl='/?reviewSummary='+sid+'#view=summary'),200 if reused else 201
