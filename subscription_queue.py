"""Subscription jobs in the existing Lab table; no server model worker or fallback."""
import copy
import hashlib
import json
import re
import secrets
import uuid
from flask import jsonify, request
import consolidated_notes as c
import controlled_meeting

PROVIDER='codex_subscription'

def owned(row):
    return bool(row and (row.get('state') or {}).get('generationProvider')==PROVIDER)

def identity(parent,source,request_id=None):
    if request_id is not None:
        request_id=str(uuid.UUID(request_id))
        parent=parent+':rerun:'+request_id
    sid=str(uuid.uuid5(uuid.NAMESPACE_URL,'charlie:subscription-v1:'+parent+':'+hashlib.sha256(source.encode()).hexdigest()))
    return sid,c.identity(sid,source)[0]

def checked_state(row,body):
    before=row['state'];lease=before.get('subscriptionLease',{})
    if not secrets.compare_digest(str(body.get('token','')),str(lease.get('token','!'))):
        raise ValueError('This Mac does not own this subscription job.')
    state=body.get('state');status=body.get('status','running')
    if not isinstance(state,dict) or state.get('sourceHash')!=row['source_hash'] or state.get('generationProvider')!=PROVIDER or state.get('workflowProfile')!=controlled_meeting.PROFILE:
        raise ValueError('Subscription source or workflow identity changed.')
    if status not in ('running','failed','needs_review','complete'):raise ValueError('Invalid subscription status.')
    if status=='complete':raise ValueError('Subscription drafts always require investor review.')
    if row['status'] in ('needs_review','failed') and (status!=row['status'] or state!=before):
        raise ValueError('Terminal checkpoint differs; reconcile before continuing.')
    result=copy.deepcopy(state);result['subscriptionLease']=lease
    result['reviewImport']=before['reviewImport']
    if state.get('generationMode')!=before.get('generationMode'):raise ValueError('Frozen generation mode changed.')
    if status=='needs_review' and not result.get('investorComplete') and not (result.get('generationMode')=='simple-draft-v1' and result.get('sections')):raise ValueError('Generation is not finished.')
    return result,status

def saved_resume_state(row,parent,source,editorial_only=False):
    if not owned(row) or row.get('status')!='needs_review' or row.get('cancel_requested') or row.get('archived_at'):
        raise ValueError('Only a finished subscription draft can seed a preserved continuation.')
    old=row['state']
    if row.get('source')!=source or old.get('reviewImport',{}).get('parentSummaryId')!=parent:
        raise ValueError('Saved source or original meeting differs.')
    if not old.get('supportingComplete') or not old.get('atomicClaims') or not old.get('claimSourceCheck') or any(v.get('status')!='received' for v in old.get('calls',{}).values()):
        raise ValueError('Saved responses are incomplete or uncertain.')
    state=copy.deepcopy(old)
    if editorial_only:
        import meeting_editorial
        if not old.get('investorComplete') or not old.get('sections',{}).get('investor_note'):raise ValueError('Editorial continuation requires a complete saved note.')
        state['editorialPolicy']=meeting_editorial.POLICY
        for key in ('editorialComplete','editorialReview','editorialIssues','subscriptionIdentity','subscriptionLease'):state.pop(key,None)
        state['qualityResume']={'fromJobId':str(row['id']),'reusedCalls':len(old.get('calls',{})),'editorialOnly':True}
        return state
    state['qualityResume']={'fromJobId':str(row['id']),'claims':{'inventory':copy.deepcopy(old['atomicClaims']),'check':copy.deepcopy(old['claimSourceCheck'])},'reusedCalls':len(old.get('calls',{}))}
    if old.get('sections',{}).get('investor_note') and old.get('claimConsistencyCheck') and old.get('noteAllowedClaims'):
        from thesis_imports import digest
        draft=(old.get('targetedNoteEdits') or {}).get('result')
        if not draft:
            stage='Automatic investor note correction' if old.get('automaticNoteCorrection') else 'Investor note claim-linked writing'
            draft=old.get('calls',{}).get(stage,{}).get('result')
        if not draft:raise ValueError('Saved note draft is missing.')
        state['qualityResume']['note']={'draft':copy.deepcopy(draft),'check':copy.deepcopy(old['claimConsistencyCheck']),'allowedClaimsHash':digest(old['noteAllowedClaims'])}
    state['automaticQualityPolicy']='source-correction-v3'
    for key in ('investorComplete','subscriptionIdentity','subscriptionLease'):
        state.pop(key,None)
    state['sections'].pop('investor_note',None)
    return state



def intake_payload(body):
    source=body.get('source');filename=body.get('filename');sha=body.get('fileHash')
    if not isinstance(source,str) or not source.strip() or len(source)>c.SOURCE_MAX_CHARS:
        raise ValueError('Readable local transcript within the supported length is required; no truncation or paid fallback.')
    if not isinstance(filename,str) or not 1<=len(filename)<=240 or any(x in filename for x in ('/',chr(92),'\n','\r')):
        raise ValueError('Invalid original filename.')
    if not isinstance(sha,str) or not re.fullmatch('[0-9a-f]{64}',sha):raise ValueError('Original file hash required.')
    if body.get('localProcessing') is not True:raise ValueError('Local transcription/extraction required.')
    parent=str(uuid.uuid5(uuid.NAMESPACE_URL,'charlie:local-summary-source:'+sha))
    revision=body.get('transcriptionRevision')
    if revision is not None:
        if body.get('approveReprocess') is not True:
            raise ValueError('Explicit approval is required for a new transcription version.')
        try: revision=str(uuid.UUID(revision))
        except (ValueError,TypeError,AttributeError):raise ValueError('Invalid transcription revision ID.')
        parent=str(uuid.uuid5(uuid.NAMESPACE_URL,'charlie:local-transcription-revision:'+parent+':'+revision))
    return parent,filename,source,sha

def register(bp,get_db,ensure,version,invalidate=None):
    @bp.get('/api/summary-lab/subscription-capabilities')
    def subscription_capabilities():
        return jsonify(generationModes=['simple-draft-v1'],automaticDefault='simple-draft-v1',paidFallback=False)

    @bp.post('/api/summary-lab/subscription-intake')
    def local_intake():
        # This route persists a local transcript and subscription intent atomically.
        # It never invokes a transcription, legacy-summary or paid Lab worker.
        if not request.headers.get('Authorization','').startswith('ApiKey '):return jsonify(error='Mac agent authentication required.'),403
        body=request.get_json(silent=True) or {}
        try:parent,filename,source,file_hash=intake_payload(body)
        except ValueError as exc:return jsonify(error=str(exc)),400
        mode=body.get('generationMode')
        if mode not in (None,'simple-draft-v1'):return jsonify(error='Unknown generation mode.'),400
        ensure();sid,jid=identity(parent,source)
        meta={'method':'local-folder-intake','fileHash':file_hash,'filename':filename,'paidApiCalls':0,
              'transcription':'local; speaker identity is not inferred'}
        if body.get('transcriptionRevision'):
            meta.update(parentSummaryId=str(uuid.uuid5(uuid.NAMESPACE_URL,'charlie:local-summary-source:'+file_hash)),
                        transcriptionRevision=body['transcriptionRevision'])
        with get_db(commit=True) as (_,cur):
            if body.get('transcriptionRevision'):
                cur.execute('SELECT raw_notes FROM meeting_summaries WHERE id=%s',(meta['parentSummaryId'],))
                if not cur.fetchone():return jsonify(error='Original meeting transcript not found; cannot create a linked revision.'),409
            cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('meeting-api:'+hashlib.sha256(source.encode()).hexdigest(),))
            cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('local-intake:'+parent,))
            cur.execute('SELECT raw_notes FROM meeting_summaries WHERE id=%s',(parent,));original=cur.fetchone()
            if original and original['raw_notes']!=source:return jsonify(error='This original already has a different frozen transcript; review before creating another version.'),409
            if not original:
                cur.execute("INSERT INTO meeting_summaries (id,title,raw_notes,source_type,doc_type,source_meta) VALUES (%s,%s,%s,'local-transcript','meeting',%s::jsonb)",
                            (parent,filename,source,json.dumps(meta)))
            cur.execute('SELECT id,state FROM summary_lab_experiments WHERE id=%s',(jid,));existing=cur.fetchone()
            if existing and (existing.get('state') or {}).get('generationMode')!=mode:
                return jsonify(error='This original already has a different frozen workflow. No duplicate generation started.'),409
            if not existing:
                cur.execute("SELECT id,status,state FROM summary_lab_experiments WHERE source_hash=%s AND state->>'generationProvider'='paid_api' AND status IN ('queued','running') LIMIT 1",(hashlib.sha256(source.encode()).hexdigest(),))
                if cur.fetchone():return jsonify(error='An API version is already queued or running for this transcript. Open that version before starting another.'),409
                state=controlled_meeting.initial_state(hashlib.sha256(source.encode()).hexdigest())
                if mode:state['generationMode']=mode
                state.update(meetingTitle=filename,generationProvider=PROVIDER,progress='Local transcript saved. Waiting for your Mac and ChatGPT sign-in; no paid fallback.',
                             reviewImport={**meta,'parentSummaryId':parent})
                title=filename+' — Subscription draft'
                cur.execute("INSERT INTO meeting_summaries (id,title,raw_notes,source_type,doc_type,source_meta) VALUES (%s,%s,%s,'review-import','meeting',%s::jsonb)",(sid,title,source,json.dumps(state['reviewImport'])))
                cur.execute("""INSERT INTO summary_lab_experiments (id,title,source,source_hash,baseline,focus,version,model,state,summary_id,output_mode,status,automatic,recovery_enabled)
                    VALUES (%s,%s,%s,%s,'{}'::jsonb,'',%s,'ChatGPT subscription',%s::jsonb,%s,%s,'queued',FALSE,FALSE)""",
                    (jid,title,source,state['sourceHash'],version,json.dumps(state),sid,c.VERSION))
        if invalidate:invalidate()
        return jsonify(id=jid,summaryId=sid,parentSummaryId=parent,reused=bool(existing),reviewUrl='/?reviewSummary='+sid+'#view=summary'),200 if existing else 202

    @bp.post('/api/summary-lab/subscription/<parent>')
    def enqueue_subscription(parent):
        ensure()
        with get_db(commit=True) as (_,cur):
            cur.execute('SELECT title,raw_notes,topic,topic_type FROM meeting_summaries WHERE id=%s FOR SHARE',(parent,));original=cur.fetchone()
            if not original:return jsonify(error='Saved meeting not found.'),404
            source=original.get('raw_notes') or ''
            if not source.strip() or len(source)>c.SOURCE_MAX_CHARS:return jsonify(error='A saved transcript within the supported length is required. No transcription or API generation was started.'),409
            generation_mode=(request.get_json(silent=True) or {}).get('generationMode')
            if generation_mode not in (None,'simple-draft-v1'):return jsonify(error='Unknown generation mode.'),400
            request_id=(request.get_json(silent=True) or {}).get('requestId')
            if generation_mode and not request_id:return jsonify(error='A distinct requestId preserves existing versions.'),400
            try:sid,jid=identity(parent,source,request_id)
            except (ValueError,TypeError,AttributeError):return jsonify(error='Rerun requestId must be a UUID; no generation started.'),400
            cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('meeting-api:'+hashlib.sha256(source.encode()).hexdigest(),))
            cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('subscription:'+jid,))
            cur.execute('SELECT id FROM summary_lab_experiments WHERE id=%s',(jid,));existing=cur.fetchone()
            if not existing:
                cur.execute("SELECT id,status,state FROM summary_lab_experiments WHERE source_hash=%s AND state->>'generationProvider'='paid_api' AND status IN ('queued','running') LIMIT 1",(hashlib.sha256(source.encode()).hexdigest(),))
                if cur.fetchone():return jsonify(error='An API version is already queued or running for this transcript. Open that version before starting another.'),409
                state=controlled_meeting.initial_state(hashlib.sha256(source.encode()).hexdigest())
                if generation_mode:state['generationMode']=generation_mode
                resume_id=(request.get_json(silent=True) or {}).get('resumeFromJobId')
                if resume_id:
                    if generation_mode:return jsonify(error='A different recipe cannot resume frozen work.'),400
                    if not request_id:return jsonify(error='A distinct requestId is required for a preserved continuation.'),400
                    try:resume_id=str(uuid.UUID(resume_id))
                    except (ValueError,TypeError,AttributeError):return jsonify(error='Invalid saved job ID.'),400
                    cur.execute('SELECT * FROM summary_lab_experiments WHERE id=%s FOR SHARE',(resume_id,));prior=cur.fetchone()
                    try:state=saved_resume_state(prior,parent,source,editorial_only=(request.get_json(silent=True) or {}).get('editorialOnly') is True)
                    except ValueError as exc:return jsonify(error=str(exc)),409
                state.update(meetingTitle=original['title'],generationProvider=PROVIDER,progress='Waiting for your Mac: awake, online and signed into ChatGPT. No API fallback.',reviewImport={'parentSummaryId':parent,'method':'subscription-generation','paidApiCalls':0})
                title=original['title']+' — Subscription draft'
                cur.execute("""INSERT INTO meeting_summaries (id,title,raw_notes,topic,topic_type,source_type,doc_type,source_meta)
                    VALUES (%s,%s,%s,%s,%s,'review-import','meeting',%s::jsonb)""",(sid,title,source,original.get('topic') or 'General',original.get('topic_type') or 'other',json.dumps(state['reviewImport'])))
                cur.execute("""INSERT INTO summary_lab_experiments (id,title,source,source_hash,baseline,focus,version,model,state,summary_id,output_mode,status,automatic,recovery_enabled)
                    VALUES (%s,%s,%s,%s,'{}'::jsonb,'',%s,'ChatGPT subscription',%s::jsonb,%s,%s,'queued',FALSE,FALSE)""",(jid,title,source,state['sourceHash'],version,json.dumps(state),sid,c.VERSION))
        if invalidate:invalidate()
        return jsonify(id=jid,summaryId=sid,reused=bool(existing),reviewUrl='/?reviewSummary='+sid+'#view=summary'),200 if existing else 202

    @bp.post('/api/summary-lab/subscription-agent/claim')
    def claim_subscription():
        if not request.headers.get('Authorization','').startswith('ApiKey '):return jsonify(error='Mac agent authentication required.'),403
        agent=(request.get_json(silent=True) or {}).get('agentId','')
        if not isinstance(agent,str) or not 16<=len(agent)<=80:return jsonify(error='Stable Mac identity required.'),400
        ensure()
        with get_db(commit=True) as (_,cur):
            cur.execute("SELECT * FROM summary_lab_experiments WHERE status='running' AND state->>'generationProvider'=%s AND state->'subscriptionLease'->>'agentId'=%s AND NOT cancel_requested AND archived_at IS NULL ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1",(PROVIDER,agent))
            existing=cur.fetchone()
            if existing:return jsonify(job=dict(existing))
            cur.execute("""SELECT * FROM summary_lab_experiments WHERE status='queued' AND state->>'generationProvider'=%s
                AND NOT cancel_requested AND archived_at IS NULL ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1""",(PROVIDER,));row=cur.fetchone()
            if not row:return jsonify(job=None)
            state=row['state'];state['subscriptionLease']={'token':secrets.token_urlsafe(32),'agentId':agent}
            state['progress']='Claimed by your Mac; subscription generation starting. No API fallback.'
            cur.execute("UPDATE summary_lab_experiments SET state=%s::jsonb,status='running',updated_at=NOW() WHERE id=%s",(json.dumps(state),row['id']))
            row=dict(row,state=state,status='running')
        return jsonify(job=row)

    @bp.post('/api/summary-lab/subscription-agent/<jid>/checkpoint')
    def subscription_checkpoint(jid):
        if not request.headers.get('Authorization','').startswith('ApiKey '):return jsonify(error='Mac agent authentication required.'),403
        if request.content_length and request.content_length>10000000:return jsonify(error='Checkpoint too large.'),413
        ensure();body=request.get_json(silent=True) or {}
        with get_db(commit=True) as (_,cur):
            cur.execute('SELECT * FROM summary_lab_experiments WHERE id=%s FOR UPDATE',(jid,));row=cur.fetchone()
            if not owned(row):return jsonify(error='Subscription job not found.'),404
            if row.get('cancel_requested') or row['status']=='cancelled':return jsonify(error='Subscription job stopped; do not submit another model call.'),409
            try:state,status=checked_state(row,body)
            except ValueError as exc:return jsonify(error=str(exc)),409
            error='Local subscription generation stopped. Saved receipts require review; no API fallback.' if status=='failed' else None
            cur.execute('UPDATE summary_lab_experiments SET state=%s::jsonb,status=%s,error=%s,updated_at=NOW() WHERE id=%s',(json.dumps(state),status,error,jid))
        return jsonify(saved=True,status=status)

    @bp.post('/api/summary-lab/subscription-agent/<jid>/resume')
    def resume_subscription(jid):
        if not request.headers.get('Authorization','').startswith('ApiKey '):return jsonify(error='Mac agent authentication required.'),403
        ensure();body=request.get_json(silent=True) or {}
        with get_db(commit=True) as (_,cur):
            cur.execute('SELECT * FROM summary_lab_experiments WHERE id=%s FOR UPDATE',(jid,));row=cur.fetchone()
            if not owned(row):return jsonify(error='Subscription job not found.'),404
            lease=row['state'].get('subscriptionLease',{})
            if not secrets.compare_digest(str(body.get('token','')),str(lease.get('token','!'))):return jsonify(error='Owning Mac required.'),409
            if row['status']!='failed' or row.get('cancel_requested') or row.get('archived_at'):return jsonify(error='Only a stopped failed draft can resume.'),409
            if any(v.get('status')=='submitted' for v in row['state'].get('calls',{}).values()):return jsonify(error='Uncertain model submission must be reconciled first; no retry.'),409
            cur.execute("UPDATE summary_lab_experiments SET status='running',error=NULL,updated_at=NOW() WHERE id=%s",(jid,))
        return jsonify(resumed=True,id=jid)
