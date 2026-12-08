"""Explicit budgeted API alternative using the existing meeting worker and journal."""
import hashlib
import json
import math
import uuid
from flask import jsonify, request
import controlled_meeting
import consolidated_notes as c
import model_registry


def quote(source, model):
    model_registry.ensure_active(model)
    # Planning range only. Actual per-call worst-case reservations enforce the cap.
    low=model_registry.estimate(model,{'input_tokens':len(source)*5,'output_tokens':60000})
    high=model_registry.estimate(model,{'input_tokens':len(source)*15,'output_tokens':150000})
    if low is None or high is None:raise ValueError('Verified pricing is unavailable; API generation disabled.')
    digest=hashlib.sha256((source+model+model_registry.REVISION+'meetings-v2').encode()).hexdigest()
    return {'quoteId':digest,'model':model,'estimatedLowUsd':round(low,2),'estimatedHighUsd':round(high,2),
            'suggestedLimitUsd':math.ceil(high),'pricingRevision':model_registry.REVISION,
            'scope':'Generation from the saved transcript; transcription is not included.'}


class BudgetBlocked(ValueError):
    pass


def reserve(state,model,system,prompt,tokens):
    budget=state.get('apiBudget')
    if not budget:return
    usage=state.get('callUsage',[])
    if any(x.get('costUsd') is None for x in usage):raise BudgetBlocked('API usage needs reconciliation before further spending.')
    # UTF-8 bytes are a conservative token upper bound, including message overhead.
    bound=model_registry.estimate(model,{'input_tokens':len((system+str(prompt)).encode())+4096,'output_tokens':tokens})
    spent=sum(x['costUsd'] for x in usage)
    if bound is None or spent+bound>budget['maxUsd']:
        raise BudgetBlocked('API spending limit reached before the next call. Completed outputs are preserved; no automatic fallback.')
    state['apiBudgetStatus']={'spentUsd':spent,'nextCallReservedUsd':bound,'maxUsd':budget['maxUsd']}


def register(bp,get_db,ensure,version,model,credentials,dispatch,invalidate=None):
    @bp.route('/api/meetings/<parent>/api',methods=['GET','POST'])
    def api_option(parent):
        ensure();body=request.get_json(silent=True) or {}
        with get_db(commit=request.method=='POST') as (_,cur):
            cur.execute('SELECT title,raw_notes FROM meeting_summaries WHERE id=%s',(parent,));original=cur.fetchone()
            if not original:return jsonify(error='Saved meeting not found.'),404
            source=original.get('raw_notes') or ''
            if not source.strip() or len(source)>c.SOURCE_MAX_CHARS:return jsonify(error='A complete saved transcript is required.'),400
            try:estimate=quote(source,model)
            except ValueError as exc:return jsonify(error=str(exc)),409
            if request.method=='GET':return jsonify(estimate)
            limit=body.get('maxUsd')
            if body.get('approvePaidApi') is not True or body.get('quoteId')!=estimate['quoteId'] or type(limit) not in (int,float) or not math.isfinite(limit) or not 0<limit<=1000:
                return jsonify(error='Review the current estimate and explicitly approve a spending limit.'),400
            try:rid=str(uuid.UUID(body.get('requestId','')))
            except (ValueError,TypeError,AttributeError):return jsonify(error='A stable request ID is required.'),400
            sid=str(uuid.uuid5(uuid.NAMESPACE_URL,'charlie:meeting-api:'+parent+':'+rid));jid,digest=c.identity(sid,source)
            cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('meeting-api:'+digest,))
            cur.execute('SELECT id FROM summary_lab_experiments WHERE id=%s',(jid,));existing=cur.fetchone()
            if existing:return jsonify(id=jid,reviewUrl='/?reviewSummary='+sid+'#view=summary',reused=True)
            key=credentials()
            if not key:return jsonify(error='Configure the research API key in Settings before using paid generation.'),400
            cur.execute("SELECT id,status,state FROM summary_lab_experiments WHERE source_hash=%s AND status IN ('queued','running','failed') FOR UPDATE",(digest,))
            pending=cur.fetchall()
            for other in pending:
                uncertain=any(v.get('status')=='submitted' for v in other['state'].get('calls',{}).values())
                if other['status']=='running' or uncertain:
                    return jsonify(error='An active or uncertain generation exists. Reconcile it before starting an API version.'),409
                if other['status']=='queued':
                    if body.get('replaceQueued') is not True:return jsonify(error='A queued run exists. Explicitly replace that queued run to continue.'),409
            for other in pending:
                if other['status']=='queued':
                    cur.execute("UPDATE summary_lab_experiments SET status='cancelled',cancel_requested=TRUE,error='Queued run replaced by explicitly approved API version.',updated_at=NOW() WHERE id=%s",(other['id'],))
            state=controlled_meeting.initial_state(digest)
            state.update(meetingTitle=original['title'],generationProvider='paid_api',apiBudget={'maxUsd':limit,**estimate},
                         reviewImport={'parentSummaryId':parent,'method':'explicit-api'},progress='Explicitly approved API generation queued.')
            title=original['title']+' — API version'
            cur.execute("INSERT INTO meeting_summaries (id,title,raw_notes,source_type,doc_type,source_meta) VALUES (%s,%s,%s,'review-import','meeting',%s::jsonb)",(sid,title,source,json.dumps(state['reviewImport'])))
            cur.execute("""INSERT INTO summary_lab_experiments (id,title,source,source_hash,baseline,focus,version,model,state,summary_id,output_mode,status,automatic,recovery_enabled)
                VALUES (%s,%s,%s,%s,'{}'::jsonb,'',%s,%s,%s::jsonb,%s,%s,'queued',FALSE,FALSE)""",(jid,title,source,digest,version,model,json.dumps(state),sid,c.VERSION))
        if invalidate:invalidate()
        dispatch(jid,key)
        return jsonify(id=jid,reviewUrl='/?reviewSummary='+sid+'#view=summary',reused=False),202
