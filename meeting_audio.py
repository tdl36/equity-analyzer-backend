"""Explicit cloud audio intake. Upload/quote is free; no automatic generation fan-out."""
import hashlib,json,math,mimetypes,threading,uuid
from pathlib import Path
from flask import jsonify,request
import model_registry

ROOT=Path('/tmp/charlie-meeting-audio')
EXTS={'.mp3','.mp4','.mpeg','.mpga','.m4a','.wav','.webm','.ogg','.flac'}

def estimate(duration,size,model):
    if not math.isfinite(duration) or not 0<duration<=21600:raise ValueError('Readable audio up to six hours is required.')
    spec=model_registry.MODELS[model];model_registry.ensure_active(model)
    if 'audioInput' not in spec or 'output' not in spec:raise ValueError('Audio pricing unavailable.')
    calls=math.ceil(duration/870) if duration>1350 else 1
    # Deliberately conservative audio allowance plus full output ceilings, not a likely bill.
    input_bound=max(size,duration*1000)+calls*4096
    maximum=(input_bound*spec['audioInput']+calls*65536*spec['output'])/1000000
    return {'model':model,'maxCalls':calls,'durationSeconds':duration,'maximumUsd':round(maximum+.01,2),'pricingRevision':model_registry.REVISION}


def guard(job,model):
    approval=job.get('meetingAudioApproval')
    if not approval:return
    if model!=approval['model'] or model_registry.REVISION!=approval['pricingRevision']:
        raise ValueError('Audio model/pricing changed after approval; no submission.')
    used=job.get('meetingAudioCalls',0)
    if used>=approval['maxCalls']:raise ValueError('Approved audio call limit reached; no additional submission.')
    job['meetingAudioCalls']=used+1


def register(app,get_db,jobs,transcribe,duration_probe,credentials):
    slots=threading.BoundedSemaphore(1)
    def ensure():
        with get_db(commit=True) as (_,cur):cur.execute('''CREATE TABLE IF NOT EXISTS meeting_audio_uploads
            (id TEXT PRIMARY KEY, filename TEXT NOT NULL, file_hash TEXT NOT NULL, quote JSONB NOT NULL,
             status TEXT NOT NULL, summary_id TEXT, error TEXT, created_at TIMESTAMP DEFAULT NOW())''')
    def worker(row,key):
        jid=row['id'];path=ROOT/jid
        try:
            with slots:
                # The existing audio worker has no generation fan-out. Skip its older cleanup;
                # the shared source-preserving terminology stage runs with the meeting package.
                jobs[jid]={'status':'starting','filename':row['filename'],'meetingAudioApproval':row['quote']}
                transcribe(jid,path.read_bytes(),row['filename'],mimetypes.guess_type(row['filename'])[0] or 'audio/mp4',key)
                result=jobs[jid]
                if result.get('status')!='done' or not result.get('text'):raise ValueError('Audio transcription stopped; inspect the saved job. No automatic retry.')
                sid=str(uuid.uuid5(uuid.NAMESPACE_URL,'charlie:cloud-transcript:'+jid))
                with get_db(commit=True) as (_,cur):
                    cur.execute("INSERT INTO meeting_summaries (id,title,raw_notes,source_type,doc_type,source_meta) VALUES (%s,%s,%s,'cloud-transcript','meeting',%s::jsonb)",(sid,row['filename'],result['text'],json.dumps({'method':'explicit-cloud-transcription','fileHash':row['file_hash'],'audioApproval':row['quote']})))
                    cur.execute("UPDATE meeting_audio_uploads SET status='complete',summary_id=%s WHERE id=%s",(sid,jid))
        except Exception:
            with get_db(commit=True) as (_,cur):cur.execute("UPDATE meeting_audio_uploads SET status='needs_attention',error=%s WHERE id=%s",('Transcription interrupted. No automatic retry or note generation. Review the saved audio job before resubmitting.',jid))
    @app.post('/api/meetings/audio/prepare')
    def prepare():
        upload=request.files.get('file')
        if not upload or Path(upload.filename or '').suffix.lower() not in EXTS:return jsonify(error='Select a supported audio file.'),400
        ensure();ROOT.mkdir(mode=0o700,parents=True,exist_ok=True);jid=str(uuid.uuid4());path=ROOT/jid
        # Stream to disk with an explicit upload limit; do not retain a large body in memory.
        digest=hashlib.sha256();size=0
        with path.open('xb') as out:
            while True:
                chunk=upload.stream.read(1024*1024)
                if not chunk:break
                size+=len(chunk)
                if size>100*1024*1024:path.unlink();return jsonify(error='Audio limit is 100 MB.'),400
                digest.update(chunk);out.write(chunk)
        path.chmod(0o600)
        try:q=estimate(float(duration_probe(str(path)) or 0),size,model_registry.role('audio'))
        except ValueError as exc:return jsonify(error=str(exc)),400
        with get_db(commit=True) as (_,cur):cur.execute("INSERT INTO meeting_audio_uploads (id,filename,file_hash,quote,status) VALUES (%s,%s,%s,%s::jsonb,'prepared')",(jid,Path(upload.filename).name,digest.hexdigest(),json.dumps(q)))
        return jsonify(id=jid,**q,scope='Audio transcription only. Note generation requires a separate choice; subscription remains the default.')
    @app.route('/api/meetings/audio/<jid>',methods=['GET','POST'])
    def status(jid):
        ensure();body=request.get_json(silent=True) or {}
        with get_db(commit=request.method=='POST') as (_,cur):
            cur.execute('SELECT * FROM meeting_audio_uploads WHERE id=%s'+(' FOR UPDATE' if request.method=='POST' else ''),(jid,));row=cur.fetchone()
            if not row:return jsonify(error='Upload not found.'),404
            if request.method=='GET':return jsonify(status=row['status'],quote=row['quote'] if row['status']=='prepared' else None,error=row.get('error'),progress=jobs.get(jid,{}).get('progress') or ('Worker status unavailable. Do not resubmit; this upload may require reconciliation.' if row['status']=='running' and jid not in jobs else None),reviewUrl='/?reviewSummary='+row['summary_id']+'#view=summary' if row.get('summary_id') else None)
            if row['status']!='prepared':return jsonify(status=row['status'],reused=True)
            if body.get('approvePaidTranscription') is not True or body.get('maximumUsd')!=row['quote']['maximumUsd']:return jsonify(error='Explicit audio cost approval required.'),400
            key=credentials()
            if not key:return jsonify(error='Configure the audio API key in Settings.'),400
            if not (ROOT/jid).exists():return jsonify(error='Upload is unavailable after server restart. Re-upload; no model call was started.'),409
            if row['quote']['pricingRevision']!=model_registry.REVISION:return jsonify(error='Pricing changed. Prepare a new quote before approval.'),409
            cur.execute("UPDATE meeting_audio_uploads SET status='running' WHERE id=%s",(jid,))
        jobs[jid]={'status':'queued','progress':'Waiting for an audio processing slot; no model submitted yet.'}
        threading.Thread(target=worker,args=(dict(row),key),daemon=True,name='meeting-audio-'+jid[:8]).start()
        return jsonify(status='running'),202
