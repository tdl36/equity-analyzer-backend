"""Private, durable guided-reading workspace; dispatches the existing Summary Lab worker."""
import io
import hashlib
import json
import uuid
import time
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from flask import Blueprint, jsonify, request, send_file
import document_companion as reader
import model_registry
from thesis_imports import current, digest, ticker_value

LIMIT=200000
OCR_SLOTS=threading.BoundedSemaphore(1)


def image_text(image,deadline):
    import csv
    import tempfile
    from pdf_text import executable
    if time.monotonic()>=deadline:raise ValueError('Extraction time allowance reached; split this scan into smaller documents.')
    if not OCR_SLOTS.acquire(blocking=False):raise ValueError('OCR is busy. Try the import again shortly; no model was called.')
    try:
        command=executable('tesseract')
        if not command:raise ValueError('OCR is unavailable on this server. Paste reviewed text instead.')
        with tempfile.TemporaryDirectory(prefix='charlie-reader-image-') as directory:
            path=Path(directory)/'page.png';image.save(path,format='PNG')
            result=subprocess.run([command,str(path),'stdout','-l','eng','--psm','3','tsv'],capture_output=True,text=True,check=True,timeout=min(15,max(1,deadline-time.monotonic())))
        values=list(csv.DictReader(io.StringIO(result.stdout),delimiter='\t'))
    finally:OCR_SLOTS.release()
    lines={};weighted=chars=0
    for row in values:
        word=(row.get('text') or '').strip();confidence=float(row.get('conf',-1))
        if not word or confidence<0:continue
        key=tuple(row.get(k) for k in ('block_num','par_num','line_num'))
        lines.setdefault(key,[]).append(word);weighted+=confidence*len(word);chars+=len(word)
    return {'text':'\n'.join(' '.join(words) for words in lines.values()),'confidence':weighted/chars if chars else 0}


def normalize_pages(pages):
    if not isinstance(pages,list) or not 1<=len(pages)<=100:raise ValueError('Provide 1–100 pages.')
    result=[]
    for i,p in enumerate(pages):
        if not isinstance(p,dict) or not isinstance(p.get('text'),str) or '\x00' in p['text']:raise ValueError('Invalid page text.')
        result.append({'page':i+1,'text':p['text']})
    if sum(len(p['text']) for p in result)>LIMIT:raise ValueError('Source exceeds 200,000 characters. Nothing was truncated.')
    reader.split_pages(result)
    return result


def extract(filename,data):
    """Free local extraction. OCR never implies faithful reading order or verified figures."""
    import tempfile
    deadline=time.monotonic()+40
    if not data or len(data)>20*1024*1024:raise ValueError('Choose a file up to 20 MB.')
    ext=Path(filename).suffix.lower();issues=[]
    if ext in ('.txt','.md'):
        pages=[{'page':1,'text':data.decode('utf-8-sig')}]
    elif ext=='.pdf':
        import pdf_text
        from PIL import Image
        from PyPDF2 import PdfReader
        if len(PdfReader(io.BytesIO(data)).pages)>100:raise ValueError('Use a PDF of at most 100 pages.')
        def bounded_ocr(raw,page):
            remaining=deadline-time.monotonic()
            if remaining<2:raise ValueError('OCR time allowance reached; split this scan into smaller documents.')
            with tempfile.TemporaryDirectory(prefix='charlie-reader-page-') as directory:
                path=Path(directory)/'source.pdf';path.write_bytes(raw);target=Path(directory)/'page'
                executable=pdf_text.executable('pdftoppm')
                if not executable:raise ValueError('PDF OCR is unavailable on this server. Paste reviewed text instead.')
                subprocess.run([executable,'-f',str(page),'-l',str(page),'-singlefile','-scale-to','2400','-png',str(path),str(target)],capture_output=True,timeout=min(15,remaining),check=True)
                with Image.open(str(target)+'.png') as image:return image_text(image,deadline)
        with tempfile.TemporaryDirectory(prefix='charlie-reader-') as cache:
            result=pdf_text.extract(data,strict=False,root=Path(cache),ocr=bounded_ocr,engine_id='reader-bounded-ocr-v1')
        pages=[{'page':p['page'],'text':p['text']} for p in result['pages']]
        issues=result.get('limitations',[])
        issues.append('Check page order, columns, tables, footnotes and any image-only regions against the original PDF.')
    elif ext in ('.png','.jpg','.jpeg','.webp'):
        from PIL import Image
        with Image.open(io.BytesIO(data)) as image:
            if image.width*image.height>40000000:raise ValueError('Image exceeds 40 megapixels.')
            image.load()
            result=image_text(image,deadline)
            if result['confidence']<70:raise ValueError('OCR confidence is low. Supply a clearer image or paste reviewed text.')
            text=result['text']
        pages=[{'page':1,'text':text}];issues=['OCR can misread figures, names and reading order. Review against the original before explaining.']
    else:raise ValueError('Use PDF, PNG, JPEG, WebP, UTF-8 text or pasted text.')
    if not any(p['text'].strip() for p in pages):raise ValueError('No readable text was extracted. Supply a clearer/smaller scan or paste reviewed text. No model was called.')
    return normalize_pages(pages),issues


def create_blueprint(get_db,authenticated,lab,credentials,budget_blocked=lambda: False):
    bp=Blueprint('document_companion',__name__)
    ready=False
    schema_lock=threading.Lock()
    def ensure():
        nonlocal ready
        with schema_lock:
            if ready:return
            lab.ensure()
            with get_db(commit=True) as (_,cur):
                cur.execute("SELECT pg_advisory_xact_lock(hashtext('document-companion-schema'))")
                cur.execute('''CREATE TABLE IF NOT EXISTS document_companion_sources (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, ticker TEXT NOT NULL, pages JSONB NOT NULL,
                    source_hash TEXT NOT NULL, original BYTEA, filename TEXT, limitations JSONB NOT NULL,
                    reviewed BOOLEAN NOT NULL DEFAULT FALSE, original_hash TEXT, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())''')
                cur.execute('ALTER TABLE document_companion_sources ADD COLUMN IF NOT EXISTS original_hash TEXT')
                cur.execute("CREATE INDEX IF NOT EXISTS document_companion_identity_idx ON summary_lab_experiments(focus) WHERE output_mode='document-companion-v1'")
                cur.execute("CREATE INDEX IF NOT EXISTS document_companion_document_idx ON summary_lab_experiments((baseline->>'documentId'),created_at DESC) WHERE output_mode='document-companion-v1'")
                cur.execute('''CREATE TABLE IF NOT EXISTS document_companion_glossary (
                    id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES document_companion_sources(id),
                    run_id TEXT NOT NULL, sentence_id TEXT NOT NULL, ticker TEXT NOT NULL,
                    term TEXT NOT NULL, definition TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE(run_id,sentence_id,term))''')
            ready=True
    @bp.before_request
    def authorize():
        if not authenticated():return jsonify(error='Sign in to read your private documents.'),401
        if request.content_length and request.content_length>22*1024*1024:return jsonify(error='Upload exceeds 22 MB.'),413
        ensure()
    @bp.after_request
    def private(response):
        response.headers['Cache-Control']='private, no-store';response.headers['X-Content-Type-Options']='nosniff';return response
    @bp.errorhandler(ValueError)
    def invalid(exc):return jsonify(error=str(exc)),400
    def payload():
        value=request.get_json()
        if not isinstance(value,dict):raise ValueError('Send an object with the requested fields.')
        return value
    def source(cur,ident):
        cur.execute('SELECT id,title,ticker,pages,source_hash,original_hash,filename,limitations,reviewed,created_at FROM document_companion_sources WHERE id=%s',(ident,))
        row=cur.fetchone()
        if not row:raise ValueError('Saved document not found.')
        return dict(row)
    def run_row(cur,ident):
        cur.execute('SELECT id,title,status,error,state,baseline,model,updated_at FROM summary_lab_experiments WHERE id=%s AND output_mode=%s',(ident,reader.MODE))
        row=cur.fetchone()
        if not row:raise ValueError('Saved reader run not found.')
        return dict(row)
    def public_run(row):
        r=dict(row);state=dict(r['state']);calls=state.pop('calls',{})
        state['uncertainCall']=any(c.get('status')!='received' for c in calls.values())
        state['receivedCalls']=sum(c.get('status')=='received' for c in calls.values())
        r['state']=state
        r['baseline']={k:v for k,v in r['baseline'].items() if k!='pages'}
        r['attention']=r['status'] in ('queued','running') and (datetime.now(timezone.utc)-r['updated_at']).total_seconds()>600
        return r
    @bp.get('/api/document-companion')
    def listing():
        with get_db() as (_,cur):
            cur.execute('SELECT id,title,ticker,reviewed,created_at FROM document_companion_sources ORDER BY created_at DESC LIMIT 100')
            return jsonify(documents=[dict(r) for r in cur.fetchall()],models=[m for m in model_registry.picker_models() if m['provider']=='anthropic'],defaultModel=model_registry.role('summary'))
    @bp.post('/api/document-companion')
    def intake():
        original=None;filename=None;issues=[]
        if request.mimetype=='multipart/form-data':
            upload=request.files.get('file')
            if not upload:raise ValueError('Select a file.')
            original=upload.read(20*1024*1024+1);filename=Path(upload.filename or 'document').name
            try:pages,issues=extract(filename,original)
            except ValueError:raise
            except Exception as exc:raise ValueError('Text extraction is unavailable or failed ('+type(exc).__name__+'). Paste reviewed text instead; no model was called.') from exc
            title=request.form.get('title') or filename;ticker=request.form.get('ticker','')
        else:
            data=payload();pages=normalize_pages([{'text':data.get('text','')}]);title=data.get('title','Untitled document');ticker=data.get('ticker','')
            original=data['text'].encode('utf-8');filename='pasted-text.txt'
        if not isinstance(title,str) or not title.strip() or len(title)>250:raise ValueError('Use a title of 1–250 characters.')
        ticker=ticker_value(ticker) if ticker else '';ident=str(uuid.uuid4())
        with get_db(commit=True) as (_,cur):
            cur.execute('INSERT INTO document_companion_sources(id,title,ticker,pages,source_hash,original,filename,limitations,original_hash) VALUES(%s,%s,%s,%s::jsonb,%s,%s,%s,%s::jsonb,%s)',(ident,title,ticker,json.dumps(pages),digest(pages),original,filename,json.dumps(issues),hashlib.sha256(original).hexdigest() if original else None))
        return jsonify(id=ident),201
    @bp.get('/api/document-companion/<ident>')
    def detail(ident):
        with get_db() as (_,cur):
            row=source(cur,ident)
            cur.execute("SELECT id,title,status,error,state,baseline,model,updated_at FROM summary_lab_experiments WHERE output_mode=%s AND baseline->>'documentId'=%s ORDER BY created_at DESC",(reader.MODE,ident))
            runs=[public_run(dict(r)) for r in cur.fetchall()]
        return jsonify(document=row,units=reader.split_pages(row['pages']),runs=runs)
    @bp.get('/api/document-companion/<ident>/original')
    def original(ident):
        with get_db() as (_,cur):
            cur.execute('SELECT original,filename FROM document_companion_sources WHERE id=%s',(ident,));row=cur.fetchone()
        if not row or not row['original']:return jsonify(error='This source was pasted text.'),404
        return send_file(io.BytesIO(bytes(row['original'])),as_attachment=True,download_name=row['filename'],mimetype='application/octet-stream')
    @bp.post('/api/document-companion/<ident>/review')
    def review(ident):
        body=payload();pages=normalize_pages(body.get('pages'))
        if body.get('confirmed') is not True:raise ValueError('Confirm the extracted source before freezing it.')
        with get_db(commit=True) as (_,cur):
            cur.execute('SELECT id FROM document_companion_sources WHERE id=%s FOR UPDATE',(ident,));row=source(cur,ident)
            if row['reviewed']:raise ValueError('Source is frozen. Import a new version to change it.')
            if body.get('sourceHash')!=row['source_hash']:return jsonify(error='Source changed. Reload before confirming.'),409
            cur.execute('UPDATE document_companion_sources SET pages=%s::jsonb,source_hash=%s,reviewed=TRUE WHERE id=%s',(json.dumps(pages),digest(pages),ident))
        return jsonify(saved=True)
    def context_for(cur,ticker):
        live=current(cur,ticker) if ticker else None
        if not live:return None
        return {'id':'C1','ticker':ticker,'asOf':str(live['updated_at']),'kind':'saved Charlie thesis snapshot, not current market verification',
                'analysis':{k:live['analysis'].get(k) for k in ('thesis','signposts','threats','conclusion')}}
    @bp.get('/api/document-companion/<ident>/context')
    def context(ident):
        with get_db() as (_,cur):
            row=source(cur,ident);value=context_for(cur,row['ticker'])
        return jsonify(context=value,contextHash=digest(value))
    def plan_for(cur,ident,body):
        row=source(cur,ident)
        if not row['reviewed']:raise ValueError('Review and freeze source text first.')
        context=None
        if body.get('useContext') is True:
            context=context_for(cur,row['ticker'])
            if not context or body.get('contextHash')!=digest(context):raise ValueError('Charlie context changed or is absent. Reload and review it first.')
        if len(json.dumps(context))>20000:raise ValueError('Saved thesis context is too long for this reader. Continue without context.')
        source_text=json.dumps(row['pages'],ensure_ascii=False)
        plan={'recipe':reader.MODE,'documentId':ident,'sourceHash':reader.sha(source_text),'pages':row['pages'],'context':context,'ticker':row['ticker'],'documentTitle':row['title'],'task':'read'}
        models=[m['model'] for m in model_registry.picker_models() if m['provider']=='anthropic']
        model=body.get('model')
        if model not in models:raise ValueError('Select an active supported model.')
        model_registry.ensure_active(model)
        return row,plan,source_text,model
    @bp.post('/api/document-companion/<ident>/plan')
    def preview(ident):
        body=payload()
        with get_db() as (_,cur):row,plan,text,model=plan_for(cur,ident,body)
        groups=reader.batches(reader.split_pages(row['pages']));output=8000+12000*len(groups)
        estimated_input=(len(text)+len(json.dumps(plan['context']))*(len(groups)+1)+6000*(len(groups)+1))//3
        cost=model_registry.estimate(model,{'input_tokens':estimated_input,'output_tokens':output})
        return jsonify(planHash=digest({'plan':plan,'model':model}),calls=1+len(groups),units=sum(map(len,groups)),model=model,
                       outputTokenCeiling=output,planningCostUsd=cost,costLabel='Planning scenario at full output allowance; input is estimated, not a quote or spending cap.')
    def enqueue(cur,row,plan,text,model,event):
        # Event ID cannot be reused for different paid work. A second click returns its original receipt.
        if not isinstance(event,str):raise ValueError('A stable submission ID is required.')
        jid='reader-'+str(uuid.UUID(event));identity=digest({'plan':plan,'model':model})
        cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',(jid,))
        cur.execute('SELECT id,baseline,model FROM summary_lab_experiments WHERE id=%s',(jid,));old=cur.fetchone()
        if old:
            if digest({'plan':old['baseline'],'model':old['model']})!=identity:raise ValueError('Submission identity already belongs to different work.')
            return jid,False
        # Also coalesce identical plans, even across browser tabs / regenerated event IDs.
        cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('reader-plan:'+identity,))
        cur.execute('SELECT id FROM summary_lab_experiments WHERE output_mode=%s AND focus=%s ORDER BY created_at LIMIT 1',(reader.MODE,identity));old=cur.fetchone()
        if old:return old['id'],False
        state={'planHash':reader.sha(json.dumps(plan,sort_keys=True))}
        cur.execute('''INSERT INTO summary_lab_experiments(id,title,source,source_hash,baseline,focus,version,model,state,output_mode)
                       VALUES(%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s::jsonb,%s)''',
                    (jid,row['title'],text,reader.sha(text),json.dumps(plan),identity,__import__('summary_lab').VERSION,model,json.dumps(state),reader.MODE))
        return jid,True
    @bp.post('/api/document-companion/<ident>/generate')
    def generate(ident):
        body=payload()
        if body.get('approved') is not True:raise ValueError('Explicit processing approval is required.')
        if budget_blocked():raise ValueError('The research budget currently blocks generation. No call was submitted.')
        if not credentials.get('anthropic'):raise ValueError('Research credentials are unavailable.')
        with get_db(commit=True) as (_,cur):
            row,plan,text,model=plan_for(cur,ident,body)
            if body.get('planHash')!=digest({'plan':plan,'model':model}):raise ValueError('Processing plan changed. Review it again.')
            jid,new=enqueue(cur,row,plan,text,model,body.get('eventId',''))
        if new:lab.start_prepared(jid)
        return jsonify(id=jid),202
    @bp.post('/api/document-companion/<ident>/dispatch')
    def dispatch(ident):
        body=payload()
        with get_db() as (_,cur):
            row=run_row(cur,body.get('runId'))
            if row['baseline']['documentId']!=ident or row['status']!='queued':
                return jsonify(error='Only an already approved, still-queued job can be dispatched. Running or uncertain calls are never retried.'),409
        if budget_blocked():raise ValueError('Research budget blocks dispatch.')
        lab.start_prepared(row['id'])
        return jsonify(id=row['id']),202
    @bp.post('/api/document-companion/<ident>/followup')
    def followup(ident):
        body=payload();question=body.get('question','')
        if body.get('approved') is not True or not isinstance(question,str) or not 1<=len(question.strip())<=2000:raise ValueError('Approve a question of 1–2,000 characters.')
        if budget_blocked():raise ValueError('The research budget currently blocks generation. No call was submitted.')
        if not credentials.get('anthropic'):raise ValueError('Research credentials are unavailable.')
        with get_db(commit=True) as (_,cur):
            row=source(cur,ident);parent=run_row(cur,body.get('runId'))
            if parent['baseline']['documentId']!=ident or parent['baseline']['task']!='read':raise ValueError('Select this document’s reading run.')
            units=reader.split_pages(row['pages']);index=next((i for i,u in enumerate(units) if u['id']==body.get('sentenceId')),None)
            if index is None:raise ValueError('Select a source sentence.')
            text=json.dumps(row['pages'],ensure_ascii=False)
            plan={'task':'followup','recipe':reader.MODE,'documentId':ident,'sourceHash':reader.sha(text),
                  'parentRunId':parent['id'],'sentenceId':units[index]['id'],'question':question.strip(),
                  'documentTitle':row['title'],'ticker':row['ticker'],'documentOpening':units[:3],
                  'sourceNeighbors':units[max(0,index-2):index+3],'context':parent['baseline'].get('context')}
            jid,new=enqueue(cur,row,plan,text,parent['model'],body.get('eventId',''))
        if new:lab.start_prepared(jid)
        return jsonify(id=jid),202
    @bp.route('/api/document-companion/glossary',methods=['GET','POST'])
    def glossary():
        with get_db(commit=request.method=='POST') as (_,cur):
            if request.method=='POST':
                body=payload();run=run_row(cur,body.get('runId'));doc=source(cur,run['baseline']['documentId'])
                explanation=run['state'].get('explanations',{}).get(body.get('sentenceId'),{})
                term=next((t for t in explanation.get('terms',[]) if t['term']==body.get('term')),None)
                if not term:raise ValueError('Save a term from a received explanation.')
                cur.execute('INSERT INTO document_companion_glossary(id,source_id,run_id,sentence_id,ticker,term,definition) VALUES(%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(run_id,sentence_id,term) DO NOTHING',
                            (str(uuid.uuid4()),doc['id'],run['id'],body['sentenceId'],doc['ticker'],term['term'],term['definition']))
            cur.execute('SELECT * FROM document_companion_glossary ORDER BY created_at DESC LIMIT 500')
            return jsonify(terms=[dict(r) for r in cur.fetchall()])
    @bp.get('/api/document-companion/<ident>/export/<fmt>')
    def export(ident,fmt):
        from document_companion_export import render
        with get_db() as (_,cur):
            doc=source(cur,ident);run=run_row(cur,request.args.get('runId'))
        if run['baseline']['documentId']!=ident or run['baseline']['task']!='read':raise ValueError('Select a reading run for this document.')
        data,mime=render(doc,run,fmt)
        return send_file(io.BytesIO(data),mimetype=mime,as_attachment=True,download_name='Charlie-document-companion.'+fmt)
    return bp
