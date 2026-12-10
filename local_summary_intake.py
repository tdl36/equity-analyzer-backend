"""Existing Mac-agent folder intake: local extraction -> idempotent subscription queue.

No paid provider imports, uploads of audio, original mutations, or new scheduler.
"""
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import requests

ROOT=Path.home()/'.codex/private/charlie-folder-intake'
AUDIO_RUNTIME=Path.home()/'Library/Application Support/Charlie/local-audio'
EXTS={'.mp3','.mp4','.m4a','.wav','.webm','.ogg','.flac','.mpeg','.mpga','.pdf','.docx','.doc','.txt','.md'}
_lock=threading.Lock()
log=logging.getLogger('charlie-agent')


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    temp=path.with_suffix('.tmp')
    with temp.open('w') as f:
        os.chmod(temp,0o600);json.dump(value,f);f.flush();os.fsync(f.fileno())
    temp.replace(path)


def scan(folder,root=ROOT,now=None):
    """Persistent first-run baseline; files arriving while the agent is offline are new."""
    now=time.time() if now is None else now;root=Path(root);folder=Path(folder)
    path=root/'inventory.json';current={}
    for p in folder.iterdir():
        if p.is_file() and not p.is_symlink() and not p.name.startswith('.') and p.suffix.lower() in EXTS:
            stat=p.stat();current[p.name]=[stat.st_size,stat.st_mtime_ns]
    if not path.exists():
        value={'files':{name:{'status':'existing','stamp':stamp} for name,stamp in current.items()},'initializedAt':now}
        save(path,value);return value,[]
    value=json.loads(path.read_text());ready=[]
    for name,stamp in current.items():
        row=value['files'].get(name)
        if row is None:
            row={'status':'existing' if (folder/'Processed'/name).exists() else 'observed','stamp':stamp,'stableSince':now}
            value['files'][name]=row
        if row['status']=='observed':
            if row['stamp']!=stamp:row.update(stamp=stamp,stableSince=now)
            elif now-row['stableSince']>=20 and stamp[0]>0:ready.append(name)
        elif row['status'] in ('extracting','submitting','queued'):ready.append(name)
    save(path,value);return value,ready


def alert(session,base,title,detail):
    r=session.post(base+'/api/alerts',json={'alertType':'local_summary','title':title,'detail':detail},timeout=30)
    r.raise_for_status()


def process(folder,name,row,session,base,root=ROOT,extractor=None):
    folder=Path(folder);root=Path(root);source=folder/name
    data=source.read_bytes();sha=hashlib.sha256(data).hexdigest()
    if row.get('fileHash') and row['fileHash']!=sha:raise ValueError('Original changed after intake; saved version retained for review.')
    work=root/sha;work.mkdir(parents=True,exist_ok=True,mode=0o700)
    receipt=work/'receipt.json'
    if receipt.exists():row.update(json.loads(receipt.read_text()))
    row.update(fileHash=sha)
    def checkpoint(**values):row.update(values);save(receipt,row)
    if row['status'] in ('complete','attention'):return
    if not row.get('historyChecked'):
        history=session.get(base+'/api/transcription-jobs',params={'filename':name},timeout=30)
        history.raise_for_status();prior=history.json()
        if not isinstance(prior,dict) or prior.get('filename')!=name or not isinstance(prior.get('history'),list) or type(prior.get('truncated')) is not bool:
            raise ValueError('Prior processing history unavailable; no generation started.')
        if prior['history'] or prior['truncated']:
            checkpoint(status='attention',progress='Earlier processing exists for this filename; review before another generation.')
            return
        checkpoint(historyChecked=True)
    if not (work/'extracted.json').exists():
        snapshot=work/('original'+source.suffix.lower())
        if not snapshot.exists():snapshot.write_bytes(data);os.chmod(snapshot,0o600)
        checkpoint(status='extracting',progress='Transcribing/extracting locally on your Mac; no paid API.')
        if extractor:extractor(snapshot,work/'extracted.json')
        else:
            env={k:v for k,v in os.environ.items() if k in ('HOME','USER','LOGNAME','TMPDIR','LANG')}
            env.update(PATH='/opt/homebrew/bin:/usr/bin:/bin',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
            outcome=subprocess.run([str(AUDIO_RUNTIME/'.venv/bin/python'),str(Path(__file__).with_name('local_audio_transcribe.py')),
                str(snapshot),str(work/'extracted.json'),str(AUDIO_RUNTIME/'model-large-v3')],env=env,capture_output=True,check=False,timeout=14400)
            if outcome.returncode and not (work/'extracted.json').exists():
                raise RuntimeError('Local extraction failed; no readable saved result.')
    extracted=json.loads((work/'extracted.json').read_text());text=extracted['text']
    is_audio = source.suffix.lower() in {'.mp3','.mp4','.m4a','.wav','.webm','.ogg','.flac','.mpeg','.mpga'}
    if (is_audio and extractor is None) or extracted.get('engine') == 'mlx-whisper-local':
        from local_audio_transcribe import require_quality
        require_quality(extracted, 'en')
    if not isinstance(text,str) or not text.strip() or len(text)>300000:raise ValueError('Local text is empty or exceeds the supported limit; original preserved, no truncation.')
    if not row.get('jobId'):
        overrides=root/'workflow-overrides.json'
        selection=json.loads(overrides.read_text()).get(name) if overrides.exists() else None
        # New arrivals use the improved recipe; submitted requests stay frozen.
        mode=row.get('dispatchMode','simple-draft-v1')
        if selection:
            if selection.get('fileHash')!=sha or selection.get('generationMode')!='simple-draft-v1':
                raise ValueError('Selected workflow does not match this original file.')
            mode=selection['generationMode']
        if 'dispatchMode' in row and row['dispatchMode']!=mode:
            raise ValueError('Submitted workflow is frozen; reconcile the existing request.')
        if mode:
            capability=session.get(base+'/api/summary-lab/subscription-capabilities',timeout=30)
            capability.raise_for_status()
            if mode not in capability.json().get('generationModes',[]):
                raise requests.RequestException('Selected workflow is not yet available; local transcript retained.')
        checkpoint(dispatchMode=mode)
        checkpoint(status='submitting',progress='Saving local transcript and subscription request.')
        # Content-addressed server transaction makes ambiguous transport outcomes safe
        # to reconcile with the identical payload. It does not retry any model call.
        r=session.post(base+'/api/summary-lab/subscription-intake',json={'filename':name,'fileHash':sha,'source':text,'localProcessing':True,**({'generationMode':mode} if mode else {})},timeout=90)
        r.raise_for_status();result=r.json()
        checkpoint(status='queued',jobId=result['id'],summaryId=result['summaryId'],reviewUrl=result['reviewUrl'],progress='Local transcript saved; subscription generation queued.')
    r=session.get(base+'/api/summary-lab/'+row['jobId'],timeout=30);r.raise_for_status();job=r.json()
    if job['status'] in ('failed','cancelled'):
        checkpoint(status='attention',progress='Subscription generation stopped; saved responses need review. No paid fallback.')
    elif job['status']=='needs_review':
        complete=bool(job['state'].get('sections',{}).get('investor_note'))
        checkpoint(status='complete' if complete else 'attention',progress='Ready for review.' if complete else 'Supporting outputs saved; Investor Note withheld for evidence review.')
    else:checkpoint(progress=job['state'].get('progress','Waiting for subscription generation.'))


def once(folder,session,base,root=ROOT,notifier=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (root/'intake.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        inventory,ready=scan(folder,root)
        def notify():
            if notifier:
                try:
                    notifier(inventory,root)
                    save(root/'inventory.json',inventory)
                except Exception:log.warning('Summary Telegram delivery pending; processing continues.')
        notify()
        # One local transcription at a time; queued jobs use the existing worker.
        for name in ready:
            row=inventory['files'][name]
            row['telegramTracking']=True
            if not row.get('startedAlerted'):
                try:
                    alert(session,base,'Local summary started: '+name,{'message':'Local transcription/extraction, then ChatGPT subscription. No paid API fallback.','paidApiCalls':0})
                    row['startedAlerted']=True;save(root/'inventory.json',inventory)
                except requests.RequestException:pass
            notify()
            try:process(folder,name,row,session,base,root)
            except requests.RequestException:
                row['progress']='Charlie connection unavailable; local result retained. No paid fallback.'
            except Exception as exc:
                reason=str(exc) if isinstance(exc,ValueError) and str(exc).startswith('Transcription quality blocked:') else 'Local processing stopped ('+type(exc).__name__+').'
                row.update(status='attention',progress=reason+' Original retained. No paid fallback.')
                if row.get('fileHash'):save(root/row['fileHash']/'receipt.json',row)
            save(root/'inventory.json',inventory)
            notify()
            if row['status'] in ('complete','attention') and not row.get('alerted'):
                try:
                    alert(session,base,'Summary '+('ready: ' if row['status']=='complete' else 'needs attention: ')+name,
                          {'message':row.get('progress'),'reviewUrl':row.get('reviewUrl'),'paidApiCalls':0})
                    row['alerted']=True;save(root/'inventory.json',inventory)
                except requests.RequestException:pass
        # Retry only alert delivery for terminal receipts, never generation.
        for name,row in inventory['files'].items():
            if row['status'] in ('complete','attention') and not row.get('alerted'):
                try:
                    alert(session,base,'Summary '+('ready: ' if row['status']=='complete' else 'needs attention: ')+name,{'message':row.get('progress'),'reviewUrl':row.get('reviewUrl'),'paidApiCalls':0})
                    row['alerted']=True;save(root/'inventory.json',inventory)
                except requests.RequestException:pass


def poll(folder,base,headers):
    if not Path(folder).exists() or not _lock.acquire(blocking=False):return
    def work():
        try:
            repo=Path(__file__).resolve().parent
            # Isolated worker survives UI polling; no credentials in command arguments.
            with (ROOT/'worker.log').open('a') as out:
                os.chmod(ROOT/'worker.log',0o600)
                subprocess.run([str(repo/'.venv/bin/python'),'-E','-s',str(Path(__file__).resolve()),'--once',str(folder)],stdout=out,stderr=out,timeout=15000)
        except Exception:log.warning('Local SUMMARIES intake unavailable; no paid fallback.')
        finally:_lock.release()
    ROOT.mkdir(parents=True,exist_ok=True,mode=0o700)
    threading.Thread(target=work,daemon=True,name='charlie-local-summary-intake').start()

if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--once':raise SystemExit('Use the existing Mac-agent intake.')
    os.umask(0o077)
    from charlie_local_agent import _agent_headers,CHARLIE_API
    session=requests.Session();session.headers.update(_agent_headers())
    from local_summary_notifications import sync,send
    once(Path(sys.argv[2]),session,CHARLIE_API,notifier=lambda inventory,root:sync(inventory,root,send))
