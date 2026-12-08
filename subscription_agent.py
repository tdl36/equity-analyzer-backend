"""One subscription job handler in the existing Mac agent. No scheduler or provider API."""
import json
import fcntl
import uuid
import logging
import sys
import subprocess
import os
from pathlib import Path
import threading
import requests
import subscription_meeting as local

ROOT=Path.home()/'.codex/private/charlie-subscription-jobs'
_locks=[threading.Lock(),threading.Lock()]
log=logging.getLogger('charlie-agent')

def execute(job,base,headers):
    root=ROOT/job['id'];root.mkdir(parents=True,exist_ok=True,mode=0o700)
    runtime=Path(__file__).resolve().parent/'.venv'
    if Path(sys.prefix).resolve()!=runtime.resolve():
        # launchd's existing agent uses system Python; keep that service unchanged.
        # Only this handler needs Charlie's workflow dependencies. No auth in args/stdin.
        with (root/'worker.log').open('a') as log_file:
            os.chmod(root/'worker.log',0o600)
            result=subprocess.run([str(runtime/'bin/python'),'-E','-s',str(Path(__file__).resolve()),'--execute'],
                input=json.dumps({'job':job,'base':base}),text=True,stdout=log_file,stderr=log_file)
        if result.returncode:raise RuntimeError('Subscription worker stopped; private receipt review required.')
        return
    remote=job['state'];token=remote['subscriptionLease']['token']
    source=job['source'];parent=remote['reviewImport']['parentSummaryId']
    inp={'source':source,'parentSummaryId':parent,'reviewTitle':job['title']}
    if (root/'input.json').exists():
        prior=json.loads((root/'input.json').read_text())
        if prior['source']!=source or prior['parentSummaryId']!=parent:raise ValueError('Local source identity differs.')
    else:
        local.save_json(root/'input.json',inp);local.save_json(root/'state.json',remote)
    current=json.loads((root/'state.json').read_text());current['subscriptionLease']=remote['subscriptionLease'];current['reviewImport']=remote['reviewImport'];local.save_json(root/'state.json',current)
    local.save_json(root/'agent-job.json',{'id':job['id'],'token':token,'base':base})
    def send(state,status='running'):
        state['subscriptionLease']=remote['subscriptionLease'];state['reviewImport']=remote['reviewImport']
        r=requests.post(base+'/api/summary-lab/subscription-agent/'+job['id']+'/checkpoint',headers=headers,json={'token':token,'state':state,'status':status},timeout=60)
        r.raise_for_status()
    try:
        state=local.run(root,max_calls=24,on_checkpoint=send)
        receipt=json.loads((root/'status.json').read_text());usage=receipt['subscriptionUsage']
        state['subscriptionUsage']={'receivedCalls':receipt['receivedSteps'],'inputTokens':usage.get('input_tokens',0),'cachedInputTokens':usage.get('cached_input_tokens',0),'outputTokens':usage.get('output_tokens',0)}
        local.save_json(root/'state.json',state)
        send(state,'needs_review')
        local.save_json(root/'agent-finished.json',{'status':'needs_review','noteWithheld':not bool(state.get('sections',{}).get('investor_note'))})
    except Exception:
        # Never log provider text/source content. No retry or paid fallback.
        state=json.loads((root/'state.json').read_text())
        state['progress']='Subscription generation stopped on this Mac; saved responses require review. No paid fallback.'
        local.save_json(root/'state.json',state)
        try:send(state,'failed')
        except Exception:pass
        raise

def _poll_slot(base,headers,slot):
    lock=_locks[slot]
    if not lock.acquire(blocking=False):return
    def work():
        guard=None
        try:
            ROOT.mkdir(parents=True,exist_ok=True,mode=0o700)
            guard=(ROOT/('.agent.lock' if slot==0 else '.agent-slot-1.lock')).open('w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            identity=ROOT/('agent-identity.json' if slot==0 else 'agent-slot-1-identity.json')
            if not identity.exists():local.save_json(identity,{'id':str(uuid.uuid4())})
            agent_id=json.loads(identity.read_text())['id']
            # Reconcile only already-owned local work first, never reclaim another Mac's job.
            for path in ROOT.glob('*/agent-job.json'):
                if (path.parent/'agent-finished.json').exists() or (path.parent/'agent-stopped.json').exists():continue
                local_state=json.loads((path.parent/'state.json').read_text())
                if local_state.get('subscriptionLease',{}).get('agentId')!=agent_id:continue
                meta=json.loads(path.read_text())
                if meta['base']!=base:continue
                check=requests.get(base+'/api/summary-lab/'+meta['id'],headers=headers,timeout=30);check.raise_for_status();saved=check.json()
                if saved.get('status') in ('needs_review','failed','cancelled'):
                    local.save_json(path.parent/('agent-finished.json' if saved['status']=='needs_review' else 'agent-stopped.json'),{'status':saved['status'],'reconciled':True});return
                state=json.loads((path.parent/'state.json').read_text());inp=json.loads((path.parent/'input.json').read_text())
                state['subscriptionLease']={**saved['state']['subscriptionLease'],'token':meta['token']}
                job={'id':meta['id'],'state':state,'source':inp['source'],'title':inp['reviewTitle']}
                try:execute(job,base,headers)
                except Exception:
                    local.save_json(path.parent/'agent-stopped.json',{'status':'needs_attention'})
                    log.warning('Subscription job stopped; inspect saved receipts. No model retry or API fallback.')
                return
            r=requests.post(base+'/api/summary-lab/subscription-agent/claim',headers=headers,json={'agentId':agent_id},timeout=30);r.raise_for_status();job=r.json().get('job')
            if job:
                if (ROOT/job['id']/'agent-stopped.json').exists():
                    requests.post(base+'/api/summary-lab/subscription-agent/'+job['id']+'/checkpoint',headers=headers,json={'token':job['state']['subscriptionLease']['token'],'state':job['state'],'status':'failed'},timeout=30).raise_for_status();return
                try:execute(job,base,headers)
                except Exception:
                    root=ROOT/job['id'];root.mkdir(parents=True,exist_ok=True,mode=0o700)
                    local.save_json(root/'agent-stopped.json',{'status':'needs_attention'})
                    log.warning('Subscription job stopped; inspect saved receipts. No model retry or API fallback.')
        except Exception:log.warning('Subscription queue unavailable; no API fallback.')
        finally:
            if guard:guard.close()
            lock.release()
    threading.Thread(target=work,daemon=True,name='charlie-subscription-job-'+str(slot)).start()


def poll(base,headers):
    # Two independently leased jobs; local audio remains serial to protect Mac memory.
    for slot in range(2):_poll_slot(base,headers,slot)


if __name__=='__main__':
    if sys.argv[1:]!=['--execute']:raise SystemExit('This is the existing Mac agent subscription handler.')
    os.umask(0o077)
    from charlie_local_agent import _agent_headers
    payload=json.load(sys.stdin)
    execute(payload['job'],payload['base'],_agent_headers())
