#!/usr/bin/env python3
"""Explicit, single-submission model comparison. Private manifest/results only.

Never submits the same task again, never writes production research, never emails.
Run first without --execute to inspect a conservative token-cost reservation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import model_registry
import llm_call_safety


def save(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False));os.chmod(temporary,0o600)
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--budget',type=float,default=20)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    tasks=json.loads(args.manifest.read_text())['tasks']
    if len({t['id'] for t in tasks})!=len(tasks):raise ValueError('Duplicate task identity')
    reserve=0
    for t in tasks:
        if not t['id'].replace('-','').replace('_','').isalnum():raise ValueError('Invalid identity')
        # UTF-8 bytes upper-bound text tokens; token limit includes thinking.
        estimate=model_registry.estimate(t['model'],{'input_tokens':len((t['system']+t['prompt']).encode()),'output_tokens':t['max_tokens']})
        if estimate is None:raise ValueError('Unpriced candidate')
        reserve+=estimate
    print(json.dumps({'tasks':len(tasks),'conservative_reservation_usd':round(reserve,3),'budget':args.budget}),flush=True)
    if reserve>args.budget:raise ValueError('Reservation exceeds benchmark budget; no submissions')
    if not args.execute:return
    import requests,anthropic
    from charlie_local_agent import CHARLIE_API,_agent_headers
    response=requests.get(CHARLIE_API+'/api/agent/provider-credentials/anthropic',headers=_agent_headers(),timeout=30)
    response.raise_for_status();key=response.json()['key']
    args.output.mkdir(parents=True,exist_ok=True);os.chmod(args.output,0o700)
    client=anthropic.Anthropic(api_key=key,max_retries=0,timeout=600)
    for t in tasks:
        path=args.output/(t['id']+'.json')
        fingerprint=hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest()
        if path.exists():
            old=json.loads(path.read_text())
            if old.get('fingerprint')!=fingerprint:raise ValueError('Changed task with existing identity')
            print(t['id'],'already attempted; never resubmitted',flush=True);continue
        receipt={'id':t['id'],'fingerprint':fingerprint,'status':'submitted','requestedModel':t['model'],
                 'requestOptions':model_registry.request_options(t['model']), 'modelRegistry':model_registry.REVISION,
                 'startedAt':time.time(),'sourceHash':t.get('source_hash')}
        # Exclusive file creation persists submission intent before any provider call.
        with path.open('x') as f:json.dump(receipt,f)
        os.chmod(path,0o600)
        try:
            with client.messages.stream(model=t['model'],system=t['system'],messages=[{'role':'user','content':t['prompt']}],max_tokens=t['max_tokens'],**receipt['requestOptions']) as stream:
                result=stream.get_final_message()
            receipt.update(status='received',seconds=round(time.time()-receipt['startedAt'],2),
                effectiveModel=result.model,usage=model_registry.usage_dict(result.usage),stopReason=result.stop_reason,
                raw=''.join(b.text for b in result.content if b.type=='text'))
            receipt['costUsd']=model_registry.estimate(result.model,receipt['usage']);save(path,receipt)
            print(t['id'],result.stop_reason,receipt['costUsd'],receipt['seconds'],flush=True)
        except Exception as exc:
            receipt.update(status='unknown',errorType=type(exc).__name__,costUsd=None)
            save(path,receipt);print(t['id'],'stopped',type(exc).__name__,'no resubmission',flush=True)
    receipts=[json.loads(p.read_text()) for p in args.output.glob('*.json') if p.name!='totals.json']
    totals={'received':sum(r.get('status')=='received' for r in receipts),
            'unknown':sum(r.get('status')!='received' for r in receipts),
            'knownCostUsd':round(sum(r.get('costUsd') or 0 for r in receipts),6)}
    save(args.output/'totals.json',totals);print(totals,flush=True)

if __name__=='__main__':main()
