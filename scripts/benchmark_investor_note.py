#!/usr/bin/env python3
"""Explicit private full-recipe evaluation; no production writes or automatic resubmission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import investor_meeting_note as note
import investor_note_claims
import model_registry
from scripts.benchmark_meeting_models import save


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--model',required=True,choices=['claude-sonnet-5-5','claude-opus-4-6'])
    p.add_argument('--budget',type=float,default=4)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--claims-from',type=Path,help='Reuse a matching received controlled-claim state for writer-only comparison; not investor approval')
    args=p.parse_args()
    if args.budget<=0:raise ValueError('Budget must be positive')
    inp=json.loads(args.input.read_text());source=inp['source'];context=inp['context']
    if len(source)+len(json.dumps(context))>250000:raise ValueError('Source too large; never truncated')
    reusable=None
    checkpoint_bytes=args.claims_from.read_bytes() if args.claims_from else None
    if args.claims_from:
        reusable=investor_note_claims.reusable_claim_calls(json.loads(checkpoint_bytes),source,context,note)
    identity={'inputHash':hashlib.sha256(args.input.read_bytes()).hexdigest(),'model':args.model,
              'recipe':note.RECIPE,'options':model_registry.request_options(args.model),
              'implementationHash':hashlib.sha256(Path(note.__file__).read_bytes()+Path(investor_note_claims.__file__).read_bytes()).hexdigest(),
              'claimsCheckpointHash':hashlib.sha256(checkpoint_bytes).hexdigest() if checkpoint_bytes is not None else None}
    print(json.dumps({'model':args.model,'recipe':note.RECIPE,'maximumEstimatedSpend':args.budget,'execute':args.execute}),flush=True)
    if not args.execute:return
    args.output.mkdir(parents=True,exist_ok=True);os.chmod(args.output,0o700)
    statefile=args.output/'state.json'
    if statefile.exists():
        state=json.loads(statefile.read_text())
        if state.get('benchmarkIdentity')!=identity:raise ValueError('Frozen benchmark inputs changed; no calls submitted')
    else:
        state={'generationRecipe':note.RECIPE,'investorContext':context,'benchmarkIdentity':identity,
               'parentPreviewId':'preserved-original-companions','sections':{}}
        if reusable is not None:
            state.update(calls=reusable,reusedClaimCheckpoint=str(args.claims_from))
        save(statefile,state)
    import requests,anthropic
    from charlie_local_agent import CHARLIE_API,_agent_headers
    response=requests.get(CHARLIE_API+'/api/agent/provider-credentials/anthropic',headers=_agent_headers(),timeout=30)
    response.raise_for_status()
    client=anthropic.Anthropic(api_key=response.json()['key'],max_retries=0,timeout=600)
    def ask(system,prompt,tokens):
        index=len(state.get('calls',{}));path=args.output/f'call-{index}.json'
        if path.exists():raise ValueError('Call already attempted; no automatic resubmission')
        receipts=[json.loads(f.read_text()) for f in args.output.glob('call-*.json')]
        if any(r.get('status')!='received' or r.get('costUsd') is None for r in receipts):raise ValueError('Unknown prior billing; stop')
        reserve=model_registry.estimate(args.model,{'input_tokens':len((system+prompt).encode()),'output_tokens':tokens})
        spent=sum(r['costUsd'] for r in receipts)
        if reserve is None or spent+reserve>args.budget:raise ValueError('Conservative call reservation exceeds budget; no submission')
        receipt={'stage':state.get('progress'),'status':'submitted','requestedModel':args.model,'startedAt':time.time(),
                 'promptHash':hashlib.sha256((system+prompt).encode()).hexdigest(),'reservationUsd':reserve}
        with path.open('x') as f:json.dump(receipt,f)
        os.chmod(path,0o600)
        try:
            with client.messages.stream(model=args.model,system=system,messages=[{'role':'user','content':prompt}],max_tokens=tokens,**identity['options']) as stream:
                result=stream.get_final_message()
            receipt.update(status='received',effectiveModel=result.model,seconds=round(time.time()-receipt['startedAt'],2),
                usage=model_registry.usage_dict(result.usage),stopReason=result.stop_reason,
                raw=''.join(b.text for b in result.content if b.type=='text'))
            receipt['costUsd']=model_registry.estimate(result.model,receipt['usage']);save(path,receipt)
        except Exception as e:
            receipt.update(status='unknown',errorType=type(e).__name__,costUsd=None);save(path,receipt);raise
        print(receipt['stage'],result.stop_reason,receipt['costUsd'],receipt['seconds'],flush=True)
        if result.stop_reason!='end_turn' or not receipt['raw'].strip():raise ValueError('Incomplete received response; no resubmission')
        return receipt['raw']
    note.generate(source,state,ask,lambda v:save(statefile,v))
    (args.output/'note.md').write_text(state['sections']['investor_note'])
    receipts=[json.loads(f.read_text()) for f in args.output.glob('call-*.json')]
    result={'model':args.model,'calls':len(receipts),'costUsd':round(sum(r['costUsd'] for r in receipts),6),
        'seconds':round(sum(r['seconds'] for r in receipts),2),'words':len(state['sections']['investor_note'].split()),
        'issues':state['issues'],'qualityGate':state.get('qualityGate'),'reviewStatus':state['reviewStatus']}
    save(args.output/'evaluation.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
