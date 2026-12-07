#!/usr/bin/env python3
"""Explicit local pilot: prepare -> run -> publish. No API model generation."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import subscription_meeting as local


def connection():
    import requests
    from charlie_local_agent import CHARLIE_API, _agent_headers
    session=requests.Session();session.headers.update(_agent_headers())
    return session,CHARLIE_API


def prepare(root, summary_id, title):
    session,base=connection()
    response=session.get(base+'/api/summaries',timeout=90);response.raise_for_status()
    parent=next((x for x in response.json() if x['id']==summary_id),None)
    if not parent or not parent.get('rawNotes','').strip():raise ValueError('Saved meeting original unavailable.')
    root.mkdir(parents=True,exist_ok=False,mode=0o700)
    local.save_json(root/'original-before.json',parent)
    local.save_json(root/'input.json',{'parentSummaryId':summary_id,'source':parent['rawNotes'],
                      'reviewTitle':title or parent['title']+' — Subscription pilot'})
    local.save_json(root/'status.json',{'status':'prepared','paidApiCalls':0})
    print(json.dumps({'status':'prepared','sourceCharacters':len(parent['rawNotes']),'parentSummaryId':summary_id}))


def publish(root):
    import meeting_review_import as importer
    inp=json.loads((root/'input.json').read_text());body=local.package(root)
    status=json.loads((root/'status.json').read_text())
    usage=status.get('subscriptionUsage',{})
    body['subscriptionUsage']={'receivedCalls':status['receivedSteps'],
        'inputTokens':usage.get('input_tokens',0),'cachedInputTokens':usage.get('cached_input_tokens',0),
        'outputTokens':usage.get('output_tokens',0)}
    local.save_json(root/'package.json',body)
    sid,jid,expected=importer.prepare(inp['parentSummaryId'],inp['source'],body)
    session,base=connection()
    check=session.get(base+'/api/summary-lab/consolidated/'+sid,timeout=60)
    intent=root/'publication-intent.json'
    if check.status_code==404:
        if intent.exists():raise RuntimeError('Earlier import outcome needs reconciliation; no automatic resubmission.')
        local.save_json(intent,{'summaryId':sid,'packageHash':local.sha(json.dumps(body,sort_keys=True))})
        response=session.post(base+'/api/summary-lab/review-import/'+inp['parentSummaryId'],json=body,timeout=90)
        response.raise_for_status()
        check=session.get(base+'/api/summary-lab/consolidated/'+sid,timeout=60)
    check.raise_for_status();row=check.json()['experiment']
    if row['id']!=jid or row['state']!=expected:raise ValueError('Published state differs from the prepared review.')
    response=session.get(base+'/api/summaries',timeout=90);response.raise_for_status()
    original=next(x for x in response.json() if x['id']==inp['parentSummaryId'])
    if original!=json.loads((root/'original-before.json').read_text()):
        raise ValueError('Original changed since preparation; review before claiming preservation.')
    result={'summaryId':sid,'experimentId':jid,'status':'saved_for_review','originalUnchanged':True,
            'paidApiCalls':0,'url':'https://charlie-deployment.tonydlee.workers.dev/?reviewSummary='+sid+'#view=summary'}
    local.save_json(root/'publication.json',result);print(json.dumps(result,indent=2))


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','publish','status'])
    p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--summary-id');p.add_argument('--title');p.add_argument('--max-calls',type=int,default=20)
    args=p.parse_args();root=args.workspace.resolve();repo=Path(__file__).resolve().parents[1]
    if root==repo or repo in root.parents:raise ValueError('Keep private meeting work outside the repository.')
    if not 1<=args.max_calls<=24:raise ValueError('Choose a bounded pilot allowance of 1–24 new stages.')
    if args.action=='prepare':
        if not args.summary_id:p.error('prepare requires --summary-id')
        prepare(root,args.summary_id,args.title)
    elif args.action=='run':
        local.run(root,args.max_calls);status=json.loads((root/'status.json').read_text());print(json.dumps(status,indent=2))
        if status['status']!='generated':raise SystemExit(2)
    elif args.action=='publish':publish(root)
    else:print((root/'status.json').read_text())

if __name__=='__main__':main()
