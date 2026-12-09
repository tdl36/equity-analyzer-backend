#!/usr/bin/env python3
"""Run or publish an explicitly selected direct-source subscription comparison.

Private input.json: {source, title, parentSummaryId}. Never changes the default.
"""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from direct_meeting_candidate import Pilot, PROFILE, validate, apply_repairs, attach_uncertainties
from subscription_meeting import sha, save_json


def final_correct(root):
    """Explicit sixth-call correction of a completed failed candidate, never a loop.

    Leaves the completed parent untouched. The child cannot publish until an
    independent source review has supplied its final-audit.json.
    """
    import shutil
    pilot=Pilot(root)
    package=json.loads((root/'final.json').read_text())
    audit=json.loads((root/'final-audit.json').read_text())
    if not audit['issues']:raise ValueError('No recorded findings to correct.')
    prompt="""Correct only the attached final source-review findings with minimal exact patches.
Return {"patches":[{"target":"section key or qa:Q01:concise (or detailed/working/question/visibility)",
"before":"unique exact text","after":"source-faithful replacement","sourceAnchors":["exact original words"]}],
"qa_additions":[],"qa_uncertainty_additions":[{"id":"Q01","anchor":"exact source fragment","note":"unresolved basis"}]}.
Do not rewrite whole sections or add new interpretation. Preserve the complete Q&A
and separate Assessment. Check every edited word against the source; don't introduce
new specificity, lose a qualification, or spread a fix to an unrelated exchange.
Keep every uncertain fragment privately. Correct all affected answer variants.
No model calls, external facts or tools. Return literal JSON only.
"""+'\nORIGINAL:\n'+pilot.source+'\nOUTPUTS:\n'+json.dumps(package)+'\nFINDINGS:\n'+json.dumps(audit)
    repair=pilot.call('final_correction',prompt,18000)
    result=apply_repairs(pilot.source,package,repair)
    # Reassemble only our generated appendix from the preserved structured records.
    marker='\n\n## Exchange-linked source uncertainties\n\n'
    if marker in result['sections']['private_review']:
        result['sections']['private_review']=result['sections']['private_review'].rsplit(marker,1)[0]
    attach_uncertainties(result)
    target=root/'final-correction';target.mkdir(mode=0o700,exist_ok=True)
    for name in ('input.json','terminology.json'):shutil.copy2(root/name,target/name)
    save_json(target/'final.json',result);save_json(target/'repair.json',repair)
    save_json(target/'prior-audit.json',audit)
    receipts=[json.loads(p.read_text()) for p in (root/'steps').glob('*/calls/*/receipt.json')]
    summary={'profile':PROFILE,'status':'awaiting_independent_source_review','passed':False,
             'manualEdits':False,'defaultChanged':False,'paidApiCalls':0,'calls':len(receipts),
             'usage':{k:sum(r.get('usage',{}).get(k,0) for r in receipts) for k in ('input_tokens','cached_input_tokens','output_tokens')},
             'wallSeconds':round(max(r['startedAt']+r['seconds'] for r in receipts)-min(r['startedAt'] for r in receipts),1),
             'requiresBoundReview':True,'parentWorkspace':str(root),'correctionHash':sha(json.dumps(repair,sort_keys=True))}
    save_json(target/'result.json',summary)
    return summary


def publish(root):
    from scripts.run_subscription_meeting import connection
    from meeting_review_import import prepare
    inp=json.loads((root/'input.json').read_text())
    package=validate(inp['source'],json.loads((root/'final.json').read_text()))
    result=json.loads((root/'result.json').read_text());audit=json.loads((root/'final-audit.json').read_text())
    if result.get('parentWorkspace') and audit.get('reviewedOutputHash')!=sha(json.dumps(package,sort_keys=True)):
        raise ValueError('Final correction requires independent review bound to these exact outputs.')
    terminology=json.loads((root/'terminology.json').read_text())['review']
    review_message=('Targeted independent source review found no remaining material defects in the recorded corrections. Complete Q&A structure was checked. No further automated full-package audit was run after the final correction. This is not investor approval.' if audit.get('reviewMethod')=='independent_assistant_source_comparison' and result['passed'] else 'No material issues reported by the independent model audit. This is not proof of factual truth.' if result['passed'] else 'Candidate did not pass the independent model audit; inspect findings before use.')
    package['sections']['private_review']+='\n\n## Comparison candidate review\nNot the production default. No investor approval. Unedited model output; bounded automatic corrections only.\n'+review_message
    package['sections']['private_review']+='\n'+'\n'.join('- '+i['severity']+': '+i['detail'] for i in audit['issues'])
    package['sections']['private_review']+='\n\n## Terminology review\nContextual only; not verified against audio.\n'+'\n'.join('- '+x['original']+' → '+x['replacement'] for x in terminology['corrections'])
    package['sections']['private_review']+='\n'+'\n'.join('- Unresolved: '+x for x in terminology['unresolved'])
    review={'passed':result['passed'],'allQuestionsCovered':audit['allQuestionsCovered'],
            'materialIssues':sum(x['severity']=='material' for x in audit['issues']),
            'editorialIssues':sum(x['severity']=='editorial' for x in audit['issues'])}
    usage=result['usage'];body={**package,'candidateProfile':PROFILE,'candidateReview':review,'title':inp['title']+' — Direct-source candidate','sourceHash':sha(inp['source']),
          'subscriptionUsage':{'receivedCalls':result['calls'],'inputTokens':usage['input_tokens'],'cachedInputTokens':usage['cached_input_tokens'],'outputTokens':usage['output_tokens']}}
    sid,jid,expected=prepare(inp['parentSummaryId'],inp['source'],body)
    session,base=connection()
    response=session.get(base+'/api/summaries',timeout=90);response.raise_for_status()
    original=next(x for x in response.json() if x['id']==inp['parentSummaryId'])
    if original['rawNotes']!=inp['source']:raise ValueError('Original changed; do not publish.')
    save_json(root/'original-before-publication.json',original)
    check=session.get(base+'/api/summary-lab/consolidated/'+sid,timeout=60)
    if check.status_code==404:
        intent=root/'publication-intent.json'
        if intent.exists():raise RuntimeError('Publication outcome needs reconciliation; do not duplicate.')
        save_json(intent,{'summaryId':sid,'payloadHash':sha(json.dumps(body,sort_keys=True))})
        response=session.post(base+'/api/summary-lab/review-import/'+inp['parentSummaryId'],json=body,timeout=90);response.raise_for_status()
        check=session.get(base+'/api/summary-lab/consolidated/'+sid,timeout=60)
    check.raise_for_status();row=check.json()['experiment']
    if row['state']!=expected:raise ValueError('Published candidate differs from local package.')
    response=session.get(base+'/api/summaries',timeout=90);response.raise_for_status()
    current=next(x for x in response.json() if x['id']==inp['parentSummaryId'])
    if current!=original:raise ValueError('Original changed during publication.')
    receipt={'summaryId':sid,'jobId':jid,'originalUnchanged':True,'defaultChanged':False,'paidApiCalls':0,
             'url':'https://charlie-deployment.tonydlee.workers.dev/?reviewSummary='+sid+'#view=summary'}
    save_json(root/'publication.json',receipt);return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['run','publish','final-correct']);parser.add_argument('--workspace',type=Path,required=True);args=parser.parse_args()
    root=args.workspace.resolve();repo=Path(__file__).resolve().parents[1]
    if root==repo or repo in root.parents:raise ValueError('Private sources belong outside repository.')
    if args.action=='run':
        start=time.monotonic();result=Pilot(root).run();result['invocationSeconds']=round(time.monotonic()-start,1)
        receipts=[json.loads(p.read_text()) for p in (root/'steps').glob('*/calls/*/receipt.json')]
        result['wallSeconds']=round(max(r['startedAt']+r['seconds'] for r in receipts)-min(r['startedAt'] for r in receipts),1)
        save_json(root/'result.json',result)
    elif args.action=='final-correct':result=final_correct(root)
    else:result=publish(root)
    print(json.dumps(result,indent=2))
