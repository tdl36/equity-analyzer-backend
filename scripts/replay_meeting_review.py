"""Offline validation of immutable saved candidate responses; never calls a model.

Does not regenerate notes, certify quality, publish, or promote a default. Changed
review IDs are mapped explicitly when replaying old receipts under new validators.
"""
import argparse
import copy
import json
from pathlib import Path
import socket
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import direct_meeting_candidate as candidate
import meeting_review_contract as contract


def blocked(*args,**kwargs):
    raise RuntimeError('Offline replay forbids network/model calls.')


def replay(root):
    def load(name):return json.loads((root/name).read_text())
    def response(step):
        paths=list((root/'steps'/step/'calls').glob('*/receipt.json'))
        if len(paths)!=1:raise ValueError('Expected one immutable response for '+step)
        receipt=json.loads(paths[0].read_text());answer=paths[0].with_name('answer.txt').read_text()
        if receipt['status']!='received' or receipt['answerHash']!=candidate.subscription.sha(answer):
            raise ValueError('Missing or modified received response.')
        return candidate.parse_saved(answer)
    source=load('input.json')['source'];package=load('draft.json')
    before=copy.deepcopy(package)
    canonical=response('qa_record')
    locator_recoveries=sum(candidate.bind_locator(source,e['answer_anchor'])!=e['answer_anchor'] for e in canonical['qaEntries'] if e.get('answer_anchor'))
    frozen=contract.freeze(source,package)
    review=contract.review(source,package,frozen,response('audit'),candidate.bind_review_excerpt)
    result={'networkCalls':0,'modelCalls':0,'defaultChanged':False,'findingsValidated':len(review['findings']),
            'questionCount':len(package['qaEntries']),'assessmentPreserved':bool(package['sections']['meeting_assessment']),
            'locatorRecoveries':locator_recoveries,
            'normalizedEvidence':sum(f['sourceAnchors']!=f['proposedSourceAnchors'] for f in review['findings'])}
    if (root/'adjudication.json').exists():
        old=load('source-review.json')['findings']
        mapping={a['id']:b['id'] for a,b in zip(old,review['findings'])}
        if len(old)!=len(review['findings']):raise ValueError('Review inventory changed.')
        def mapped(raw):
            raw=copy.deepcopy(raw)
            for key in ('decisions','checks','patches','qa_additions','qa_uncertainty_additions','qa_evidence_updates'):
                for row in raw.get(key,[]):
                    row['findingId']=mapping[row['findingId']]
            return raw
        decisions=contract.adjudicate(source,review,mapped(response('adjudicate')),candidate.bind_review_excerpt)
        repair=mapped(response('repair'));contract.authorize(package,review,decisions,repair)
        repaired=candidate.apply_repairs(source,package,repair)
        # Reuse the saved final artifact, but prove prose is exactly the received repair.
        final=load('final.json')
        for key in final['sections']:
            if key!='private_review' and final['sections'][key]!=repaired['sections'][key]:raise ValueError('Final prose differs from saved repair.')
        if final['qaEntries']!=repaired['qaEntries']:raise ValueError('Q&A differs from saved repair.')
        verification=contract.verify(source,final,frozen,review,decisions,mapped(response('verify')),candidate.bind_review_excerpt)
        result.update({'settledRepeatFindings':len(verification['settledFindings']),
                       'remainingNewFindings':len(verification['newFindings']),
                       'missingCrossViewChecks':sum(x['status']!='consistent' for x in verification['crossViewChecks']),
                       'passed':contract.outcome(review,decisions,verification)['passed'],
                       'savedFinalProseReproduced':True})
    else:result.update({'passed':False,'status':'Saved audit now validates; adjudication/repair/verification responses do not exist.'})
    if before!=package:raise ValueError('Original package mutated.')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--workspace',type=Path,required=True)
    args=parser.parse_args()
    socket.socket=blocked;socket.create_connection=blocked
    candidate.subscription.CodexSubscription=blocked
    print(json.dumps(replay(args.workspace),indent=2))
