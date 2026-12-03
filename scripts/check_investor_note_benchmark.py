#!/usr/bin/env python3
"""Source-bound regression probes, not a semantic correctness or acceptance certificate."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def check(note, inputs, rubric):
    source=inputs['source']
    if hashlib.sha256(source.encode()).hexdigest()!=rubric['sourceHash']:
        raise ValueError('Benchmark source changed; adjudicate the rubric again.')
    results=[]
    for case in rubric['cases']:
        start,end=case['sourceStart'],case['sourceEnd']
        if not isinstance(start,int) or not isinstance(end,int) or not 0<=start<end<=len(source):
            raise ValueError('Invalid benchmark source range.')
        if source[start:end]!=case['sourceText']:
            raise ValueError('Benchmark source anchor changed.')
        failures=[]
        for pattern in case.get('rejectPatterns',[]):
            if re.search(pattern,note,re.I|re.M):failures.append('Forbidden claim pattern: '+pattern)
        for alternatives in case.get('requiredPatternGroups',[]):
            if not alternatives or not any(re.search(p,note,re.I|re.M) for p in alternatives):
                failures.append('Required distinction not detected: '+str(alternatives))
        tested=bool(case.get('rejectPatterns') or case.get('requiredPatternGroups'))
        results.append({'id':case['id'],'probeStatus':'failed' if failures else 'passed' if tested else 'manual_review_required',
                        'failures':failures,'reviewResolution':case['reviewResolution']})
    return {'cases':results,'allProbesPass':all(c['probeStatus']=='passed' for c in results),
            'semanticReviewRequired':True,'investorAccepted':False,
            'noteHash':hashlib.sha256(note.encode()).hexdigest()}


def main():
    parser=argparse.ArgumentParser()
    for name in ('note','input','rubric','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    rubric=json.loads(args.rubric.read_text())
    if hashlib.sha256(args.input.read_bytes()).hexdigest()!=rubric['inputHash']:
        raise ValueError('Frozen input changed.')
    result=check(args.note.read_text(),json.loads(args.input.read_text()),rubric)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps({'allProbesPass':result['allProbesPass'],'cases':len(result['cases']),'semanticReviewRequired':True}))


if __name__=='__main__':main()
