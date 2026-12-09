"""Opt-in direct-source comparison. No scheduler, production default, or paid adapter.

Reuse legacy writing instructions with the existing subscription receipt journal.
Full-source drafts, one independent audit, at most one repair and verification.
"""
import ast
import copy
import fcntl
import json
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor

import consolidated_notes as c
import meeting_notes
import meeting_terminology as terminology
import shareable_notes
import subscription_meeting as subscription
import summary_comparison as legacy
from investor_meeting_note import EDITORIAL_CONTRACT

PROFILE = 'direct-source-candidate-v1'
REQUIRED = {'investor_note','quick_take','meeting_notes','meeting_assessment','followup_questions','private_review'}
QA_FIELDS = ('id','question','concise','detailed','working','question_anchor','answer_anchor','visibility')


def assessment_instruction():
    # Read the legacy constant without importing the Flask application or workers.
    tree=ast.parse(Path(__file__).with_name('app_v3.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ASSESSMENT_INSTRUCTION' for t in n.targets))
    return node.value.left.value.replace('- **Credibility of key claims:** Rate on the 1-5 scale below and name what drives the rating.\n','')


def rules():
    return legacy.RULES + shareable_notes.RULES + '''
Use full original evidence directly; do not summarize another model's summary.
No broker/sell-side names in shareable notes. Preserve financial scope, tense and attribution.
An unanswered question is not a negative answer; do not convert absence into confirmation.
Keep each claim, qualification and nonanswer with its actual topic and exchange.
Private/off-record/closing investor speculation belongs only in private_review/private Q&A.
Separate the management reply from investor-side views. Do not adopt the latter as management.
Return the requested JSON; values use Markdown, no HTML. Section-specific presentation
rules below override generic formatting, but never source fidelity. No tools or external facts.
'''



def parse_saved(raw):
    """Recover only a literal case replacement in an anchor; never execute model code."""
    try:return c.parse(raw)
    except ValueError:
        literal = r'"(?:[^"\\]|\\.)*"'
        pattern = r'("(?:question|answer)_anchor"\s*:\s*)(' + literal + r')\.replace\((' + literal + r'),\s*(' + literal + r')\)'
        def replace(match):
            original, before, after = (json.loads(match.group(i)) for i in (2,3,4))
            if not before or before.lower()!=after.lower():
                raise ValueError('Only literal case corrections in anchors can be recovered.')
            return match.group(1)+json.dumps(original.replace(before,after))
        recovered,count=re.subn(pattern,replace,raw)
        if not count:raise
        return c.parse(recovered)


def bind_exact(source, anchor):
    """Restore original case only; never rewrite words, punctuation or numbers."""
    if not isinstance(anchor,str) or len(anchor)<8:raise ValueError('Missing evidence anchor.')
    if anchor in source:return anchor
    matches=list(re.finditer(re.escape(anchor),source,re.IGNORECASE))
    if len(matches)!=1:raise ValueError('Evidence anchor has no unique case-only source match.')
    return source[matches[0].start():matches[0].end()]


def bind_package(source, package):
    value=copy.deepcopy(package)
    for entry in value.get('qaEntries',[]):
        for key in ('question','concise','detailed','working'):
            if isinstance(entry.get(key),str):entry[key]=re.sub(r'^[QA]:\s*','',entry[key]).strip()
        entry['question_anchor']=bind_exact(source,entry.get('question_anchor'))
        if entry.get('answer_anchor')=='':
            if not all(len(entry.get(k,'').split())<=15 and re.search(r'not captured|no (?:substantive |clear )?(?:answer|response|position)',entry.get(k,''),re.I) for k in ('concise','detailed','working')):
                raise ValueError('An answer claim needs source evidence.')
            entry['answerMissing']=True
        else:entry['answer_anchor']=bind_exact(source,entry.get('answer_anchor'))
    return value


def validate(source, package):
    sections=package.get('sections');entries=package.get('qaEntries')
    if not isinstance(sections,dict) or set(sections)!=REQUIRED:
        raise ValueError('All six distinct narrative/review sections are required.')
    if any(not isinstance(v,str) or not v.strip() or len(v)>100000 for v in sections.values()):
        raise ValueError('Invalid narrative output; no truncation.')
    if not isinstance(entries,list) or not entries:raise ValueError('Complete Q&A missing.')
    ids=set()
    for entry in entries:
        if any(not isinstance(entry.get(k),str) or (not entry[k].strip() and not (k=='answer_anchor' and entry.get('answerMissing') is True)) for k in QA_FIELDS):
            raise ValueError('Incomplete Q&A entry.')
        if entry['id'] in ids:raise ValueError('Duplicate Q&A ID.')
        ids.add(entry['id'])
        if entry['visibility'] not in ('public','private'):raise ValueError('Q&A visibility required.')
        for key in ('question_anchor','answer_anchor'):
            if key=='answer_anchor' and entry.get('answerMissing') is True and entry[key]=='':continue
            if len(entry[key])<8 or entry[key] not in source:raise ValueError('Q&A evidence anchor does not match original.')
    return package


def audit_result(source, result):
    if not isinstance(result,dict) or not isinstance(result.get('issues'),list) or type(result.get('allQuestionsCovered')) is not bool:
        raise ValueError('Incomplete independent review.')
    for issue in result['issues']:
        if not isinstance(issue,dict) or issue.get('severity') not in ('material','editorial') or not isinstance(issue.get('detail'),str):
            raise ValueError('Invalid review issue.')
        anchors=issue.get('sourceAnchors')
        if isinstance(anchors,list):
            anchors=[bind_exact(source,a) for a in anchors];issue['sourceAnchors']=anchors
        if not isinstance(anchors,list) or not anchors or any(not isinstance(a,str) or len(a)<8 or a not in source for a in anchors):
            raise ValueError('Review finding lacks original evidence.')
    return result


def apply_repairs(source, package, repair):
    result=copy.deepcopy(package)
    if not isinstance(repair,dict) or not isinstance(repair.get('patches'),list) or not isinstance(repair.get('qa_additions'),list):raise ValueError('Invalid repair format.')
    for patch in repair['patches']:
        anchors=[bind_exact(source,a) for a in patch.get('sourceAnchors',[])]
        if not anchors or any(not isinstance(a,str) or len(a)<8 or a not in source for a in anchors):raise ValueError('Repair has no exact source support.')
        target=patch.get('target','');before=patch.get('before');after=patch.get('after')
        if not isinstance(before,str) or not before or not isinstance(after,str):raise ValueError('Invalid exact edit.')
        if target.startswith('qa:'):
            _,ident,key=target.split(':')
            if key not in ('question','concise','detailed','working','visibility'):raise ValueError('Cannot replace original evidence anchors.')
            obj=next(x for x in result['qaEntries'] if x['id']==ident)
        else:
            key=target;obj=result['sections']
            if key not in REQUIRED:raise ValueError('Unknown section.')
        if obj[key].count(before)!=1:raise ValueError('Edit location is not unique; original draft retained.')
        obj[key]=obj[key].replace(before,after,1)
    result['qaEntries'].extend(bind_package(source,{'qaEntries':repair['qa_additions']})['qaEntries'])
    validate(source,result)
    result['qaEntries'].sort(key=lambda x:source.index(x['question_anchor']))
    return result


class Pilot:
    def __init__(self, root):
        self.root=Path(root);self.input=json.loads((self.root/'input.json').read_text())
        self.source=self.input['source']
        if not self.source.strip() or len(self.source)>c.SOURCE_MAX_CHARS:raise ValueError('Unsupported source; never truncate.')
        self.recipe=subscription.sha(rules()+assessment_instruction()+meeting_notes.INSTRUCTION+EDITORIAL_CONTRACT+Path(__file__).read_text()+Path(terminology.__file__).read_text())
        identity={'profile':PROFILE,'sourceHash':subscription.sha(self.source),'recipeHash':self.recipe,'title':self.input['title'],'parentSummaryId':self.input['parentSummaryId']}
        p=self.root/'identity.json'
        if p.exists() and json.loads(p.read_text())!=identity:raise ValueError('Frozen pilot inputs/recipe changed.')
        subscription.save_json(p,identity)

    def call(self, step, prompt, tokens=16000):
        root=self.root/'steps'/step;root.mkdir(parents=True,exist_ok=True,mode=0o700)
        system=rules();expected=subscription.sha(system+'\n\n'+prompt)
        receipts=list((root/'calls').glob('*/receipt.json'))
        if receipts:
            r=json.loads(receipts[0].read_text());folder=receipts[0].parent
            if r.get('promptHash')!=expected:raise ValueError('Frozen request changed.')
            if r['status']!='received':raise RuntimeError('Uncertain prior subscription call; reconcile, never retry.')
            raw=(folder/'answer.txt').read_text()
            if subscription.sha(raw)!=r['answerHash']:raise ValueError('Saved response changed.')
            return parse_saved(raw)
        if len(list((self.root/'steps').glob('*/calls/*/receipt.json')))>=6:raise RuntimeError('Six-call pilot cap reached; no paid fallback.')
        state={'progress':step};adapter=subscription.CodexSubscription(root,state,lambda value:None,max_calls=1)
        try:return parse_saved(adapter(system,prompt,tokens))
        except ValueError:
            # A received malformed answer is parsed offline, never submitted again.
            receipts=list((root/'calls').glob('*/receipt.json'))
            if len(receipts)!=1:raise
            r=json.loads(receipts[0].read_text());raw=(receipts[0].parent/'answer.txt').read_text()
            if r.get('status')!='received' or r.get('answerHash')!=subscription.sha(raw):raise
            return parse_saved(raw)

    def run(self):
        with (self.root/'run.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            t=self.root/'terminology.json'
            if t.exists():
                saved=json.loads(t.read_text())
                if saved['sourceHash']!=subscription.sha(self.source):raise ValueError('Terminology belongs to another source.')
                review=terminology.validate(self.source,saved['review'])
            else:
                review=terminology.validate(self.source,self.call('terminology',terminology.PROMPT+'\nORIGINAL:\n'+self.source,6000))
                subscription.save_json(t,{'sourceHash':subscription.sha(self.source),'review':review})
            context=terminology.context({'terminologyReview':review})
            evidence='\nMEETING TITLE (not proof of identity): '+self.input['title']+'\nORIGINAL SOURCE:\n'+self.source+context
            narrative='''Draft directly from the full original. Return {"sections":{...}} with exactly these keys:
investor_note, quick_take, meeting_notes, followup_questions, meeting_assessment, private_review.
Investor note: '''+EDITORIAL_CONTRACT.split('PRIVATE REFERENCES:')[0]+'''
Quick take: '''+legacy.SECTIONS['brief']+'''
Meeting notes: '''+meeting_notes.INSTRUCTION+'''
Keep working notes distinctly shorthand. Aim for roughly 1000–1500 words for a long meeting;
complete Q&A is separately available, so avoid duplicating every exchange or caveat.
Followup questions: '''+legacy.SECTIONS['questions']+'''
Meeting assessment: '''+assessment_instruction()+'''
No numerical credibility scores, unsupported motives or investor speculation.
Private review: uncertain terminology/attribution, source problems and private comments.
Do not mix process diagnostics into shareable prose. No approved thesis or estimates are
supplied: do not invent them or personal views. End investor note with actual unresolved debates.
'''+evidence
            qa='''Draft the complete Q&A directly from the full original. '''+legacy.SECTIONS['qa']+'''
Return {"qaEntries":[{"id":"Q01","question":"...","concise":"short answer retaining the point and decisive qualification",
"detailed":"complete substantive answer, examples, numbers, qualifications and nonanswers",
"working":"raw human shorthand answer with full substance",
"question_anchor":"exact contiguous original words >=8 chars",
"answer_anchor":"exact contiguous original words >=8 chars",
"visibility":"public or private","visibilityReason":"brief reason"}]}.
Preserve every substantive exchange including re-asked questions and closing exchanges.
Keep source order. Do not invent an answer or move a later answer into another exchange.
Private investor speculation/after-meeting dialogue must be retained with private visibility.
No fabricated question count, speakers or numerical precision. Anchors must be from the
unaltered original, never the contextual terminology reading. Do not use ellipses in anchors.
'''+evidence
            with ThreadPoolExecutor(max_workers=2) as pool:
                n=pool.submit(self.call,'narratives',narrative,24000)
                q=pool.submit(self.call,'qa',qa,24000)
                package=validate(self.source,bind_package(self.source,{'sections':n.result()['sections'],'qaEntries':q.result()['qaEntries']}))
            subscription.save_json(self.root/'draft.json',package)
            instruction='''Independently compare every output against the entire ORIGINAL, not another model's summary.
Check every source question (including re-asks and closing questions), full three-answer coverage,
units/periods/business scope, tense, negation, uncertain identities, question premises versus answers,
private discussion separation, broker names and shareable-note language. Meeting Assessment must
remain a candid communication assessment, distinct from investment synthesis. Do not demand
all Q&A detail in the selected Investor Note; it belongs in detailed Q&A. Evaluate natural shorthand
Meeting Notes, selective quotes and repeated boilerplate. No rewriting or broad style preferences.
Return {"allQuestionsCovered":true/false,"issues":[{"severity":"material or editorial",
"detail":"specific evidenced defect and location","sourceAnchors":["exact original passage"]}]}.
For unsupported generated claims, quote the original exchange that limits or contradicts the claim.
Each issue requires exact source anchors. Do not invent an issue to fill a quota.
'''
            audit=audit_result(self.source,self.call('audit',instruction+evidence+'\nOUTPUTS:\n'+json.dumps(package),10000))
            subscription.save_json(self.root/'audit.json',audit)
            if audit['issues'] or not audit['allQuestionsCovered']:
                repair=self.call('repair','''Correct only the attached evidenced findings with minimal exact edits.
Return {"patches":[{"target":"section key or qa:Q01:concise (or detailed/working/question/visibility)",
"before":"unique exact text in that output","after":"replacement preserving all unaffected substance",
"sourceAnchors":["exact original passage"]}],"qa_additions":[complete missing entries in the same QA schema]}.
Never delete an exchange, replace its anchors, rewrite whole sections, remove useful headings,
or drop financial labels, comparisons and qualifications to shorten prose. Add genuinely missing
exchanges with unused IDs and exact original anchors. Fix factual issues before cosmetic ones.
'''+evidence+'\nOUTPUTS:\n'+json.dumps(package)+'\nFINDINGS:\n'+json.dumps(audit),18000)
                subscription.save_json(self.root/'repair.json',repair)
                package=apply_repairs(self.source,package,repair)
                audit=audit_result(self.source,self.call('verify',instruction+evidence+'\nOUTPUTS:\n'+json.dumps(package),10000))
            subscription.save_json(self.root/'final.json',package)
            subscription.save_json(self.root/'final-audit.json',audit)
            receipts=[json.loads(p.read_text()) for p in (self.root/'steps').glob('*/calls/*/receipt.json')]
            summary={'profile':PROFILE,'status':'candidate_review','passed':audit['allQuestionsCovered'] and not any(x['severity']=='material' for x in audit['issues']),
                     'manualEdits':False,'defaultChanged':False,'paidApiCalls':0,'calls':len(receipts),
                     'usage':{k:sum(x.get('usage',{}).get(k,0) for x in receipts) for k in ('input_tokens','cached_input_tokens','output_tokens')},
                     'elapsedModelSeconds':sum(x.get('seconds',0) for x in receipts)}
            subscription.save_json(self.root/'result.json',summary)
            return summary
