"""Private, local subscription adapter for the existing controlled meeting workflow.

No provider SDK, credential forwarding, billed fallback, scheduling or legacy mutation.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

CLI = '/opt/homebrew/bin/codex'
IMPLEMENTATION = ('subscription_meeting.py', 'controlled_meeting.py', 'consolidated_notes.py',
                  'meeting_quality.py', 'investor_meeting_note.py', 'investor_note_claims.py', 'meeting_revision.py', 'meeting_checks.py', 'meeting_editorial.py', 'meeting_terminology.py', 'meeting_notes.py')

class BeforeSubmission(RuntimeError):
    pass


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        os.chmod(tmp, 0o600)
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def clean_environment():
    env = {k:v for k,v in os.environ.items()
           if k in {'HOME','PATH','TMPDIR','USER','LOGNAME','LANG','LC_ALL','SHELL'}}
    # launchd omits Homebrew; the installed Codex entry point needs its Node runtime.
    # Do not inherit provider credentials or alternate Codex configuration to fix this.
    env['PATH'] = str(Path(CLI).parent) + os.pathsep + env.get('PATH', os.defpath)
    return env


def implementation_hash():
    root = Path(__file__).parent
    return sha(''.join(sha((root/name).read_text()) for name in IMPLEMENTATION))


def usage_events(path):
    usage = {}; completed = False
    if path.exists():
        for line in path.read_text().splitlines():
            try: event = json.loads(line)
            except ValueError: continue
            if event.get('type') == 'turn.completed':
                completed = True
                for key, value in (event.get('usage') or {}).items():
                    if type(value) is int: usage[key] = usage.get(key,0) + value
    return completed, usage


class CodexSubscription:
    def __init__(self, workspace, state, save, max_calls=20, process=subprocess.run):
        self.root, self.state, self.save = Path(workspace), state, save
        self.max_calls, self.process = max_calls, process
        (self.root/'calls').mkdir(exist_ok=True, mode=0o700)

    def reconcile(self):
        """Recover received disk output only; never repeat an attempted submission."""
        import consolidated_notes as c
        for path in (self.root/'calls').glob('*/receipt.json'):
            receipt = json.loads(path.read_text()); folder = path.parent
            completed, usage = usage_events(folder/'events.jsonl')
            if receipt['status'] == 'submitted' and completed and (folder/'answer.txt').exists():
                raw = (folder/'answer.txt').read_text(); c.parse(raw)
                receipt.update(status='received', usage=usage, recovered=True, answerHash=sha(raw))
                save_json(path, receipt)
            call = self.state.get('calls',{}).get(receipt['step'])
            if receipt['status'] == 'received' and call and call.get('status') == 'submitted':
                raw = (folder/'answer.txt').read_text()
                if sha(raw) != receipt['answerHash']: raise ValueError('Received subscription output changed.')
                c.parse(raw)
                call.update(status='received', raw=raw)
                self.save(self.state)

    def __call__(self, system, prompt, tokens):
        import consolidated_notes as c
        step = self.state['progress']; folder = self.root/'calls'/sha(step)
        prompt_text = system+'\n\n'+prompt
        if len(prompt_text) > 600000:
            raise BeforeSubmission('Prompt exceeds the local context safety limit; source was not truncated.')
        if folder.exists():
            raise RuntimeError('This subscription step was already attempted. Reconcile saved output; no resubmission.')
        if len(list((self.root/'calls').glob('*/receipt.json'))) >= self.max_calls:
            raise BeforeSubmission('Subscription call allowance for this pilot reached; no API fallback.')
        env = clean_environment()
        auth = self.process([CLI,'login','status'],env=env,capture_output=True,text=True,timeout=30)
        if auth.returncode or (auth.stdout+auth.stderr).strip() != 'Logged in using ChatGPT':
            raise BeforeSubmission('ChatGPT sign-in required on this Mac. No API-key fallback.')
        folder.mkdir(mode=0o700)
        (folder/'prompt.txt').write_text(prompt_text); os.chmod(folder/'prompt.txt',0o600)
        receipt = {'step':step,'status':'submitted','provider':'codex_subscription',
                   'promptHash':sha(prompt_text),'requestedOutputTokens':tokens,
                   'model':'Codex default (user configuration disabled)', 'startedAt':time.time(),
                   'billing':'ChatGPT subscription allowance','apiFallback':False}
        save_json(folder/'receipt.json',receipt)
        cmd=[CLI,'exec','--ignore-user-config','--ignore-rules','--ephemeral','--skip-git-repo-check',
             '--sandbox','read-only','-C',str(folder),'-c','forced_login_method="chatgpt"',
             '-c','model_provider="openai"','-c','web_search="disabled"','-c','approval_policy="never"']
        for feature in ('shell_tool','unified_exec','apps','browser_use','computer_use','unbounded_connection_retries'):
            cmd += ['--disable',feature]
        cmd += ['--json','--output-last-message',str(folder/'answer.txt'),'-']
        # No credentials except the CLI's own existing local ChatGPT sign-in.
        try:
            with (folder/'events.jsonl').open('w') as events, (folder/'stderr.log').open('w') as errors:
                result = self.process(cmd,input=prompt_text,text=True,env=env,stdout=events,stderr=errors,timeout=1200)
            complete, usage = usage_events(folder/'events.jsonl')
            if result.returncode or not complete or not (folder/'answer.txt').exists():
                raise RuntimeError('Subscription generation did not complete. Saved attempt requires review; no retry or API fallback.')
            raw = (folder/'answer.txt').read_text()
            # Receipt precedes workflow parsing so malformed output is still retained.
            receipt.update(status='received',usage=usage,answerHash=sha(raw),seconds=round(time.time()-receipt['startedAt'],2))
            save_json(folder/'receipt.json',receipt)
            c.parse(raw)
            return raw
        except Exception:
            # Preserve submitted/received receipt as-is; failure never authorizes another call.
            raise


def run(workspace, max_calls=20, on_checkpoint=None):
    import fcntl
    import controlled_meeting as workflow
    root = Path(workspace).resolve()
    if (root/'state.json').exists() and json.loads((root/'state.json').read_text()).get('generationMode')=='simple-draft-v1':
        return run_simple(root,on_checkpoint)
    with (root/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inp = json.loads((root/'input.json').read_text())
        identity = {'sourceHash':sha(inp['source']), 'parentSummaryId':inp['parentSummaryId'],
                    'implementationHash':implementation_hash()}
        path = root/'state.json'
        state = json.loads(path.read_text()) if path.exists() else workflow.initial_state(identity['sourceHash'])
        if state.get('subscriptionIdentity',identity) != identity:
            raise ValueError('Source or workflow implementation changed; existing run is frozen.')
        state['subscriptionIdentity'] = identity
        state['generationProvider'] = 'codex_subscription'
        def save(value):
            save_json(path,value)
            save_json(root/'status.json',{'status':'running','step':value.get('progress'),
                       'receivedSteps':sum(x.get('status')=='received' for x in value.get('calls',{}).values()),
                       'paidApiCalls':0})
            if on_checkpoint: on_checkpoint(value)
        adapter = CodexSubscription(root,state,save,max_calls)
        adapter.reconcile()
        try:
            workflow.generate(inp['source'],state,adapter,save)
        except BeforeSubmission as exc:
            # Workflow journals intent before ask(). These known preflight failures ran no model.
            step=state.get('progress');call=state.get('calls',{}).get(step)
            if call and call.get('status')=='submitted' and not (root/'calls'/sha(step)).exists():
                del state['calls'][step]
            save_json(path,state)
            save_json(root/'status.json',{'status':'waiting','step':step,'reason':str(exc),'paidApiCalls':0})
            raise
        except Exception as exc:
            save_json(path,state)
            save_json(root/'status.json',{'status':'needs_attention','step':state.get('progress'),
                       'reason':str(exc),'paidApiCalls':0})
            raise
        receipts=[json.loads(p.read_text()) for p in (root/'calls').glob('*/receipt.json')]
        save_json(root/'status.json',{'status':'generated' if state.get('sections',{}).get('investor_note') else 'withheld','reviewStatus':state.get('reviewStatus'),
                  'step':state.get('progress'),'receivedSteps':len(receipts),'paidApiCalls':0,
                  'subscriptionUsage':{k:sum(r.get('usage',{}).get(k,0) for r in receipts)
                                       for k in ('input_tokens','cached_input_tokens','output_tokens')}})
        return state


def package(workspace):
    import meeting_review_import as importer
    root=Path(workspace);inp=json.loads((root/'input.json').read_text());state=json.loads((root/'state.json').read_text())
    if not state.get('investorComplete') or not state.get('sections',{}).get('investor_note'):
        raise ValueError('Investor Note is withheld or incomplete. Partial work is saved locally; no misleading completed import.')
    sections={k:state['sections'][k] for k in importer.REQUIRED}
    issues=state.get('issues',[])
    sections['private_review'] += '\n\n### Subscription generation review\n\nGenerated locally with Codex using ChatGPT subscription access. No manual prose edits or model API fallback. Investor acceptance is still required.'
    if issues:sections['private_review']+='\n\n'+ '\n'.join('- '+str(x) for x in issues)
    if state['sections'].get('corrections_log'):
        sections['private_review']+='\n\n### Generation corrections record\n\n'+state['sections']['corrections_log']
    anchors={e['id']:e for e in state['inventory']['exchanges']}
    entries=[]
    for row in state['qaEntries']:
        entries.append({**row,**{k:anchors[row['id']][k] for k in ('question_anchor','answer_anchor')}})
    body={'title':inp['reviewTitle'],'sourceHash':sha(inp['source']),'sections':sections,'qaEntries':entries}
    importer.prepare(inp['parentSummaryId'],inp['source'],body)
    save_json(root/'package.json',body)
    return body


def run_simple(root, on_checkpoint=None):
    """Use the same receipt runner and agent lease; no new worker or fallback."""
    import direct_meeting_candidate as candidate
    import meeting_draft
    root=Path(root);state=json.loads((root/'state.json').read_text());inp=json.loads((root/'input.json').read_text())
    folder=root/'simple-draft';folder.mkdir(exist_ok=True,mode=0o700)
    request={'source':inp['source'],'parentSummaryId':inp['parentSummaryId'],
             'title':inp.get('reviewTitle',inp.get('title','Meeting')),'generationMode':meeting_draft.MODE}
    if (folder/'input.json').exists():
        if json.loads((folder/'input.json').read_text())!=request:raise ValueError('Frozen draft input changed.')
    else:save_json(folder/'input.json',request)
    def save_package(package):
        state.update(sections=copy.deepcopy(package['sections']),qaEntries=copy.deepcopy(package['qaEntries']),
                     draftReview=package['draftReview'],qualityGate=package['draftReview'],reviewStatus='needs_review',
                     supportingComplete=package['draftReview']['complete'],investorComplete=bool(package['sections'].get('investor_note')))
        state['issues']=list(package['draftReview']['issues'])
        state['completedSections']=list(state['sections'])
        state['inventory']={'exchanges':copy.deepcopy(package['qaEntries']),'facts':[],'broker_names':[]}
        for key,field in [('qa_detailed','detailed'),('qa_concise','concise'),('qa_working','working')]:
            state['sections'][key]='\n\n'.join('**Q:** '+e['question']+'\n\n**A:** '+e.get(field,'') for e in package['qaEntries'] if e.get(field) and e.get('visibility')!='private')
        private=[e for e in package['qaEntries'] if e.get('visibility')=='private']
        if private:state['sections']['private_review']=state['sections'].get('private_review','')+'\n\n## Private exchanges\n'+'\n\n'.join(e['question']+'\n'+e['detailed'] for e in private)
        state['sections']['private_review']=state['sections'].get('private_review','')+'\n\n## Review issues\n'+'\n'.join('- '+x for x in state['issues'])
        terminology_file=folder/'terminology.json'
        if terminology_file.exists():
            terminology=json.loads(terminology_file.read_text()).get('review',{})
            lines=['Contextual terminology review. Original transcript and recording remain unchanged. These are reading-context corrections, not verification against audio.']
            lines += ['- '+item['original']+' → '+item['replacement'] for item in terminology.get('corrections',[])]
            lines += ['- Unresolved: '+item for item in terminology.get('unresolved',[])]
            state['sections']['corrections_log']='\n\n'.join(lines)
        state['progress']='Draft saved for review.' if package['draftReview']['complete'] else 'Available sections saved; remaining views are not yet available.'
        state['completedSections']=list(state['sections'])
        save_json(root/'state.json',state)
        if on_checkpoint:on_checkpoint(state)
    def before_call(step):
        state['progress']={'terminology':'Checking terminology against the original.','qa_record':'Preparing the complete Q&A.','narratives':'Writing the meeting note versions.'}[step]
        save_json(root/'state.json',state)
        if on_checkpoint:on_checkpoint(state)
    pilot=candidate.Pilot(folder);pilot.on_checkpoint=save_package;pilot.before_call=before_call
    try:pilot.run()
    except Exception:
        state['progress']='Generation stopped. Available sections and received responses are preserved; no paid fallback.'
        save_json(root/'state.json',state);raise
    receipts=[json.loads(p.read_text()) for p in (folder/'steps').glob('*/calls/*/receipt.json')]
    save_json(root/'status.json',{'status':'generated' if state.get('investorComplete') else 'partial','reviewStatus':'needs_review','receivedSteps':len(receipts),'paidApiCalls':0,
              'subscriptionUsage':{k:sum(r.get('usage',{}).get(k,0) for r in receipts) for k in ('input_tokens','cached_input_tokens','output_tokens')}})
    return state
