"""Private section review and paid-stage receipts. No provider or database access."""
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone

REVIEW = """
Keep all review instructions. Call out material errors, units, sign, currency, fiscal
period, missing qualifications, unsupported claims and publication restrictions.
If there are no findings at all, return exactly NO_FINDINGS. Otherwise give the
findings in plain text with the disputed claim, evidence and proposed correction.
Do not prefix a finding with NO_FINDINGS."""

HOLD = 'A previous paid stage has an uncertain outcome. No repeat was sent. Reconcile the provider receipt before continuing.'


class Uncertain(RuntimeError):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def once(state, save, stage, model, system, prompt, tokens, submit, blocked):
    """Only a persisted success can be reused. Never treat a transport failure as a parse error."""
    book = state.setdefault('sectionReceipts', {})
    signature = digest([model, system, prompt, tokens])
    prior = book.get(stage)
    if prior:
        if prior['signature'] != signature:
            raise Uncertain('Stage inputs changed. Saved work retained. No repeat was sent.')
        if prior['status'] != 'received':
            raise Uncertain(HOLD)
        return prior['text']
    entry = book[stage] = dict(signature=signature, status='submitted', model=model)
    save(state)
    try:
        text = submit()
    except blocked:
        # Meter refused before the SDK could submit.
        del book[stage]
        save(state)
        raise
    except Exception as exc:
        raise Uncertain(HOLD) from exc
    entry.update(status='received', text=text)
    save(state)
    return text


def exact_passage(passage, body):
    """Allow whitespace variation only. Do not extract a fragment of a number."""
    if not isinstance(passage, str) or not passage.strip():
        return None
    words = passage.split()
    if not any(c.isalpha() for c in passage) and len(words) < 2:
        return None
    pattern = r'\s+'.join(re.escape(w) for w in words)
    if words[0][0].isdigit():
        pattern = r'(?<![\d.,+\-−$€£¥₩])' + pattern
    if words[-1][-1].isdigit():
        pattern += r'(?!\d|[.,]\d|\s*%)'
    match = re.search(pattern, body)
    return match.group() if match else None


# Candidate mismatches only. Same number elsewhere cannot establish claim support.
_AMOUNT = re.compile(r'''(?ix)
    (?<![\w.])
    (?P<period>FY\s*\d{2,4}(?:\s*Q[1-4])?|Q[1-4](?:\s*(?:FY\s*)?\d{2,4})?\b)
    |(?<![\w.])(?P<sign>[-+−]?)\s*
    (?P<currency>USD|EUR|GBP|JPY|KRW|CNY|CAD|AUD|HKD|[$€£¥₩])?\s*
    (?P<number>\d+(?:,\d{3})*(?:\.\d+)?)
    \s*(?P<unit>%|percent(?:age\s+points?)?\b|bps?\b|basis\s+points?\b|
    trillion\b|billion\b|million\b|thousand\b|bn\b|mn\b|[kmb]\b|USD\b|EUR\b|GBP\b|JPY\b|KRW\b|원|억|조)?
''')
_ALIAS = {'percent':'%', 'basispoints':'bps', 'basispoint':'bps', 'bp':'bps',
          'bn':'billion','b':'billion','mn':'million','m':'million','k':'thousand',
          '€':'eur','£':'gbp','₩':'krw'}


def figures(text):
    found = {}
    for m in _AMOUNT.finditer(' '.join(unicodedata.normalize('NFKC',text).split())):
        if m['period']:
            key = re.sub(r'\s+', '', m['period']).lower()
        else:
            unit = re.sub(r'\s+', '', m['unit'] or '').lower()
            cur = (m['currency'] or '').lower()
            number = m['number'].replace(',', '')
            if not (unit or cur or m['sign']) and len(number)==1:
                continue
            key = (m['sign'].replace('−','-'), _ALIAS.get(cur,cur), number, _ALIAS.get(unit,unit))
        found.setdefault(key, m.group().strip())
    return found


def findings(state, evidence):
    refs = figures(evidence)
    groups = {}
    def add(section, label, detail):
        groups.setdefault(section, []).append(dict(label=label, detail=detail))
    for key, text in state['sections'].items():
        missing = [v for k,v in figures(text).items() if k not in refs]
        if missing:
            add(key,'Check figures against original evidence',', '.join(missing))
        for flag in state.get('editorialFlags',{}).get(key,[]):
            add(key,'Editorial check',flag)
    for part in state['parts'].values():
        for issue in part.get('issues',[]):
            add('source',part['id'],str(issue))
    for step, review in state['partChecks'].items():
        key, index = step.rsplit(':',1)
        if review.strip() != 'NO_FINDINGS':
            add(key,'Draft review · P'+str(int(index)+1),review)
    if state['finalReview'].strip() != 'NO_FINDINGS':
        add('overall','Final review',state['finalReview'])
    items = []
    for key, notes in groups.items():
        items.append(dict(id=digest([key,notes,state['sections'].get(key)])[:24],
                          section=key, notes=notes))
    state['integrity'] = dict(items=items, decisions=[])
    state['reviewStatus'] = 'needs_review' if items else 'ready_for_review'


def resolve(state, body):
    """One explicit investor disposition per finding group. Retain the generated version."""
    audit = state['integrity']
    item = next((x for x in audit['items'] if x['id']==body.get('id')),None)
    if not item or item.get('resolved'):
        raise ValueError('This review changed. Refresh before continuing.')
    reason = body.get('reason')
    if not isinstance(reason,str) or not 5 <= len(reason.strip()) <= 1500:
        raise ValueError('Record how you checked the evidence (5–1,500 characters).')
    key = item['section']
    decision = dict(id=item['id'],reason=reason.strip(),at=datetime.now(timezone.utc).isoformat())
    if 'changes' in body:
        changes = body['changes']
        if (not isinstance(changes,dict) or key not in ('source','overall')
                or body.get('version') != len(audit['decisions']) or 'text' in body):
            raise ValueError('Refresh the review before correcting multiple sections.')
        originals = {}
        for section, value in changes.items():
            if section not in state['sections'] or not isinstance(value,str) or not value.strip() or len(value)>150000:
                raise ValueError('Invalid section correction.')
            originals[section] = state['sections'][section]
        decision['originals'] = originals
        state['sections'].update(changes)
    if 'text' in body:
        text = body['text']
        if key not in state['sections'] or not isinstance(text,str) or not text.strip() or len(text)>150000:
            raise ValueError('Invalid section correction.')
        if any(key in d.get('originals',{}) for d in audit['decisions']) and body.get('version')!=len(audit['decisions']):
            raise ValueError('The section changed. Refresh the review before continuing.')
        if text != state['sections'][key]:
            decision['original'] = state['sections'][key]
            state['sections'][key] = text
    item['resolved'] = True
    audit['decisions'].append(decision)
    ready = all(x.get('resolved') for x in audit['items'])
    if ready:
        state.update(reviewStatus='ready_for_review',progress='Investor review recorded. Corrections have not been rechecked by a model.')
    return ready
