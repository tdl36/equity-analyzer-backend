"""Read-only Summary Lab analysis. Job-local fingerprints never leave the ledger."""
import hashlib
import json
from collections import defaultdict
from decimal import Decimal


def stage(label):
    label = (label or '').lower()
    if label == 'check':
        return 'Check'
    for prefix, name in (
        ('check:', 'Source check'), ('generate', 'Generate'),
        ('reading and checking', 'Source review'), ('repairing', 'Repair'),
        ('reconciling', 'Reconcile'), ('drafting', 'Draft'),
        ('revising', 'Revision'), ('checking consistency', 'Final review'),
        ('checking ', 'Check'), ('revision ', 'Revision')):
        if label.startswith(prefix):
            return name
    return 'Other'


def trace(job, model, payload, section):
    """Measure exactly repeated system and explicitly marked user prefixes.
    No new cache directives. Scope hashes to one experiment and requested model.
    """
    system, messages = payload
    def fingerprint(parts):
        data = json.dumps([str(job), model, parts], ensure_ascii=False,
                          sort_keys=True, separators=(',', ':')).encode()
        return hashlib.sha256(data).hexdigest()
    info = dict(version=1, section=section)
    if system:
        info['system'] = fingerprint(system)
    if len(messages) == 1 and messages[0].get('role') == 'user':
        blocks = messages[0].get('content')
        if isinstance(blocks, list) and blocks and isinstance(blocks[0], dict) and blocks[0].get('cache_control'):
            info['prefix'] = fingerprint([system, blocks[0]])
    info['request'] = fingerprint(payload)
    return info


def totals():
    return dict(cacheDelta=Decimal(0), split=0, inputCost=Decimal(0), outputCost=Decimal(0),
                checks=Decimal(0), generation=Decimal(0), other=Decimal(0), calls=0, cost=Decimal(0), unresolved=0, inputs=0, outputs=0,
                reads=0, writes=0, repeats=0, near=0, systems=0, marked=0,
                measured=0, identical=0, failed=0, failureCost=Decimal(0))


def add(t, r, repeated):
    name = stage(r['step'])
    group = 'other' if name == 'Other' else ('checks' if name in ('Source check','Check','Final review') else 'generation')
    t[group] += r['cost_usd'] or 0
    if r['input_cost'] is not None and r['output_cost'] is not None:
        t['split'] += 1
        t['cacheDelta'] += r['delta'] or 0
        t['inputCost'] += r['input_cost']
        t['outputCost'] += r['output_cost']
    t['calls'] += 1
    t['cost'] += r['cost_usd'] or 0
    t['unresolved'] += int(r['unresolved'])
    for key in ('inputs','outputs','reads','writes'):
        t[key] += int(r[key] or 0)
    if r['outcome'] in ('rejected','unknown','error','failed'):
        t['failed'] += 1
        t['failureCost'] += r['cost_usd'] or 0
    info = r['trace'] or {}
    t['measured'] += int(info.get('version') == 1)
    t['marked'] += int(bool(info.get('prefix')))
    t['systems'] += int('system' in repeated)
    t['identical'] += int('request' in repeated)
    if 'prefix' in repeated:
        t['repeats'] += 1
        t['near'] += int(repeated['prefix'] <= 300)


def public(t):
    return {k:float(v) if isinstance(v,Decimal) else v for k,v in t.items()}


def report(cur, days):
    cur.execute("""SELECT detail->>'experiment' AS job, created_at, model,
        detail->>'step' AS step, detail->>'outcome' AS outcome, detail->'labTrace' AS trace,
        (detail->>'labCacheDelta')::numeric AS delta,
        (detail->>'labInputUsd')::numeric AS input_cost,
        (detail->>'labOutputUsd')::numeric AS output_cost,
        cost_usd, input_tokens AS inputs, output_tokens AS outputs,
        detail->'usage'->>'cache_read_input_tokens' AS reads,
        detail->'usage'->>'cache_creation_input_tokens' AS writes,
        (cost_usd IS NULL OR coalesce(detail->>'outcome','') IN ('unknown','pending')
        OR coalesce(detail->>'pricingStatus','')='unknown') AS unresolved
        FROM llm_usage WHERE feature='summary_lab'
        AND created_at > now() - %s * interval '1 day' ORDER BY created_at,id""", (days,))
    jobs, groups, seen = {}, defaultdict(totals), {}
    overall, unlinked = totals(), totals()
    for r in cur.fetchall():
        job, model, when = r['job'], r['model'], r['created_at']
        info = r['trace'] or {}
        repeated = {}
        if job:
            for field in ('request','system','prefix'):
                if info.get(field):
                    key = job, model, field, info[field]
                    if key in seen:
                        repeated[field] = (when-seen[key]).total_seconds()
                    seen[key] = when
            if job not in jobs:
                jobs[job] = dict(totals(), id=job, section=True, status='Unlinked')
            target = jobs[job]
            target['last'] = when.isoformat()
            target['section'] &= info.get('section') is True and info.get('version') == 1
        else:
            target = unlinked
        for bucket in (overall, target, groups[stage(r['step']),model]):
            add(bucket, r, repeated)

    cohort = totals()
    count = ready = reviewed = 0
    not_ready_cost = Decimal(0)
    cur.execute("SELECT to_regclass('summary_lab_experiments') AS lab")
    if cur.fetchone()['lab'] and jobs:
        cur.execute("""SELECT id,status,created_at > now() - %s * interval '1 day' AS started,
            state->>'reviewStatus' AS review, state ? 'integrity' AS checked,
            jsonb_array_length(state->'integrity'->'decisions') AS decisions
            FROM summary_lab_experiments WHERE id=ANY(%s)""", (days,list(jobs)))
        for row in cur.fetchall():
            j = jobs[row['id']]
            j['status'] = row['status']
            if not (row['started'] and j['section']):
                continue
            count += 1
            for key in cohort:
                cohort[key] += j[key]
            if row['status']=='complete' and row['checked'] and row['review']=='ready_for_review':
                ready += 1
                reviewed += int(bool(row['decisions']))
                j['status'] = 'Ready after review' if row['decisions'] else 'Checks clear'
            else:
                not_ready_cost += j['cost']
    per = float(cohort['cost']/ready) if ready and not cohort['unresolved'] else None
    return dict(total=public(overall), unlinked=public(unlinked),
                cohort=dict(public(cohort), jobs=count, notReadyCost=float(not_ready_cost), ready=ready, reviewed=reviewed, perReady=per),
                stages=[dict(public(t), stage=k, model=m) for (k,m),t in
                        sorted(groups.items(),key=lambda x:-x[1]['cost'])],
                jobs=[public(t) for t in sorted(jobs.values(),key=lambda x:(x['cost'],x['last']),reverse=True)[:25]])
