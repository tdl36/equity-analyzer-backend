"""Read-only ledger comparisons. Never load prompts, outputs or credentials."""
from collections import defaultdict
from decimal import Decimal

MIN_NOTES = 3


def _period(row):
    return dict(cost=float(row['cost']), calls=row['calls'], unresolved=row['unresolved'])


def spending(cur, days, models):
    """Two adjacent rolling windows. Missing history is not a zero-cost baseline."""
    cur.execute("""
        WITH usage_rows AS (
            SELECT created_at > now() - %s * interval '1 day' AS recent,
                   feature, provider, cost_usd,
                   cost_usd IS NULL OR model IS NULL OR NOT (model = ANY(%s))
                   OR coalesce(detail->>'outcome','') IN ('pending','unknown')
                   OR coalesce(detail->>'pricingStatus','') IN ('unknown','pending') AS uncertain
            FROM llm_usage
            WHERE created_at > now() - %s * interval '1 day' AND created_at <= now()
        )
        SELECT recent, category, count(*) AS calls, coalesce(sum(cost_usd),0) AS cost,
               count(*) FILTER (WHERE uncertain) AS unresolved
        FROM usage_rows CROSS JOIN (VALUES ('all'),('claude'),('lab')) AS groups(category)
        WHERE category='all' OR (category='claude' AND provider='anthropic')
           OR (category='lab' AND feature='summary_lab')
        GROUP BY recent,category
    """, (days, list(models), 2*days))
    data = {(r['category'], r['recent']): _period(r) for r in cur.fetchall()}
    result = {}
    for key in ('all', 'claude', 'lab'):
        current, previous = (data.get((key, recent)) for recent in (True, False))
        delta = None
        if current and previous and not (current['unresolved'] or previous['unresolved']):
            delta = round(current['cost'] - previous['cost'], 6)
        result[key] = dict(current=current, previous=previous, delta=delta)
    return result


def compare(rows):
    """Reweight past unit costs by the current mix of comparable ready notes."""
    history = defaultdict(list)
    current = []
    ready = prior = excluded = 0
    for row in rows:
        if row['recent']:
            ready += 1
        else:
            prior += 1
        try:
            chars, parts = int(row['chars']), int(row['parts'])
            if min(chars, parts) <= 0 or not row['resolved']:
                raise ValueError
        except (ValueError, TypeError):
            excluded += int(row['recent'])
            continue
        key = (row['version'], row['output_mode'], row['language'], row['documents'],
               row['profile'], row['models'], parts)
        if row['recent']:
            current.append((key, chars, row['cost']))
        else:
            history[key].append((chars, row['cost']))
    actual = expected = Decimal(0)
    used = set()
    matched = 0
    for key, chars, cost in current:
        past = [(i, value) for i, (size, value) in enumerate(history.get(key, ()))
                if 8*chars <= 10*size <= 12*chars]
        if len(past) >= MIN_NOTES:
            actual += cost
            expected += sum(value for _, value in past) / len(past)
            matched += 1
            used.update((key, i) for i, _ in past)
    show = matched >= MIN_NOTES and expected > 0
    return dict(ready=ready, prior=prior, excluded=excluded, matched=matched,
                baseline=len(used), minimum=MIN_NOTES,
                actual=float(actual) if show else None, expected=float(expected) if show else None,
                difference=round(float(expected-actual), 6) if show else None)


def lab(cur, days, models):
    # Group jobs by start, then include their entire recorded lifetime through now.
    # Refuse cross-window leakage from a job's own later revisions.
    cur.execute("SELECT to_regclass('summary_lab_experiments') AS lab")
    if not cur.fetchone()['lab']:
        return compare([])
    cur.execute("""
        WITH receipts AS (
            SELECT detail->>'experiment' AS job, sum(cost_usd) AS cost, max(created_at) AS last_call,
                   string_agg(DISTINCT model, ',' ORDER BY model) AS models,
                   bool_and(cost_usd IS NOT NULL AND model IS NOT NULL AND model=ANY(%s)
                     AND coalesce(detail->>'outcome','') NOT IN ('unknown','pending')
                     AND coalesce(detail->>'pricingStatus','')='estimated'
                     AND coalesce(detail->'labTrace' @> '{"version":1,"section":true}',false)) AS resolved
            FROM llm_usage
            WHERE feature='summary_lab' AND created_at <= now()
              AND created_at > now() - %s * interval '1 day'
            GROUP BY detail->>'experiment'
        )
        SELECT e.created_at > now() - %s * interval '1 day' AS recent,
               e.version, e.output_mode, e.state->>'qaLanguage' AS language,
               e.state ? 'sourceParts' AS documents, e.state->>'workflowProfile' AS profile,
               e.state->>'sourceCharacters' AS chars, e.state->>'totalParts' AS parts,
               r.models, r.cost, r.resolved AND
               (e.created_at > now() - %s * interval '1 day'
                OR r.last_call <= now() - %s * interval '1 day') AS resolved
        FROM summary_lab_experiments e LEFT JOIN receipts r ON r.job=e.id
        WHERE e.created_at > now() - %s * interval '1 day' AND e.created_at <= now()
          AND e.status='complete' AND e.state ? 'integrity'
          AND e.state->>'reviewStatus'='ready_for_review'
          AND e.state ? 'totalParts'
    """, (list(models), days+90, days, days, days, days+90))
    return compare(cur.fetchall())
