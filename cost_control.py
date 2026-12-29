"""Server-side admission and metering. No prompts or credentials stored."""
import json
import logging
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from functools import wraps

import llm_call_safety
import model_registry

_db = None
LOCK = 462184033
KEY = 'llm_monthly_budget_usd'


class Blocked(RuntimeError):
    pass


def configure(db):
    global _db
    _db = db


def parse_cap(value):
    if isinstance(value, bool):
        raise ValueError
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError from exc
    if not amount.is_finite() or not 0 <= amount <= 999999 or amount != amount.quantize(Decimal('.01')):
        raise ValueError
    return amount


def lock(cur):
    cur.execute('SELECT pg_advisory_xact_lock(%s)', (LOCK,))


def snapshot(cur):
    cur.execute('SELECT value FROM app_settings WHERE key=%s', (KEY,))
    row = cur.fetchone()
    cap = parse_cap(row['value'] if row else 0)
    cur.execute("""SELECT COALESCE(SUM(cost_usd),0) spent,
        COALESCE(SUM((detail->>'holdUsd')::numeric),0) held,
        COUNT(*) FILTER (WHERE detail ? 'holdUsd') holds
        FROM llm_usage WHERE created_at >= date_trunc('month',NOW())""")
    data = cur.fetchone()
    return cap, Decimal(str(data['spent'])), Decimal(str(data['held'])), data['holds']


def status():
    with _db() as (_, cur):
        cap, spent, held, holds = snapshot(cur)
    used = spent + held
    return dict(cap=float(cap), spent=float(spent), held=float(held), holds=holds,
                remaining=float(cap-used) if cap else None, capped=bool(cap),
                exceeded=bool(cap and used >= cap),
                pctUsed=round(float(100*used/cap), 1) if cap else None)


def estimate(model, payload, tokens):
    # Conservative planning allowance, not a provider token count. Cover framing
    # and a possible cache write. Do not serialize SDK objects or API options.
    if payload is None:
        return None
    if isinstance(payload, int):
        rates = model_registry.MODELS.get(model,{})
        if 'audioInput' not in rates:
            return None
        cost = ((payload+4096)*rates['audioInput']+tokens*rates['output'])/1e6
        return Decimal(str(cost)).quantize(Decimal('.0001'), rounding=ROUND_CEILING)
    n = len(json.dumps(payload, ensure_ascii=False, default=lambda _: '').encode()) + 4096
    cost = model_registry.estimate(model, dict(input_tokens=2*n, output_tokens=tokens))
    if cost is None:
        return None
    return Decimal(str(cost)).quantize(Decimal('.0001'), rounding=ROUND_CEILING)


def reserve(feature, provider, model, payload, tokens, step, attempt, experiment=None, lab_section=False):
    try:
        bound = estimate(model, payload, tokens)
        trace = None
        if feature == 'summary_lab' and experiment is not None:
            try:
                import lab_costs
                trace = lab_costs.trace(experiment, model, payload, lab_section)
            except Exception:
                trace = {'version': 0}
        with _db(commit=True) as (_, cur):
            lock(cur)
            cap, spent, held, _ = snapshot(cur)
            if cap and (bound is None or spent + held + bound > cap):
                raise Blocked('Monthly estimate exceeds available budget or pricing is unknown. No request sent.')
            meta = dict(outcome='pending', step=step, pricingStatus='pending',
                        holdUsd=float(bound) if bound is not None else float(cap))
            if experiment is not None:
                meta['experiment'] = str(experiment)
                if trace is not None:
                    meta["labTrace"] = trace
            cur.execute("""INSERT INTO llm_usage
                (feature,provider,model,cost_usd,attempt,detail)
                VALUES (%s,%s,%s,NULL,%s,%s) RETURNING id""",
                (feature[:60],provider,model[:60],attempt,json.dumps(meta)))
            return cur.fetchone()['id']
    except Blocked:
        raise
    except Exception as exc:
        raise Blocked('Cost tracking unavailable. No request sent.') from exc


def settle(rid, result, feature=None):
    usage = result.get('usage') or {}
    model = result['model']
    known = any(usage.get(k) for k in ('input_tokens','output_tokens','cache_read_input_tokens','cache_creation_input_tokens'))
    rejected = result.get('outcome') == 'rejected'
    cost = model_registry.estimate(model, usage) if known else None
    if cost is not None and result.get('audio'):
        rates = model_registry.MODELS[model]
        cost = (usage['input_tokens']*rates.get('audioInput',rates['input']) +
                usage['output_tokens']*rates['output'])/1e6
    meta = dict(llm_call_safety.metadata(result), usage=usage, modelRegistry=model_registry.REVISION,
                pricingStatus='estimated' if cost is not None else 'unknown')
    if feature == 'summary_lab' and cost is not None:
        # Compare identical context size at the same pricing tier. A write
        # premium can make this negative. Never change the actual receipt.
        try:
            base = model_registry.estimate(model, dict(usage, output_tokens=0))
            plain = sum(usage.get(k) or 0 for k in (
                'input_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens'))
            uncached = model_registry.estimate(model, dict(input_tokens=plain))
            meta.update(labInputUsd=base, labOutputUsd=round(cost-base, 6),
                        labCacheDelta=round(uncached-base, 6))
        except Exception:
            logging.warning('Optional Lab cost breakdown unavailable')
    if not known and not rejected and result.get('outcome')!='unpriced':
        meta['outcome'] = 'unknown'
    with _db(commit=True) as (_, cur):
        lock(cur)
        cur.execute("""UPDATE llm_usage SET model=%s,input_tokens=%s,output_tokens=%s,cost_usd=%s,
            detail=(CASE WHEN %s THEN detail-'holdUsd' ELSE detail END) || %s::jsonb
            WHERE id=%s AND detail->>'outcome'='pending'""",
            (model[:60],usage.get('input_tokens') or 0,usage.get('output_tokens') or 0,
             cost, cost is not None or rejected or result.get('outcome') == 'unpriced',json.dumps(meta),rid))


class Receipt(dict):
    """Only in-process callers can annotate an already metered result."""


@contextmanager
def charge(feature, provider, model, payload, tokens, step='generate', attempt=1, experiment=None, lab_section=False):
    # Standalone offline tools do not load the Flask database binding.
    if _db is None:
        yield lambda result: result
        return
    try:
        rid = reserve(feature, provider, model, payload, tokens, step, attempt, experiment, lab_section)
    except Blocked as exc:
        exc.metered = True
        raise
    finished = False

    def finish(result):
        nonlocal finished
        finished = True
        try:
            settle(rid, result, feature)
        except Exception:
            # The durable hold remains. Never repeat an ambiguous submission.
            logging.error('Pending provider receipt %s needs reconciliation', rid)
        data = Receipt(result)
        data.ledger_id = rid
        return data

    try:
        yield finish
    except Exception as exc:
        if not finished:
            finish(llm_call_safety.failure_receipt(provider, model, exc))
        exc.metered = True
        raise


def adapter(provider):
    def decorate(fn):
        @wraps(fn)
        def run(**kw):
            with charge('provider:'+provider, provider, kw['model'],
                        [kw.get('system'),kw['messages']],kw['max_tokens']) as finish:
                return finish(fn(**kw))
        return run
    return decorate


def _actual(response, model):
    return dict(provider='anthropic', requested_model=model,
                model=getattr(response,'model',None) or model,
                usage=model_registry.usage_dict(getattr(response,'usage',None)))


def create(feature, client, **kw):
    with charge(feature,'anthropic',kw['model'],[kw.get('system'),kw['messages']],kw['max_tokens']) as finish:
        response = client.messages.create(**kw)
        finish(_actual(response,kw['model']))
        return response


@contextmanager
def stream(feature, client, *, step='generate', attempt=1, experiment=None, lab_section=False, **kw):
    with charge(feature,'anthropic',kw['model'],[kw.get('system'),kw['messages']],
                kw['max_tokens'],step,attempt,experiment,lab_section) as finish:
        with client.messages.stream(**kw) as raw:
            class Stream:
                def __getattr__(self,name):
                    return getattr(raw,name)

                def __iter__(self):
                    return iter(raw)

                def get_final_message(self):
                    response = raw.get_final_message()
                    finish(_actual(response,kw['model']))
                    return response
            yield Stream()


def configured():
    return _db is not None


def image(submit, **kwargs):
    """Image prices aren't in the token registry. Never count these as free."""
    model = kwargs['model']
    provider = model_registry.MODELS.get(model, {}).get('provider','image')
    with charge('image_generation',provider,model,None,0) as finish:
        result = submit(**kwargs)
        finish(dict(model=model,provider=provider,usage={},outcome='unpriced'))
        return result


def audio(client, feature, content, prompt, config, size_mb, step):
    model = model_registry.role('audio')
    with charge(feature,'gemini',model, int(size_mb * 1024 * 1024),65536,step) as finish:
        response = client.models.generate_content(model=model,contents=[content,prompt],config=config)
        receipt = finish(dict(provider='gemini',requested_model=model,
                    model=getattr(response,'model_version',None) or model,
                    usage=llm_call_safety.gemini_usage(response),audio=True))
        return response, receipt


class ProxyUsage:
    """Read cumulative usage from split SSE lines. Never retain response content."""
    def __init__(self, data):
        self.requested = self.model = data['model']
        self.usage = {}
        self.buffer = b''
        self.complete = False
        self.rid = reserve('document_analysis', 'anthropic', self.model, data,
                           data['max_tokens'], 'browser', 1) if configured() else None

    def feed(self, chunk):
        lines = (self.buffer + chunk).split(b'\n')
        self.buffer = lines.pop()
        if len(self.buffer) > 1048576:
            self.buffer = b''
        for line in lines:
            if not line.startswith(b'data:'):
                continue
            try:
                event = json.loads(line[5:])
                kind = event.get('type')
                if kind == 'message_start':
                    msg = event['message']
                    self.model = msg.get('model') or self.requested
                    self.usage.update(msg.get('usage') or {})
                elif kind == 'message_delta':
                    self.usage.update(event.get('usage') or {})
                elif kind == 'message_stop':
                    self.complete = True
            except (ValueError, TypeError, KeyError, AttributeError):
                continue

    def close(self, status=None):
        if self.rid is None:
            return
        try:
            self.feed(b'\n')
            if self.complete and 'output_tokens' in self.usage:
                result = dict(provider='anthropic', model=self.model, requested_model=self.requested,
                              usage=model_registry.usage_dict(self.usage))
            else:
                error = RuntimeError()
                error.status_code = status
                result = llm_call_safety.failure_receipt('anthropic',self.requested,error)
            settle(self.rid,result)
        except Exception:
            logging.error('Pending stream receipt %s needs reconciliation', self.rid)
        self.rid = None
