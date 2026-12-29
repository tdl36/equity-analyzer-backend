"""Single-submission policy and provider-neutral billing receipts. No provider calls."""
import hashlib
import json
import model_registry

UNKNOWN_OUTCOME = ('Model request stopped; its billing outcome may be unknown. '
                   'No automatic retry or model substitution was made. Review this run before submitting again.')


def failure_receipt(provider, model, error):
    status = getattr(error, 'status_code', None) or getattr(error, 'code', None)
    # A rejection can be recorded without pretending an interrupted request was free.
    rejected = status in (400, 401, 403, 404, 422, 429)
    return {'_already_metered': getattr(error,'metered',False), 'provider': provider, 'model': model, 'requested_model': model,
            'usage': {}, 'usage_unknown': True,
            'outcome': 'rejected' if rejected else 'unknown',
            'error_type': type(error).__name__, 'http_status': status if isinstance(status,int) else None}


def metadata(result):
    requested = result.get('requested_model') or result.get('model', '')
    opts = model_registry.MODELS.get(requested, {}).get('request', {})
    return {'requestedModel': requested, 'effectiveModel': result.get('model', ''),
            'requestOptionsHash': hashlib.sha256(json.dumps(opts,sort_keys=True).encode()).hexdigest()[:16],
            'outcome': result.get('outcome', 'received'),
            'errorType': result.get('error_type'), 'httpStatus': result.get('http_status')}


def gemini_usage(response):
    meta = getattr(response, 'usage_metadata', None)
    return {'input_tokens': getattr(meta, 'prompt_token_count', 0) or 0,
            'output_tokens': (getattr(meta, 'candidates_token_count', 0) or 0) +
                             (getattr(meta, 'thoughts_token_count', 0) or 0),
            'cache_read_input_tokens': getattr(meta, 'cached_content_token_count', 0) or 0}
