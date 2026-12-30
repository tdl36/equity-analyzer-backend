"""Extract bullet-tagged digest points from episode content via Haiku."""
import json
import uuid

import app_v3
from media_trackers.prompts import EXTRACTION_PROMPT

MAX_EPISODES_PER_BATCH = 10


def _call_haiku(content: str) -> dict:
    """Call Claude Haiku with the extraction prompt. Returns parsed JSON."""
    raw = app_v3.call_llm(
        messages=[{'role': 'user', 'content': content}],
        system=EXTRACTION_PROMPT,
        tier='fast',
        max_tokens=2000,
    )
    if isinstance(raw, dict) and raw.get('stop_reason') in ('max_tokens','length'):
        raise ValueError('Incomplete digest')
    return _parse_json(raw)


def _parse_json(raw) -> dict:
    # call_llm returns {text, usage, provider, model} — extract the text.
    if isinstance(raw, dict):
        if 'points' in raw:
            return raw  # already-parsed result
        raw = raw.get('text') or raw.get('content') or ''
    if not isinstance(raw, str):
        raw = str(raw)
    # Strip markdown code fence if Haiku wrapped the JSON.
    stripped = raw.strip()
    if stripped.startswith('```'):
        # Remove opening fence (```json or ```)
        first_nl = stripped.find('\n')
        if first_nl > 0:
            stripped = stripped[first_nl + 1:]
        # Remove closing fence
        if stripped.endswith('```'):
            stripped = stripped[:-3].rstrip()
    return json.loads(stripped)


def _points(result):
    points = result.get('points') if isinstance(result, dict) else None
    if not isinstance(points, list):
        raise ValueError('Missing points')
    for point in points:
        if not isinstance(point, dict) or not isinstance(point.get('text'), str) or not point['text'].strip():
            raise ValueError('Invalid digest text')
        for key in ('tickers', 'sector_tags', 'theme_tags'):
            tags = point.get(key, [])
            if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
                raise ValueError('Invalid digest tags')
    return points


def _finish(episode_id, claim, status, message=None):
    with app_v3.get_db(commit=True) as (_, cur):
        cur.execute("""UPDATE media_episodes
                        SET status=%s,error_message=%s,work_id=NULL,claimed_at=NULL
                        WHERE id=%s AND work_id=%s AND status IN ('digest_busy','gate_busy')""",
                    (status, message, episode_id, claim))


def extract_from_episode(episode_id: str) -> None:
    claim = str(uuid.uuid4())
    with app_v3.get_db(commit=True) as (_, cur):
        cur.execute("""UPDATE media_episodes SET status='digest_busy',work_id=%s,
                       claimed_at=now(),error_message=NULL
                       WHERE id=%s AND status='extracting' RETURNING *""",(claim,episode_id))
        ep = cur.fetchone()
    if not ep:
        return
    content = ep['transcript'] or ep['show_notes']
    if not content:
        _finish(episode_id,claim,'skipped','no content')
        return
    try:
        points = _points(_call_haiku(content))
        with app_v3.get_db(commit=True) as (_, cur):
            cur.execute("""UPDATE media_episodes SET status='gate_busy',claimed_at=now()
                           WHERE id=%s AND work_id=%s AND status='digest_busy' RETURNING id""",
                        (episode_id,claim))
            if not cur.fetchone():
                return
            for i, point in enumerate(points):
                cur.execute("""INSERT INTO media_digest_points
                    (id,episode_id,point_order,text,tickers,sector_tags,theme_tags)
                    VALUES (%s,%s,%s,%s,%s,%s,%s)""", (
                    str(uuid.uuid4()), episode_id, i, point['text'],
                    point.get('tickers',[]),point.get('sector_tags',[]),point.get('theme_tags',[])))
    except Exception:
        _finish(episode_id,claim,'review','Digest incomplete or uncertain. Inspect before retry.')
        return
    if points:
        try:
            from media_trackers.material import gate_and_alert_for_episode
            gate_and_alert_for_episode(episode_id)
        except Exception:
            _finish(episode_id,claim,'review','Digest saved. Materiality or alert delivery needs review.')
            return
    _finish(episode_id,claim,'done')


def process_extract_batch() -> None:
    with app_v3.get_db() as (_c, cur):
        cur.execute('''
            SELECT id FROM media_episodes
             WHERE status = 'extracting'
             ORDER BY published_at DESC NULLS LAST
             LIMIT %s
        ''', (MAX_EPISODES_PER_BATCH,))
        ids = [r['id'] for r in cur.fetchall()]
    for eid in ids:
        extract_from_episode(eid)
