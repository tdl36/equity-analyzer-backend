"""SUMMARIES lifecycle Telegram notices, independent of processing/cloud alerts."""
import hashlib
import requests
import audio_issue_notifications as outbox


def sync(inventory, root, sender):
    path=root/'telegram.sqlite3'
    for name,row in inventory.get('files',{}).items():
        status=row.get('status')
        # Observe active work, but never backfill completed historical meetings.
        if status in ('extracting','submitting','queued') or (status=='observed' and row.get('startedAlerted')):
            row['telegramTracking']=True
        if not row.get('telegramTracking'):continue
        identity=hashlib.sha256(repr((name,row.get('stamp'))).encode()).hexdigest()
        outbox.enqueue_message(identity+':started', 'Charlie summary started\n'+name+'\nLocal transcription, then subscription generation. No paid API fallback.',path)
        if status in ('complete','attention'):
            ready=status=='complete'
            message=('Charlie summary ready for review' if ready else 'Charlie summary needs attention')+'\n'+name+'\n'+str(row.get('progress',''))
            link=row.get('reviewUrl','')
            if link.startswith('/?reviewSummary='):message+='\nhttps://charlie-deployment.tonydlee.workers.dev'+link
            if not ready:message+='\nOriginal preserved. No automatic paid retry.'
            outbox.enqueue_message(identity+':'+status,message,path)
    outbox.deliver(sender,path)


def send(message):
    from charlie_local_agent import get_secret
    token=get_secret('TELEGRAM_BOT_TOKEN');chat=get_secret('TELEGRAM_CHAT_ID')
    if not token or not chat:return False
    response=requests.post('https://api.telegram.org/bot'+token+'/sendMessage',json={'chat_id':chat,'text':message},timeout=10)
    response.raise_for_status()
    return response.json().get('ok') is True
