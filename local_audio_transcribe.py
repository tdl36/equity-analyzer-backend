"""Offline speech/text extraction. Run only in the isolated local-audio environment."""
import json
import re
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys


POLICY = 'english-transcription-v2'


def quality_issues(result, language='en'):
    """Conservative local blockers, never silently delete or rewrite speech."""
    text = result.get('text', '')
    issues = []
    if not isinstance(text, str) or not text.strip():
        return ['No readable speech was extracted.']
    if result.get('language') != language:
        issues.append('Recognized language does not match the requested meeting language.')
    tokens = re.findall(r"[\w']+", text.lower())
    # Local loops matter even when they are a small part of a long meeting.
    # The previous whole-document ratio missed 40 identical opening words.
    for width in range(1, 9):
        for start in range(max(0, len(tokens) - width * 8 + 1)):
            phrase = tokens[start:start + width]
            if all(tokens[start + n * width:start + (n + 1) * width] == phrase for n in range(1, 8)):
                issues.append('Repeated decoder loop requires audio review.')
                break
        if issues and issues[-1].startswith('Repeated decoder'): break
    sentences = [x.strip().lower() for x in re.split(r'[.!?]+', text) if len(x.split()) >= 5]
    repeated = sum(count * len(sentence.split()) for sentence, count in Counter(sentences).items() if count >= 4)
    if repeated > max(30, len(tokens) * .1):
        issues.append('Excessive repeated sentences require audio review.')
    segments = result.get('segments', [])
    for segment in segments:
        # Low confidence alone is common for jargon; block sustained uncertain speech,
        # rather than pretending a terminology pass can reconstruct missing audio.
        if (segment.get('end', 0) - segment.get('start', 0) >= 15
                and segment.get('avg_logprob', 0) < -1.2
                and len(segment.get('text', '').split()) >= 12):
            issues.append('Extended low-confidence speech requires audio review.')
            break
    return list(dict.fromkeys(issues))


def require_quality(result, language='en'):
    issues = quality_issues(result, language)
    if issues:
        raise ValueError('Transcription quality blocked: ' + ' '.join(issues))


def extract(path, model, language='en'):
    path=Path(path);ext=path.suffix.lower()
    if ext in ('.txt','.md'):return {'text':path.read_text(encoding='utf-8-sig'),'engine':'local-text'}
    if ext=='.pdf':
        from pypdf import PdfReader
        pages=[p.extract_text() or '' for p in PdfReader(path).pages]
        if any(not p.strip() for p in pages):raise ValueError('PDF contains unreadable/scanned pages; local OCR or a text version is required. No partial extraction.')
        return {'text':'\n\n'.join(pages),'engine':'local-pdf'}
    if ext=='.docx':
        from docx import Document
        from docx.text.paragraph import Paragraph
        from docx.table import Table
        doc=Document(path);parts=[]
        for child in doc.element.body:
            if child.tag.endswith('}p'):parts.append(Paragraph(child,doc).text)
            elif child.tag.endswith('}tbl'):parts.extend('\t'.join(c.text for c in r.cells) for r in Table(child,doc).rows)
        return {'text':'\n'.join(parts),'engine':'local-docx'}
    if ext=='.doc':
        r=subprocess.run(['/usr/bin/textutil','-convert','txt','-stdout',str(path)],capture_output=True,check=True)
        return {'text':r.stdout.decode('utf-8'),'engine':'local-textutil'}
    if ext not in {'.mp3','.mp4','.m4a','.wav','.webm','.ogg','.flac','.mpeg','.mpga'}:raise ValueError('Unsupported local input.')
    if not Path(model).is_dir():raise ValueError('Local speech model not installed. No paid fallback.')
    import mlx_whisper
    result=mlx_whisper.transcribe(str(path),path_or_hf_repo=str(model),verbose=None,
        condition_on_previous_text=False,word_timestamps=False,language=language,task='transcribe')
    value = {'text': result['text'], 'segments': result.get('segments', []),
             'language': result.get('language'), 'requestedLanguage': language,
             'engine': 'mlx-whisper-local', 'speakerIdentification': False,
             'transcriptionPolicy': POLICY}
    value['quality'] = {'issues': quality_issues(value, language), 'policy': POLICY}
    return value

if __name__=='__main__':
    os.umask(0o077)
    try:
        value=extract(sys.argv[1],sys.argv[3],sys.argv[4] if len(sys.argv)>4 else 'en')
        if not value['text'].strip():raise ValueError('No readable speech or text found.')
        target=Path(sys.argv[2]);tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False));tmp.replace(target)
        if value.get('engine') == 'mlx-whisper-local':
            require_quality(value, value['requestedLanguage'])
    except Exception as exc:
        # No raw provider/source contents in shared logs.
        print('Local extraction failed: '+type(exc).__name__,file=sys.stderr);sys.exit(1)
