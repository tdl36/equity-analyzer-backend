"""Offline speech/text extraction. Run only in the isolated local-audio environment."""
import json
import re
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys


def extract(path, model):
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
        condition_on_previous_text=False,word_timestamps=False)
    sentences=[x.strip().lower() for x in re.split(r'[.!?]+',result['text']) if len(x.split())>=5]
    repeated=sum(count*len(sentence.split()) for sentence,count in Counter(sentences).items() if count>=4)
    if repeated>max(30,len(result['text'].split())*.1):
        raise ValueError('Repetitive speech recognition output; original audio needs review. No generation queued.')
    return {'text':result['text'],'segments':result.get('segments',[]),'language':result.get('language'),
            'engine':'mlx-whisper-local','speakerIdentification':False}

if __name__=='__main__':
    os.umask(0o077)
    try:
        value=extract(sys.argv[1],sys.argv[3])
        if not value['text'].strip():raise ValueError('No readable speech or text found.')
        target=Path(sys.argv[2]);tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False));tmp.replace(target)
    except Exception as exc:
        # No raw provider/source contents in shared logs.
        print('Local extraction failed: '+type(exc).__name__,file=sys.stderr);sys.exit(1)
