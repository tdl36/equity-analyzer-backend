"""Paired reader exports. Originals and partial coverage are always explicit."""
import html
import io
from document_companion import split_pages


def rows(doc,run):
    explanations=run['state'].get('explanations',{})
    for unit in split_pages(doc['pages']):
        e=explanations.get(unit['id']);parts=[]
        if e:
            for key,label in [('plain','Plain English'),('context','Background (model knowledge)'),('implication','Possible investment relevance'),('caveat','Limits / checks')]:
                if e.get(key):parts.append(label+': '+e[key])
            parts.extend(t['term']+': '+t['definition'] for t in e.get('terms',[]))
        else:parts=['Not yet explained.']
        yield unit,parts


def render(doc,run,fmt):
    intro='Educational draft. General background is not independently verified research. Source wording is preserved; extraction may contain errors. '
    intro+=f"Explained {len(run['state'].get('explanations',{}))} of {len(split_pages(doc['pages']))} reading units."
    primer=run['state'].get('primer',{})
    if fmt=='docx':
        from docx import Document
        from docx.shared import Pt,RGBColor,Inches
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        out=Document()
        for style in out.styles:
            if hasattr(style,'font'):
                style.font.name='Calibri';style.font.color.rgb=RGBColor(0,0,0)
        out.styles['Normal'].font.size=Pt(10)
        out.add_heading(doc['title'],0);out.add_paragraph(intro)
        for key,label in [('business','Orientation'),('howToRead','Reading guide'),('charlieContext','Dated Charlie context'),('limitations','Limits')]:
            if primer.get(key):out.add_heading(label,2);out.add_paragraph(primer[key])
        table=out.add_table(rows=1,cols=2);table.style='Table Grid';table.autofit=False
        table.columns[0].width=Inches(3);table.columns[1].width=Inches(3.5)
        for cell,label in zip(table.rows[0].cells,['Original passage','Explanation']):cell.text=label
        repeat=OxmlElement('w:tblHeader');table.rows[0]._tr.get_or_add_trPr().append(repeat)
        for unit,parts in rows(doc,run):
            cells=table.add_row().cells;cells[0].text=f"{unit['id']} · page {unit['page']}\n{unit['text']}";cells[1].text='\n\n'.join(parts)
        out.add_heading('Source record',2);out.add_paragraph('Reviewed text hash: '+doc['source_hash']+'\nOriginal bytes hash: '+str(doc.get('original_hash') or 'unavailable')+'\nRun: '+run['id']+'\nModel: '+run['model'])
        for issue in doc.get('limitations',[]):out.add_paragraph(str(issue))
        buf=io.BytesIO();out.save(buf);return buf.getvalue(),'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
    if fmt=='html':
        esc=lambda v:html.escape(str(v),quote=True)
        body='<h1>'+esc(doc['title'])+'</h1><p>'+esc(intro)+'</p>'
        for key,label in [('business','Orientation'),('howToRead','Reading guide'),('charlieContext','Dated Charlie context'),('limitations','Limits')]:
            if primer.get(key):body+='<h2>'+label+'</h2><p>'+esc(primer[key])+'</p>'
        body+='<table><thead><tr><th>Original passage</th><th>Explanation</th></tr></thead><tbody>'
        for unit,parts in rows(doc,run):body+='<tr><td><b>'+esc(unit['id'])+' · page '+str(unit['page'])+'</b><p>'+esc(unit['text'])+'</p></td><td>'+''.join('<p>'+esc(p)+'</p>' for p in parts)+'</td></tr>'
        body+='</tbody></table><h2>Source record</h2><p>'+esc(doc['source_hash'])+'<br>Original bytes: '+esc(doc.get('original_hash') or 'unavailable')+'<br>'+esc(run['id'])+'<br>'+esc(run['model'])+'</p>'
        body+=''.join('<p>'+esc(x)+'</p>' for x in doc.get('limitations',[]))
        style='@page{size:A4;margin:16mm}*{font-family:Calibri,sans-serif;color:#000}body{font-size:11pt}table{border-collapse:collapse;width:100%;table-layout:fixed}td,th{border:1px solid #bbb;padding:8px;vertical-align:top;overflow-wrap:anywhere}th{background:#eee}p{white-space:pre-wrap}thead{display:table-header-group}h1{font-size:20pt}h2{font-size:13pt}'
        return ('<!doctype html><html><head><meta charset="utf-8"><title>Charlie reader</title><style>'+style+'</style></head><body>'+body+'</body></html>').encode(),'text/html'
    raise ValueError('Choose Word or the print-ready PDF view.')
