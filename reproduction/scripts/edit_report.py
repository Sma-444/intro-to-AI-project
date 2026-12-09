"""Rebuild Figure 4 from verified rerun records; preserve the latest PDF layout."""
import csv
import hashlib
import io
import json
import shutil
from pathlib import Path
from xml.sax.saxutils import escape
import pymupdf as fitz
from reportlab.pdfgen import canvas
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.enums import TA_JUSTIFY
from PIL import Image

BASE=Path(__file__).resolve().parent
OUT=BASE/'output/pdf'
SOURCE=Path('D:/Program Files/xwechat_files/wxid_527ompyvnylv22_2761/msg/file/2026-12/report(3).pdf')
DATA=BASE.parent/'final/AIAA2205Project'
H=792

def paragraph(c,text,x,top,width,size=8.8,leading=10.7,maxheight=24,justify=False):
    style=ParagraphStyle('p',fontName='Times-Roman',fontSize=size,leading=leading,
                         alignment=TA_JUSTIFY if justify else 0)
    p=Paragraph(text,style)
    _,height=p.wrap(width,1000)
    if height>maxheight+0.01:
        raise ValueError(f'Text exceeds available height: {height}>{maxheight}: {text}')
    p.drawOn(c,x,H-top-height)
    return height

def highlighted(text,phrases,color):
    result=escape(text)
    for phrase in phrases:
        assert phrase in text, (phrase,text)
        result=result.replace(escape(phrase),f'<b><font color="{color}">{escape(phrase)}</font></b>')
    return result

def main():
    choice=json.loads((BASE/'replacement_choice.json').read_text(encoding='utf-8'))
    scored=BASE/choice['scored_file']
    with scored.open(encoding='utf-8-sig',newline='') as f:
        ranked=sorted(csv.DictReader(f),key=lambda r:(float(r['cosine']),r['image_id']))
    assert len(ranked)==2500
    lookup={r['image_id']:dict(r,rank=i,percentile=100*(i-1)/2499) for i,r in enumerate(ranked,1)}
    ids=['validation_00607',choice['image_id'],'validation_01456']
    rows=[lookup[i] for i in ids]
    assert 49.5<=rows[1]['percentile']<50.5
    titles=['(a) Action and object','(b) '+choice['title'],'(c) Extra attribute']
    outmarks=[['standing in a field'],choice['output_highlights'],['a blue building']]
    refmarks=[['walking up a hill with a pine cone in his hand'],choice['reference_highlights'],['a building']]
    OUT.mkdir(parents=True,exist_ok=True)
    stream=io.BytesIO()
    c=canvas.Canvas(stream,pagesize=(612,792))
    c.setFillColorRGB(.945,.949,.953);c.rect(58.5,H-106.1,495,12.9,fill=1,stroke=0)
    c.setFillColorRGB(.855,.933,.972);c.rect(58.5,H-245,495,23,fill=1,stroke=0)
    c.setFillColorRGB(.945,.949,.953);c.rect(58.5,H-269.8,495,24.8,fill=1,stroke=0)
    c.setStrokeColorRGB(0,0,0)
    for y,lw in [(90.8,.7),(108,.4),(219.8,.4),(270.4,.7)]:
        c.setLineWidth(lw);c.line(58.5,H-y,553.5,H-y)
    c.setFillColorRGB(0,0,0)
    for label,y in [('Rank',119),('Cosine',131)]:
        c.setFont('Times-Italic',8.8);c.drawString(62.5,H-y,label)
    for label,y in [('Output',230.5),('Reference',253.4)]:
        c.setFont('Times-Bold',8.8);c.drawString(62.5,H-y,label)
    for j,(row,x) in enumerate(zip(rows,[117.5,264.15,410.8])):
        c.setFont('Times-Bold',8.8);c.drawString(x,H-102.6,titles[j])
        pct=round(row['percentile'])
        c.setFont('Times-Roman',8.8);c.drawString(x,H-119,f'{pct}th percentile')
        c.drawString(x,H-131,f"{float(row['cosine']):.3f}")
        file=DATA/'Validation'/f"{row['image_id']}.jpg"
        with Image.open(file) as im:
            scale=min(130/im.width,77/im.height);w,h=im.width*scale,im.height*scale
        c.drawImage(str(file),x+(146-w)/2,H-213.76,w,h)
        for key,top,marks,color in [('prediction',223.7,outmarks[j],'#B33124'),('reference',246.5,refmarks[j],'#08796F')]:
            text=highlighted(row[key],marks,color)
            # Preserve verbatim captions; only reduce this cell's type if necessary.
            try:
                paragraph(c,text,x,top,141.5,maxheight=22)
            except ValueError:
                paragraph(c,text,x,top,141.5,size=7.6,leading=7.5,maxheight=22.5)
    caption=('Figure 4. <b>Validation examples at three percentiles.</b> Scores and verbatim captions are from independent '
             'inference. Percentiles are rounded ranks among 2,500 scores. '
             'Colored phrases highlight the differences discussed below.')
    paragraph(c,caption,58.5,281.1,495,size=8.7,leading=10.7,maxheight=25)
    paragraph(c,escape(choice['analysis']),58.5,530.2,236.25,size=9.96,leading=11.96,maxheight=104,justify=True)
    paragraph(c,escape(choice['conclusion']),317.25,598.2,236.25,size=9.96,leading=11.96,maxheight=96,justify=True)
    c.showPage();c.save()
    overlay=fitz.open(stream=stream.getvalue(),filetype='pdf')
    doc=fitz.open(SOURCE)
    page=doc[3]
    for rect in [(58.4,90.3,553.6,271),(58.4,280.5,553.6,302),(58.4,529.2,295,624.2),(317.1,597.4,553.7,692)]:
        page.add_redact_annot(fitz.Rect(rect),fill=(1,1,1))
    page.apply_redactions()
    page.show_pdf_page(page.rect,overlay,0)
    target=OUT/'report_revised.pdf'
    doc.save(target,garbage=4,deflate=True)
    doc.close()
    original=fitz.open(SOURCE);revised=fitz.open(target)
    assert len(revised)==len(original)==5
    for i in (0,1,2,4):
        assert original[i].get_pixmap().samples==revised[i].get_pixmap().samples,f'Unintended change on page {i+1}'
    page=revised[3]
    text=page.get_text()
    assert 'misses the second dog' not in text and 'two dogs and a cat' not in text
    for phrase in (choice['title'],choice['analysis'][:40]):
        assert phrase in text,phrase
    page.get_pixmap(matrix=fitz.Matrix(2,2)).save(OUT/'report_page4.png')
    fig=fitz.open();fp=fig.new_page(width=495,height=212)
    fp.show_pdf_page(fp.rect,revised,3,clip=fitz.Rect(58.5,90.3,553.5,302.3))
    fig.save(OUT/'figure4_revised.pdf')
    fp.get_pixmap(matrix=fitz.Matrix(3,3)).save(OUT/'figure4_revised.png')
    provenance=dict(selected_rows=rows,choice=choice,source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                    revised_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                    unchanged_pages=[1,2,3,5],source_scores=str(scored))
    (OUT/'report_edit_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    chosen=rows[1]
    shutil.copyfile(DATA/'Validation'/f"{chosen['image_id']}.jpg",OUT/'replacement_validation_image.jpg')
    (OUT/'replacement_text.md').write_text(
        f"Image: {chosen['image_id']}.jpg\n\nPanel: {titles[1]}\n\n"
        f"Rank: {chosen['rank']}/2500 (ascending cosine); percentile: {chosen['percentile']:.4f}; rounded: 50th.\n\n"
        f"Cosine: {chosen['cosine']} (display: {float(chosen['cosine']):.3f})\n\n"
        f"Output: {chosen['prediction']}\n\nReference: {chosen['reference']}\n\n"
        f"Replacement analysis:\n\n{choice['analysis']}\n",encoding='utf-8')
    print(json.dumps(provenance,indent=2))

if __name__=='__main__':
    main()
