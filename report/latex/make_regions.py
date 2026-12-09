"""Visualize the exact 336-pixel crop geometry in region.py; no new inference."""
from pathlib import Path
import io,json,hashlib
from PIL import Image
import pymupdf as fitz
HERE=Path(__file__).resolve().parent
photo=HERE.parents[2]/'AIAA2205Project/Validation/validation_01456.jpg'
with Image.open(photo) as im:
    full=im.convert('RGB').resize((336,336),Image.Resampling.BICUBIC)
colors=[(.06,.45,.7),(.85,.27,.05),(.12,.6,.3),(.65,.2,.65)]
doc=fitz.open();p=doc.new_page(width=472,height=190)
def put(im,box):
    stream=io.BytesIO();im.save(stream,format='PNG')
    p.insert_image(fitz.Rect(box),stream=stream.getvalue())
put(full,(4,24,164,184))
p.insert_text((4,15),'Square input (336 px)',fontsize=15,fontname='Times-Roman')
records=[]
for i,(iy,ix) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
    x,y=ix*112,iy*112
    box=(4+x/336*160,24+y/336*160,4+(x+224)/336*160,24+(y+224)/336*160)
    # Slight inward visual stroke offset avoids hiding coincident border colors.
    inset=0.6+i*.45
    visual=fitz.Rect(box)+(inset,inset,-inset,-inset)
    p.draw_rect(visual,color=colors[i],width=1.8)
    label='ABCD'[i]
    p.insert_text((box[0]+4,box[1]+15+i%2*14),label,fontsize=15,color=(1,1,1),fontname='Times-Bold',border_width=.5)
    cx,cy=250+ix*120,24+iy*88
    patch=full.crop((x,y,x+224,y+224))
    put(patch,(cx,cy,cx+72,cy+72))
    p.draw_rect(fitz.Rect(cx,cy,cx+72,cy+72),color=colors[i],width=1.8)
    p.insert_text((cx,cy-5),label+': '+('upper' if iy==0 else 'lower')+' '+('left' if ix==0 else 'right'),fontsize=14,color=colors[i],fontname='Times-Bold')
    records.append(dict(label=label,box_xyxy=[x,y,x+224,y+224]))
p.draw_line((180,102),(229,102),color=(.25,.25,.25),width=1)
p.draw_polyline([(222,98),(229,102),(222,106)],color=(.25,.25,.25),width=1)
p.insert_text((177,91),'Crop',fontsize=14,fontname='Times-Roman')
doc.save(HERE/'figures/regions.pdf')
p.get_pixmap(matrix=fitz.Matrix(2,2)).save(HERE/'figures/regions.png')
(HERE/'region_provenance.json').write_text(json.dumps(dict(image_id=photo.stem,sha256=hashlib.sha256(photo.read_bytes()).hexdigest(),resized_side=336,crop_side=224,crops=records,notes='Display of the 336px path: exact crop rectangles after square resizing; pixel normalization omitted for visualization. No attention map or new model outputs.'),indent=2),encoding='utf-8')
