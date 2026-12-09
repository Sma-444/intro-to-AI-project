"""List and visualize genuine near-median candidates from independent scores."""
import argparse
import csv
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

BASE = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument('scored', type=Path)
    a = p.parse_args()
    with a.scored.open(encoding='utf-8-sig', newline='') as f:
        rows = sorted(csv.DictReader(f), key=lambda r:(float(r['cosine']),r['image_id']))
    assert len(rows) == 2500 and len({r['image_id'] for r in rows}) == 2500
    out = BASE/'median_review'
    out.mkdir(exist_ok=True)
    candidates = []
    # A rounded percentile of 50 contains more than one order statistic.
    for rank, row in enumerate(rows, 1):
        percentile = 100*(rank-1)/(len(rows)-1)
        if 49.5 <= percentile < 50.5:
            candidates.append(dict(row, rank=rank, percentile=percentile))
    candidates.sort(key=lambda r:(abs(r['percentile']-50),r['rank']))
    (out/'candidates.json').write_text(json.dumps(candidates,indent=2),encoding='utf-8')
    for k in range(0,len(candidates),9):
        group = candidates[k:k+9]
        sheet = Image.new('RGB',(1050,3*290),'white')
        draw = ImageDraw.Draw(sheet)
        for j,r in enumerate(group):
            x,y=(j%3)*350,(j//3)*290
            path=BASE.parent/'final/AIAA2205Project/Validation'/f"{r['image_id']}.jpg"
            with Image.open(path) as im:
                photo=ImageOps.contain(im.convert('RGB'),(340,245))
            sheet.paste(photo,(x+(350-photo.width)//2,y))
            draw.text((x+5,y+248),f"{r['image_id']} rank {r['rank']}",fill='black')
            draw.text((x+5,y+265),f"cos={float(r['cosine']):.8f} percentile={r['percentile']:.3f}",fill='black')
        sheet.save(out/f'candidates_{k//9+1}.jpg')
    print(json.dumps(candidates,indent=2))

if __name__=='__main__':
    main()
