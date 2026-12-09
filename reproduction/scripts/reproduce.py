"""Run original submitted inference with progress and resumable output caches only."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parent
FINAL = BASE.parent / 'final'
CODE = FINAL / 'Group_ID/code'
sys.path.insert(0, str(CODE))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import torch
import train_and_predict as entry
import vision
import decoding


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['Validation', 'Test'], required=True)
    parser.add_argument('--image-batch', type=int, default=80)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--workers', type=int, default=0)
    a = parser.parse_args()
    checkpoint = FINAL / 'Group_ID/model/final_model.pt'
    metadata = dict(split=a.split, image_batch=a.image_batch, batch=a.batch, workers=a.workers,
                    checkpoint_sha256=digest(checkpoint),
                    wrapper_sha256=digest(Path(__file__)),
                    code_sha256={p.name:digest(p) for p in CODE.glob('*.py')},
                    python=sys.version, platform=sys.platform,
                    packages={n:importlib.metadata.version(n) for n in ['torch','torchvision',
                        'transformers','timm','numpy','Pillow','safetensors','tokenizers','huggingface-hub']},
                    gpu=torch.cuda.get_device_name(), threads=4)
    run = BASE / f'{a.split}_ib{a.image_batch}_db{a.batch}'
    run.mkdir(exist_ok=True)
    stamp = run/'environment.json'
    if stamp.exists():
        assert json.loads(stamp.read_text()) == metadata, 'Cache environment/source mismatch'
    stamp.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    original_encode_view = entry.encode_view
    original_encode = vision.encode
    original_decode = decoding.decode_batch
    original_visual_tokens = vision.visual_tokens
    progress = dict(depth=0, images=0, total=0, started=0.0, batches=0)

    def visual_progress(model, images, size, levels):
        outer = progress['depth'] == 0
        progress['depth'] += 1
        try:
            value = original_visual_tokens(model, images, size, levels)
        finally:
            progress['depth'] -= 1
        if outer:
            progress['images'] += len(images)
            progress['batches'] += 1
            if progress['batches'] % 10 == 0 or progress['images'] == progress['total']:
                print(f"    encoded {progress['images']}/{progress['total']} in "
                      f"{time.monotonic()-progress['started']:.1f}s",flush=True)
        return value

    def encode_progress(*args, **kwargs):
        print(f'  view pass size={args[2]} levels={args[6]} flip={kwargs.get("flip")}',flush=True)
        start=time.monotonic()
        progress.update(images=0,total=len(args[1]),started=start,batches=0)
        value=original_encode(*args, **kwargs)
        print(f'  encoded {len(value)} images in {time.monotonic()-start:.1f}s',flush=True)
        return value

    def cached_view(model, paths, config, *args):
        key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
        path=run/f'features_{key}.pt'
        if path.exists():
            print('Cached view',config['encoder'],config['size'],config['levels'],flush=True)
            return torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        print('Encoding view',config['encoder'],config['size'],config['levels'],flush=True)
        value=original_encode_view(model,paths,config,*args)
        temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)
        del value
        return torch.load(path,map_location='cpu',weights_only=True,mmap=True)

    def cached_decode(*args, **kwargs):
        offset=args[11]
        count=len(args[1][0])
        path=run/f'decoded_{offset:05d}_{count}.json'
        if path.exists():
            return json.loads(path.read_text())
        start=time.monotonic()
        result=original_decode(*args, **kwargs)
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(result),encoding='utf-8');temp.replace(path)
        print(f'{a.split} decoded {offset+count} / {2500 if a.split=="Validation" else 2625}; '
              f'batch {time.monotonic()-start:.1f}s; peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB',flush=True)
        return result

    vision.encode=encode_progress
    vision.visual_tokens=visual_progress
    entry.encode_view=cached_view
    decoding.decode_batch=cached_decode
    began=time.monotonic()
    entry.predict(argparse.Namespace(checkpoint=checkpoint, data=FINAL/'AIAA2205Project',
        split=a.split, out=run/'predictions.csv', device='cuda', threads=4,
        image_batch=a.image_batch,batch=a.batch,workers=a.workers))
    output=run/'predictions.csv'
    result=dict(seconds=time.monotonic()-began,sha256=digest(output),split=a.split)
    if a.split=='Validation':
        from score_csv import score
        values=score(FINAL/'AIAA2205Project',output,'cuda',run/'validation_scored.csv')
        result.update(mean_cosine=float(values.mean()), recorded_mean=0.74355245,
                      difference=float(values.mean())-0.74355245)
    else:
        def read(path):
            with path.open(encoding='utf-8-sig',newline='') as f:
                return {r['image_id']:r['description'] for r in csv.DictReader(f)}
        original=read(FINAL/'Group_ID/test_predictions.csv');new=read(output)
        assert set(original)==set(new) and len(new)==2625
        changed=[dict(image_id=k,submitted=original[k],reproduced=new[k]) for k in sorted(new) if new[k]!=original[k]]
        result.update(matching=2625-len(changed),different=len(changed),
                      submitted_sha256=digest(FINAL/'Group_ID/test_predictions.csv'))
        (run/'prediction_differences.json').write_text(json.dumps(changed,indent=2),encoding='utf-8')
    (run/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
