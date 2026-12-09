"""Controlled original-image-batch probe on the first three differing Test cases."""
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import os
BASE=Path(__file__).resolve().parent
FINAL=BASE.parent/'final'
sys.path.insert(0,str(FINAL/'Group_ID/code'))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import torch
import vision
from adapt import adapted
from delta import apply_delta

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    run=BASE/'Test_ib16_db4'
    changed=json.loads((run/'prediction_differences.json').read_text())[:3]
    paths=vision.paths_for(FINAL/'AIAA2205Project','Test')
    indices={p.stem:i for i,p in enumerate(paths)}
    targets=[indices[r['image_id']] for r in changed]
    groups=sorted({(j//80)*80 for i in targets for j in range(i//24*24,min(i//24*24+24,len(paths)))})
    out=BASE/'original_batch_probe';out.mkdir(exist_ok=True)
    bundle=torch.load(FINAL/'Group_ID/model/final_model.pt',map_location='cpu',weights_only=True)
    original_encode=vision.encode
    def encode_with_free_cache(*args,**kw):
        gc.collect();torch.cuda.empty_cache()
        return original_encode(*args,**kw)
    vision.encode=encode_with_free_cache
    records=[]
    for source,weights in bundle['encoders'].items():
        if 'delta' in weights:
            model=apply_delta(vision.restore_encoder(bundle['encoders'][weights['parent']]),weights['delta'])
        else:
            model=vision.restore_encoder(weights)
        model.to('cuda')
        for name,cfg in bundle['views'].items():
            if cfg['encoder']!=source:
                continue
            key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:16]
            baseline=torch.load(run/f'features_{key}.pt',map_location='cpu',weights_only=True,mmap=True)
            updates=cfg.get('update',{})
            if 'adapter_head' in cfg:
                updates=bundle['heads'][cfg['adapter_head']]['adapter']
            with adapted(model,updates):
                for start in groups:
                    path=out/f'features_{key}_{start:05d}.pt'
                    t=time.monotonic()
                    if path.exists():
                        features=torch.load(path,map_location='cpu',weights_only=True)
                    else:
                        features=vision.encode_view(model,paths[start:start+80],cfg,80,0,torch.device('cuda'))
                        torch.save(features,path)
                    diff=(features.float()-baseline[start:start+len(features)].float()).abs()
                    records.append(dict(view=name,start=start,max_abs=float(diff.max()),mean_abs=float(diff.mean()),
                        changed_fraction=float((diff!=0).float().mean())))
                    print(f'Original batch probe {name} offset={start}: {time.monotonic()-t:.1f}s; max feature delta {diff.max():.6f}',flush=True)
                    del features,diff
            del baseline
        del model
        gc.collect();torch.cuda.empty_cache()
    summary=dict(target_ids=[r['image_id'] for r in changed],groups=groups,image_batch=80,decode_batch=24,
                 method='Exact original sorted image batch boundaries; unused CUDA cache released before each pass; original model math unchanged.',feature_differences=records)
    (BASE/'encoding_sensitivity.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
