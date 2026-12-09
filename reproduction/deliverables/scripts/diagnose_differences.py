"""Measure decoder batch sensitivity using the exact same cached Test features."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

BASE=Path(__file__).resolve().parent
FINAL=BASE.parent/'final'
sys.path.insert(0,str(FINAL/'Group_ID/code'))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import torch
import train_and_predict as entry
from decoding import restore_heads,words_vector,decode_batch
from caption import UNK

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    run=BASE/'Test_ib16_db4'
    changed=json.loads((run/'prediction_differences.json').read_text())
    if not changed:
        print('All Test captions match; batch diagnosis unnecessary.')
        return
    with (run/'predictions.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    submitted={}
    with (FINAL/'Group_ID/test_predictions.csv').open(encoding='utf-8',newline='') as f:
        submitted={r['image_id']:r['description'] for r in csv.DictReader(f)}
    indices={r['image_id']:i for i,r in enumerate(rows)}
    targets=[indices[r['image_id']] for r in changed]
    probe=os.environ.get('ORIGINAL_BATCH_PROBE')=='1'
    probe_info=json.loads((BASE/'encoding_sensitivity.json').read_text()) if probe else None
    if probe:
        targets=[indices[k] for k in probe_info['target_ids']]
    bundle=torch.load(FINAL/'Group_ID/model/final_model.pt',map_location='cpu',weights_only=True)
    caches={}
    for name,cfg in bundle['views'].items():
        key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:16]
        caches[name]=torch.load(run/f'features_{key}.pt',map_location='cpu',weights_only=True,mmap=True)
        if probe:
            for start in probe_info['groups']:
                replacement=torch.load(BASE/'original_batch_probe'/f'features_{key}_{start:05d}.pt',map_location='cpu',weights_only=True)
                # torch.load mmap defaults to MAP_PRIVATE: this does not alter the cache file.
                caches[name][start:start+len(replacement)].copy_(replacement)
    device=torch.device('cuda')
    heads=restore_heads(bundle['heads'],device)
    first=bundle['heads'][0]
    verifier,rank_features,extras=entry.load_rankers(bundle,caches,device)
    bank=bundle['bank'].long().to(device);idf=first['idf'].to(device)
    vectors=words_vector(bank,idf)
    bank_text=torch.cat([verifier.encode_text(seq)[0] for seq in bank.split(384)])
    feature_list=[caches[h['view']] for h in bundle['heads']]
    evidence=[]
    for batch in ([24] if probe else [4,24]):
        for start in sorted({(i//batch)*batch for i in targets}):
            t=time.monotonic()
            xs=[x[start:start+batch].to(device) for x in feature_list]
            vx=rank_features[start:start+batch].to(device)
            extra=dict(extras,vocab=first['vocab'])
            for key in ('verifiers','graders','concepts','roles','phrases','denoisers','kernels','neighbors','judges','styles','preferences'):
                extra[key]=[(m,x[start:start+batch].to(device)) for m,x in extras.get(key,[])]
            seqs=decode_batch(heads,xs,bank,vectors,idf,bundle['beam'],22,[bundle['mode']],verifier,vx,bank_text,start,extra)
            for k,seq in enumerate(seqs[bundle['mode']]):
                i=start+k
                if i not in targets:
                    continue
                text=' '.join(first['vocab'][tok] for tok in seq if tok>UNK)+'.'
                r=rows[i]
                evidence.append(dict(image_id=r['image_id'],index=i,batch=batch,
                    original_run=r['description'],repeated=text,submitted=submitted[r['image_id']],
                    same_as_repeat=text==r['description'],same_as_submitted=text==submitted[r['image_id']]))
            print(f'Diagnostic batch={batch}, offset={start}, {time.monotonic()-t:.1f}s',flush=True)
    result=dict(method='Same checkpoint and cached image features; repeat original decode batch 4, then decode batch 24; keep global sampling offsets.',total_changed=len(changed),diagnosed_count=len(targets),cases=evidence)
    if probe:
        result['method']='Recompute original image batches of 80; decode at original global batch boundaries of 24; unchanged checkpoint and global sampling offsets.'
    filename='original_batch_predictions.json' if probe else 'batch_sensitivity.json'
    (BASE/filename).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    main()
