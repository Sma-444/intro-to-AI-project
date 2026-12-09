"""Verify packaged code, copied artifacts, and one real warm-start update (not a performance trial)."""
from pathlib import Path
import argparse, csv, hashlib, json, os, py_compile, sys, tempfile
import torch
from torch.utils.data import Subset

BASE=Path(__file__).resolve().parents[1]
PROJECT=BASE/'01_可运行项目'
SOURCE=BASE.parent
os.chdir(PROJECT)
sys.path.insert(0,str(PROJECT/'captioning'))

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

result={'scope':'handoff correctness only; 24 training images, 8 validation images; not an optimization result'}
for name,n in [('Training',12000),('Validation',2500),('Test',2625)]:
    assert len(list((PROJECT/name).glob('*.jpg')))==n
result['image_counts']={'Training':12000,'Validation':2500,'Test':2625}
for p in (PROJECT/'captioning').glob('*.py'):
    py_compile.compile(str(p),doraise=True)
    if p.name!='train_transformer_continue.py':
        assert sha(p)==sha(SOURCE/'captioning'/p.name)
result['original_code_unchanged']=True
best=PROJECT/'captioning/runs/dinov2_transformer_336_decoder4_seed2206/best_model.pt'
assert sha(best)==sha(SOURCE/'captioning/runs/dinov2_transformer_336_decoder4_seed2206/best_model.pt')
ck=torch.load(best,map_location='cpu',weights_only=True)
assert best.stat().st_size<200_000_000
assert ck['config']['decoder_layers']==4 and ck['epoch']==12
result['best_model']={'bytes':best.stat().st_size,'sha256':sha(best),'score':ck['validation_similarity']}
for name in ['dinov2_transformer_336_decoder2_seed2206','dinov2_transformer_336_decoder4_seed2206']:
    folder=PROJECT/'captioning/runs'/name
    hashes=[sha(folder/f) for f in ['validation_predictions_best.csv','validation_predictions_reloaded.csv','inference_verified.csv']]
    assert len(set(hashes))==1
result['verified_prediction_files_match']=True

import train_transformer_continue as trial
original_dataset=trial.CaptionDataset
original_evaluate=trial.evaluate
trial.CaptionDataset=lambda rows,*args,**kwargs: Subset(original_dataset(rows,*args,**kwargs),range(24 if len(rows)==12000 else 8))
def small_evaluate(model,loader,vocab,rows,*args,**kwargs):
    return original_evaluate(model,loader,vocab,rows[:8],*args,**kwargs)
trial.evaluate=small_evaluate
with tempfile.TemporaryDirectory(prefix='aiaa_handoff_smoke_') as temp:
    args=argparse.Namespace(output_dir=temp,epochs=1,patience=3,batch_size=24,workers=0,seed=2206,
        image_size=336,decoder_layers=4,backbone='dinov2_small',encoder_lr=2e-6,
        visual_tail_blocks=2,extra_encoder_lr_scale=.5,resume=False,
        init_checkpoint=str(best),decoder_lr=3e-5,freeze_epochs=0)
    trial.run(args)
    state=torch.load(Path(temp)/'last_training.pt',map_location='cpu',weights_only=True)
    assert state['epoch']==1 and state['config']['warm_start']['source_epoch']==12
    assert state['config']['warm_start']['sha256']==sha(best)
    assert state['optimizer']['param_groups'][0]['initial_lr']==3e-5
    assert not torch.equal(state['state_dict']['output.weight'],ck['state_dict']['output.weight'])
    assert torch.equal(state['state_dict']['encoder.embeddings.patch_embeddings.projection.weight'],
                       ck['state_dict']['encoder.embeddings.patch_embeddings.projection.weight'])
    args.resume=True
    trial.run(args)
    result['warm_start_checks']=['strict initialization and vocabulary/config match','one real AMP optimizer update',
        'frozen patch projection unchanged','source hash recorded','new LR applied','checkpoint save/load',
        'completed-budget resume loads state and exits']
    result['scope_limit']='Resume across an interrupted mid-budget epoch and Linux/GPU portability not tested; 8-epoch recipe not run.'
(BASE/'04_校验与构建/迁移检查结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
