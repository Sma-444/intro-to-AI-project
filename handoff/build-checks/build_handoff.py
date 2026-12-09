from pathlib import Path
import csv, hashlib, importlib.metadata as metadata, json, shutil, sys, zipfile

ROOT = Path(r'E:\HKUST课程\AI\Introduction to AI\AIAA2205Project')
OUT = ROOT/'intro to AI project交接'
PROJECT = OUT/'01_可运行项目'
CHECKS = OUT/'04_校验与构建'
CHECKS.mkdir(parents=True, exist_ok=True)

def copytree(src, dst):
    shutil.copytree(src, dst, dirs_exist_ok=True,
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git', '.DS_Store'))

def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')

PROJECT.mkdir(exist_ok=True)
for name in ['Training','Validation','Test','Text_Embedding_Model']:
    copytree(ROOT/name, PROJECT/name)
    print('Copied', name, flush=True)
for name in ['README.md','Training_Labels.csv','Validation_Labels.csv',
             'Validation_Predictions_Example.csv','Computing_Text_Similarity.ipynb']:
    shutil.copy2(ROOT/name, PROJECT/name)
code = PROJECT/'captioning'
code.mkdir(exist_ok=True)
for p in (ROOT/'captioning').iterdir():
    if p.is_file():
        shutil.copy2(p, code/p.name)
for name in ['runs','research','.weights']:
    copytree(ROOT/'captioning'/name, code/name)
    print('Copied captioning/'+name, flush=True)

course = OUT/'02_课程与参考资料'
course.mkdir(exist_ok=True)
copytree(ROOT/'author-kit-CVPR2027-v1-latex', course/'报告模板')
if (ROOT.parent/'课件').exists():
    copytree(ROOT.parent/'课件', course/'课件')
for p in ROOT.parent.glob('*.pdf'):
    shutil.copy2(p, course/p.name)
legacy = OUT/'03_旧提交产物_勿直接提交'
legacy.mkdir(exist_ok=True)
copytree(ROOT/'model', legacy/'model')
shutil.copy2(ROOT/'test_predictions.csv', legacy/'test_predictions.csv')
write(legacy/'说明.md', '# 旧提交产物\n\n这些是此前较早模型的提交文件，不是0.690574467候选的最终提交。保存只为溯源；不要直接提交。最终模型选择完成后，用同一新checkpoint重新生成全部2625条Test预测。\n')

env = dict(python=sys.version, packages={d.metadata['Name']:d.version for d in metadata.distributions()
                                      if d.metadata['Name']})
write(CHECKS/'原机器环境.json', json.dumps(env,ensure_ascii=False,indent=2))
write(PROJECT/'requirements-portable.txt', '''# First install a matching CUDA build of torch and torchvision separately.
# Exact observed versions; if unavailable on recipient platform, record a compatible change and revalidate.
transformers==5.23.0
numpy==2.5.5
Pillow==13.0.0
safetensors==0.8.0
tokenizers==0.23.3
huggingface-hub==2.4.0
''')

# Keep the proven trainer unchanged; create a separate warm-start entry point.
s = (code/'train_transformer.py').read_text(encoding='utf-8')
s = s.replace('pretrained=not args.resume,', 'pretrained=not (args.resume or args.init_checkpoint),')
needle = "    for p in model.encoder.parameters():\n        p.requires_grad = False"
replacement = '''    if args.init_checkpoint and not args.resume:
        initial_path = Path(args.init_checkpoint).resolve()
        initial = torch.load(initial_path, map_location='cpu', weights_only=True)
        if initial['vocab'] != vocab:
            raise ValueError('Initial checkpoint vocabulary differs from training vocabulary')
        for key in ['backbone_name','decoder_layers','d_model','nhead','visual_layers',
                    'dim_feedforward','dropout','max_caption_length','image_size','preprocessing']:
            if initial['config'].get(key) != model.config.get(key):
                raise ValueError(f'Initial checkpoint configuration differs: {key}')
        model.load_state_dict(initial['state_dict'], strict=True)
        model.config.update(initial['config'])
        with initial_path.open('rb') as stream:
            source_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        model.config['warm_start'] = dict(source=str(initial_path), sha256=source_hash,
                                         source_epoch=initial.get('epoch'), optimizer_reset=True)
    for p in model.encoder.parameters():
        p.requires_grad = False'''
assert s.count(needle)==1
s=s.replace(needle,replacement)
s=s.replace("'lr':3e-4", "'lr':args.decoder_lr")
s=s.replace('if epoch >= 3:', 'if epoch > args.freeze_epochs:')
s=s.replace("        saved_args.setdefault('decoder_layers', 2)", "        saved_args.setdefault('decoder_layers', 2)\n        saved_args.setdefault('init_checkpoint', None)\n        saved_args.setdefault('decoder_lr', 3e-4)\n        saved_args.setdefault('freeze_epochs', 2)")
s=s.replace("'train_transformer.py','transformer_model.py'", "'train_transformer_continue.py','transformer_model.py'")
s=s.replace("recipe='AMP; visual eval mode; visual tail unfrozen epoch3; warmup1epoch+cosine; beam3 selection',", "recipe=f'AMP; visual eval mode; visual tail unfrozen epoch{args.freeze_epochs+1}; warmup1epoch+cosine; beam3 selection; warm-start resets optimizer',")
s=s.replace("'runs/resnet50_transformer_v1'", "'runs/finetune_trial'")
s=s.replace("    parser.add_argument('--resume',action='store_true')", "    parser.add_argument('--init-checkpoint',default=None)\n    parser.add_argument('--decoder-lr',type=float,default=3e-4)\n    parser.add_argument('--freeze-epochs',type=int,choices=range(0,17),default=2)\n    parser.add_argument('--resume',action='store_true')")
write(code/'train_transformer_continue.py', s)
write(CHECKS/'新增续训入口说明.md', '''# 新增入口与历史代码边界

原train_transformer.py原样复制。train_transformer_continue.py是交接时新增的独立入口：支持--init-checkpoint、--decoder-lr、--freeze-epochs。加载已有完整权重，核对词表、架构和预处理，重新创建optimizer/scheduler/scaler并写入新目录，记录源checkpoint SHA256。不是原训练的精确恢复，不声称已有性能提升。--resume只在新实验中恢复该实验原配置与完整状态。已完成的16轮实验不能靠--resume自动多跑几轮。

原run目录中的source_*.py是各次实验当时快照，不要用今天的新增入口冒充历史训练代码。迁移机器后绝对路径字符串可能仍指向原机器，日志/元数据保留原始信息，运行命令一律从01_可运行项目根目录使用相对路径。
''')

rows=[]
for run in sorted((code/'runs').iterdir()):
    if not run.is_dir(): continue
    verify=run/'verification.json'
    result=run/'result.json'
    v=json.loads(verify.read_text(encoding='utf-8-sig')) if verify.exists() else {}
    r=json.loads(result.read_text(encoding='utf-8-sig')) if result.exists() else {}
    rows.append(dict(run=run.name,score_on_reload=v.get('score_on_reload'),
                     epoch=v.get('epoch'),result=r,verification=v))
write(CHECKS/'全部实验索引.json',json.dumps(rows,ensure_ascii=False,indent=2))
print('ASSEMBLED', OUT, flush=True)
