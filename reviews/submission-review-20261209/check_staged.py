"""Smoke-check staged entry points; do not run training or modify submission data."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pymupdf

BASE=Path(__file__).resolve().parent
FINAL=BASE.parent/'final'
GROUP=FINAL/'finish/Group_1'
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONIOENCODING='utf-8',PYTHONPATH='')
jobs=[('entry_help',['code/train_and_predict.py','--help']),
      ('training_plan',['code/train_and_predict.py','train','--data',str(FINAL/'AIAA2205Project'),'--work',str(BASE/'training_plan_work'),'--list']),
      ('scorer_help',['code/score_csv.py','--help'])]
results=[]
for name,args in jobs:
    p=subprocess.run([sys.executable,*args],cwd=GROUP,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
    (BASE/f'{name}.log').write_text(p.stdout,encoding='utf-8')
    results.append(dict(name=name,exit_code=p.returncode,log=str(BASE/f'{name}.log')))
    assert p.returncode==0,p.stdout
doc=pymupdf.open(GROUP/'report.pdf')
doc[0].get_pixmap(matrix=pymupdf.Matrix(2,2)).save(BASE/'report_page1_mupdf.png')
(BASE/'runtime_checks.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results,indent=2),flush=True)
