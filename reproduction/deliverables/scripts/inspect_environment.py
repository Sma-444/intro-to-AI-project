import json
import sys
from pathlib import Path
import psutil
import torch
import fitz
import importlib.metadata

base=Path(__file__).resolve().parent
info=dict(python=sys.version, memory=psutil.virtual_memory()._asdict(), swap=psutil.swap_memory()._asdict(),
          torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
          packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()})
(base/'installed_environment.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in info.items() if k!='packages'},indent=2),flush=True)
source=Path('D:/Program Files/xwechat_files/wxid_527ompyvnylv22_2761/msg/file/2026-12/report(3).pdf')
doc=fitz.open(source)
page=doc[3]
blocks=page.get_text('dict')
for b in blocks['blocks']:
    b.pop('image',None)
    b.pop('mask',None)
(base/'report_page4_geometry.json').write_text(json.dumps(blocks,indent=2),encoding='utf-8')
(base/'report_original_text.txt').write_text('\n'.join(p.get_text() for p in doc),encoding='utf-8')
print('Report:',len(doc),'pages;',page.rect,flush=True)
