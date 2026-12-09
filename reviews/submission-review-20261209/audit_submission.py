"""Read-only inventory and structural audit of final submission candidates."""
import ast
import csv
import hashlib
import json
import logging
from pathlib import Path
import sys
from pypdf import PdfReader

logging.getLogger('pypdf').setLevel(logging.ERROR)
BASE=Path(__file__).resolve().parent
FINAL=BASE.parent/'final'

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def inventory(root):
    return {str(p.relative_to(root)).replace('\\','/'):dict(bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}

def main():
    first=FINAL/'Group_ID';second=FINAL/'Group_1/Group_1'
    a,b=inventory(first),inventory(second)
    comparison=dict(only_Group_ID=sorted(a.keys()-b.keys()),only_Group_1=sorted(b.keys()-a.keys()),
                    different=[k for k in sorted(a.keys()&b.keys()) if a[k]!=b[k]])
    code=first/'code';locals={p.stem for p in code.glob('*.py')}
    imports=set();syntax=[]
    for p in code.glob('*.py'):
        source=p.read_text(encoding='utf-8-sig')
        tree=ast.parse(source,filename=str(p));compile(tree,str(p),'exec');syntax.append(p.name)
        for node in ast.walk(tree):
            if isinstance(node,ast.Import): imports.update(n.name.split('.')[0] for n in node.names)
            elif isinstance(node,ast.ImportFrom) and node.module: imports.add(node.module.split('.')[0])
    external=sorted(imports-locals-sys.stdlib_module_names)
    manifest=json.loads((code/'training_steps.json').read_text())
    steps=[dict(name=s['name'],module=s['module'],script_exists=(code/(s['module']+'.py')).is_file()) for s in manifest['steps']]
    assert all(s['script_exists'] for s in steps)
    with (first/'test_predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);columns=reader.fieldnames;rows=list(reader)
    ids=[r['image_id'] for r in rows]
    expected={p.stem for p in (FINAL/'AIAA2205Project/Test').glob('*.jpg')}
    assert columns==['image_id','description'] and len(ids)==2625 and len(set(ids))==2625
    assert set(ids)==expected and all(r['description'].strip() for r in rows)
    reports=[]
    for p in [FINAL/'report.pdf',first/'report.pdf',second/'report.pdf']:
        reader=PdfReader(p);texts=[pg.extract_text() for pg in reader.pages]
        reports.append(dict(path=str(p),sha256=sha(p),pages=len(texts),page_sizes=[list(pg.mediabox) for pg in reader.pages],
                            first_page=texts[0],last_page=texts[-1]))
    (BASE/'latest_report_text.txt').write_text('\n\n'.join(pg.extract_text() for pg in PdfReader(FINAL/'report.pdf').pages),encoding='utf-8')
    checkpoint=first/'model/final_model.pt'
    repro=BASE.parent/'reproduction_20261208'
    prior=json.loads((repro/'Validation_ib16_db4/environment.json').read_text())
    prior_code_match=all(sha(code/name)==value for name,value in prior['code_sha256'].items())
    model_matches=sha(checkpoint)==prior['checkpoint_sha256']
    result=dict(candidate_comparison=comparison,inventory=a,python_syntax_checked=sorted(syntax),external_imports=external,
                training_steps=steps,csv=dict(rows=len(rows),columns=columns,unique=len(set(ids)),exact_test_id_coverage=True,sha256=sha(first/'test_predictions.csv')),
                model=dict(bytes=checkpoint.stat().st_size,under_200000000=checkpoint.stat().st_size<200000000,sha256=sha(checkpoint)),
                matches_prior_full_inference=dict(code=prior_code_match,checkpoint=model_matches),reports=reports,
                known_blockers=['Latest report has no member names/student IDs in the author block.',
                    'Latest report Contribution Statement is empty.',
                    'Canvas group ID is inferred from existing Group_1 folder, not independently confirmed.',
                    'Current LaTeX sources build an older report; latest PDF revisions are not incorporated into corresponding LaTeX source.'],
                reproducibility_note='Prior full local run: Validation 0.74361837; Test 2576/2625 exact matches; residual differences are not completely attributed.')
    (BASE/'audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,default=float),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['inventory','reports','training_steps','python_syntax_checked']},indent=2,ensure_ascii=False))
    print('Python files:',len(syntax),'Training steps:',len(steps))

if __name__=='__main__': main()
