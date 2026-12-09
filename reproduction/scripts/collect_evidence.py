"""Build a compact review folder without model weights, environments or feature caches."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

BASE=Path(__file__).resolve().parent
FINAL=BASE.parent/'final'

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len({r['image_id'] for r in rows})==len(rows)
    assert all(r['description'].strip() for r in rows)
    return {r['image_id']:r['description'] for r in rows}

def main():
    out=BASE/'deliverables'
    out.mkdir(exist_ok=True)
    validation=read_csv(BASE/'Validation_ib16_db4/predictions.csv')
    test=read_csv(BASE/'Test_ib16_db4/predictions.csv')
    original=read_csv(FINAL/'Group_ID/test_predictions.csv')
    for split,rows in [('Validation',validation),('Test',test)]:
        expected={p.stem for p in (FINAL/'AIAA2205Project'/split).glob('*.jpg')}
        assert set(rows)==expected
    assert set(original)==set(test)
    result=dict(validation_count=len(validation),test_count=len(test),
        exact_test_matches=sum(original[k]==test[k] for k in test),
        checkpoint_sha256=digest(FINAL/'Group_ID/model/final_model.pt'),
        submitted_sha256=digest(FINAL/'Group_ID/test_predictions.csv'),
        validation_result=json.loads((BASE/'Validation_ib16_db4/result.json').read_text()),
        test_result=json.loads((BASE/'Test_ib16_db4/result.json').read_text()))
    assert result['checkpoint_sha256']=='e3169bf91b073cb5becc14a6f81955aa13bbd5e9dcb1559750d3ecf57828042d'
    assert result['submitted_sha256']=='709bb97d29cc5aa7c76d6d57a59bb4d397c5597e59e636063b189dccfb960346'
    for split in ['Validation','Test']:
        meta=json.loads((BASE/f'{split}_ib16_db4/environment.json').read_text())
        assert meta['wrapper_sha256']==digest(BASE/'reproduce.py')
        assert all(digest(FINAL/'Group_ID/code'/name)==value for name,value in meta['code_sha256'].items())
    for split in ['Validation','Test']:
        run=BASE/f'{split}_ib16_db4'
        for name in ['predictions.csv','result.json','environment.json','validation_scored.csv','prediction_differences.json']:
            if (run/name).exists():
                target=out/'evidence'/split/name
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(run/name,target)
        shutil.copy2(BASE/f'{split}_ib16_db4.log',out/'evidence'/f'{split}.log')
    for name in ['reproduce.py','run_reproduction.ps1','inspect_environment.py','inspect_median.py',
                 'edit_report.py','replacement_choice.json','diagnose_differences.py','run_diagnostics.ps1','collect_evidence.py','write_summary.py']:
        target=out/'scripts'/name;target.parent.mkdir(exist_ok=True)
        shutil.copy2(BASE/name,target)
    for name in ['installed_environment.json','batch_sensitivity.json','diagnostics.log','encoding_sensitivity.json','encoding_diagnostics.log','run_encoding_diagnostics.ps1','diagnose_encoding.py','original_batch_predictions.json']:
        if (BASE/name).exists():
            shutil.copy2(BASE/name,out/'evidence'/name)
    shutil.copy2(BASE/'Validation_ib80_db24.log',out/'evidence/initial_batch80_failure.log')
    for file in (BASE/'output/pdf').iterdir():
        target=out/'report'/file.name;target.parent.mkdir(exist_ok=True)
        shutil.copy2(file,target)
    shutil.copy2(FINAL/'Group_ID/code/requirements.txt',out/'scripts/requirements.txt')
    shutil.copy2(FINAL/'Group_ID/code/README.md',out/'scripts/original_inference_README.md')
    (out/'evidence/verification_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    manifest={str(p.relative_to(out)).replace('\\','/'):digest(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='SHA256SUMS.json'}
    (out/'SHA256SUMS.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
