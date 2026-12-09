from pathlib import Path
import hashlib, json, shutil, zipfile
base=Path(__file__).resolve().parents[1]
source=base.parent
project=base/'01_可运行项目'
checks=base/'04_校验与构建'
if (source.parent/'L02').exists():
    shutil.copytree(source.parent/'L02',base/'02_课程与参考资料/L02',dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git'))
for p in source.parent.glob('*.png'):
    shutil.copy2(p,base/'02_课程与参考资料'/p.name)

def sha(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()

def eligible(path):
    if '__pycache__' in path.parts or path.suffix=='.pyc': return False
    return path.is_file() and path.name not in ['SHA256清单.json','打包结果.json','pack.log',
                                              '项目交接完整包.zip','项目交接完整包.zip.sha256']
files=sorted(p for p in base.rglob('*') if eligible(p))
entries=[]
source_matched=0
for i,p in enumerate(files,1):
    digest=sha(p)
    relative=p.relative_to(base).as_posix()
    if p.is_relative_to(project):
        original=source/p.relative_to(project)
        if original.is_file():
            assert sha(original)==digest, f'Copied file differs: {relative}'
            source_matched+=1
    entries.append({'path':relative,'bytes':p.stat().st_size,'sha256':digest})
    if i%3000==0: print(f'Hashed {i}/{len(files)} files',flush=True)
manifest={'algorithm':'sha256','files':entries,'source_files_matched':source_matched,
          'exclusions':['__pycache__','*.pyc','manifest itself','archive and its checksum','pack log and final report']}
manifest_path=checks/'SHA256清单.json'
manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
archive=base/'项目交接完整包.zip'
assert not archive.exists(), 'Archive already exists; inspect before replacing'
with zipfile.ZipFile(archive,'w',allowZip64=True) as z:
    for i,p in enumerate(files+[manifest_path],1):
        compress=zipfile.ZIP_DEFLATED if p.suffix.lower() in ['.py','.md','.json','.csv','.txt','.log','.tex','.bib','.ipynb'] else zipfile.ZIP_STORED
        z.write(p,p.relative_to(base).as_posix(),compress_type=compress,compresslevel=1)
        if i%3000==0: print(f'Archived {i}/{len(files)+1} files',flush=True)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None, 'Archive CRC failure'
    assert len(z.namelist())==len(files)+1
    best='01_可运行项目/captioning/runs/dinov2_transformer_336_decoder4_seed2206/best_model.pt'
    with z.open(best) as f:
        archived_best=hashlib.file_digest(f,'sha256').hexdigest()
    assert archived_best==sha(base/best)
checksum=sha(archive)
(base/'项目交接完整包.zip.sha256').write_text(checksum+'  '+archive.name+'\n',encoding='utf-8')
report={'archive':archive.name,'archive_bytes':archive.stat().st_size,'archive_sha256':checksum,
        'files_in_archive':len(files)+1,'payload_bytes':sum(x['bytes'] for x in entries),
        'source_files_matched':source_matched,'crc_all_entries_ok':True,
        'best_model_archive_sha256':archived_best,
        'note':'ZIP64 archive; excludes itself and generated pack log/report. Original project unchanged.'}
(checks/'打包结果.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
