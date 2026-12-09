"""Portable integrity check: Python standard library only."""
from pathlib import Path
import hashlib, json
base=Path(__file__).resolve().parents[1]
manifest=json.loads((base/'04_校验与构建/SHA256清单.json').read_text(encoding='utf-8-sig'))
failed=[]
for row in manifest['files']:
    path=base/row['path']
    if not path.is_file() or path.stat().st_size!=row['bytes']:
        failed.append(row['path']); continue
    with path.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=row['sha256']: failed.append(row['path'])
print(json.dumps({'checked':len(manifest['files']),'failed':failed},ensure_ascii=False,indent=2))
raise SystemExit(1 if failed else 0)
