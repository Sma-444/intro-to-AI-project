"""Stage the requested hand-in without changing the source model, CSV, or report."""
import json
import shutil
from pathlib import Path

BASE=Path(__file__).resolve().parent
FINAL=BASE.parent/'final'
DEST=FINAL/'finish'
GROUP=DEST/'Group_1'

def main():
    assert not GROUP.exists(), 'Review existing staging folder before overwriting it'
    source=FINAL/'Group_ID'
    GROUP.mkdir(parents=True)
    for part in ['code','model']:
        shutil.copytree(source/part,GROUP/part,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pyo'))
    shutil.copy2(source/'test_predictions.csv',GROUP/'test_predictions.csv')
    shutil.copy2(FINAL/'report.pdf',GROUP/'report.pdf')
    notes='''# Independent inference check

The supplied checkpoint, original prediction CSV, and Python source files were retained unchanged for this submission staging. This document distinguishes the original reported run from an independent Windows check.

| Check | Observation |
| --- | --- |
| Original reported full-validation cosine | 0.74355245 |
| Independent full-validation cosine, 2,500 images | 0.74361837 |
| Independent Test inference | 2,625 nonempty predictions, complete image-ID coverage |
| Exact caption agreement with submitted CSV | 2,576 / 2,625 (98.1333%) |
| Different Test captions | 49 |

The independent run used Python 3.12.16, torch 2.9.0+cu128, torchvision 0.24.0+cu128, transformers 4.57.3, timm 1.0.22, and all remaining versions in requirements.txt. Hardware was an RTX 5060 Laptop GPU with approximately 8 GB VRAM, on Windows. Both complete splits used image batch 16, decoding batch 4, workers 0, threads 4, and PYTHONHASHSEED=0. Checkpoint search settings were unchanged: risk30, beam width 8 and 192 sampled descriptions per image.

The original README records Linux and RTX PRO 6000 Blackwell with image batch 80, decoding batch 24, workers 6. The original full image batch exhausted memory in the initial laptop run, so the smaller setting was used consistently for both complete splits. The same software package version numbers do not make these two platforms identical.

All 49 differing captions repeated exactly when decoding the same cached features with batch 4. Changing only decoding batch to 24 left all 49 unchanged. For the first three differing images, recomputing the exact original image batches of 80 and decoding at the original boundaries of 24 restored one caption to the submitted text; two still differed. This establishes an image-batch effect in one case, but does not uniquely explain all remaining differences. Bitwise or sentence-for-sentence reproduction on the original platform has not been independently certified.

The original submitted CSV is retained. Test reference descriptions are hidden; these checks do not establish which CSV has a better hidden-test score. No Test descriptions were manually edited and no model was selected using Test outcomes.

## Smaller-GPU command

Run from the directory containing code/ and model/. Install requirements.txt first and set DATA to the separately supplied course dataset.

```bash
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python code/train_and_predict.py predict \\
  --data "$DATA" --checkpoint model/final_model.pt --split Test \\
  --out reproduced/test_predictions.csv --device cuda --image-batch 16 --batch 4 --workers 0 --threads 4
```

Use the same settings with --split Validation, then score using score_csv.py as described in README.md. Output paths deliberately differ from the submitted test_predictions.csv.

Equivalent Windows PowerShell setup after installing the dependencies:

```powershell
$env:PYTHONHASHSEED = '0'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$dataRoot = 'E:/path/to/AIAA2205Project'
python code/train_and_predict.py predict --data $dataRoot --checkpoint model/final_model.pt --split Test --out reproduced/test_predictions.csv --device cuda --image-batch 16 --batch 4 --workers 0 --threads 4
```

If a machine has less free VRAM, the existing README's batch-2 option is available; it was not the configuration of this complete independent check. A CPU run of the complete dataset and a fresh end-to-end retraining were not performed in this check. Retraining requires the original pipeline's larger compute budget and downloads pinned image-only pretrained weights; inference from final_model.pt is offline.
'''
    (GROUP/'code/REPRODUCIBILITY.md').write_text(notes,encoding='utf-8')
    for part in ['code','model']:
        file=GROUP/part/'README.md'
        original=file.read_text(encoding='utf-8')
        link='REPRODUCIBILITY.md' if part=='code' else '../code/REPRODUCIBILITY.md'
        file.write_text(original+f'\n## Independent verification\n\nSee [{"the independent inference check"}]({link}) for the complete Windows/laptop results, smaller-GPU commands, and the remaining Test-caption differences. The reported original validation score and the independently reproduced score are distinguished there.\n',encoding='utf-8')
    shutil.copy2(BASE/'audit.json',DEST/'检查记录.json')
    print(GROUP)

if __name__=='__main__': main()
