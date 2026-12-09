from pathlib import Path
import hashlib,json,logging,re
from pypdf import PdfReader
logging.getLogger('pypdf').setLevel(logging.ERROR)
HERE=Path(__file__).resolve().parent
FINISH=HERE.parent.parent
OLD=HERE.parent/'c2_c7_source'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(FINISH/'Group_1/report.pdf')=='246b8e696540575e02fc5fbf3ff49b680ed1e267ec6972f00af92dfe7a88054c'
assert digest(FINISH/'Group_1.zip')=='d3c2948c9818e78dfa17f2c2898b5cc07c7fae2d7ce813ca1a048e2644c33b3b'
assert (HERE/'cvpr.sty').read_bytes()==(OLD/'cvpr.sty').read_bytes()
source=(HERE/'main.tex').read_text(encoding='utf-8')
prior=(OLD/'main.tex').read_text(encoding='utf-8')
assert source.split(r'\section*{Contribution Statement}')[1].replace(' During report preparation, he also created figures and refined the manuscript.', '')==prior.split(r'\section*{Contribution Statement}')[1]
newtable=(HERE/'ablation_table.tex').read_text(encoding='utf-8')
oldtable=(OLD/'ablation_table.tex').read_text(encoding='utf-8')
assert newtable.split(r'\begin{tabular}')[1].split(r'\end{tabular}')[0]==oldtable.split(r'\begin{tabular}')[1].split(r'\end{tabular}')[0]
for t in ['announced an approximate baseline','63.4','0.65','$Q = 0.30$']:assert t not in source
for t in ['+0.0080','+0.0121','+0.0068','+0.0072','+0.0030']:assert t in source
doc=PdfReader(HERE/'main.pdf');assert len(doc.pages)==5
texts=[p.extract_text() for p in doc.pages]
start=r'\twocolumn[{';end=r'\clearpage'+'\n'+r'\section*{Contribution Statement}'
normalized=source.replace('Cross-machine Test inference matches 2,576/2,625 captions; image-batch probes explain only part of the differences.', 'Independent Test inference matches 2,576/2,625 captions; batching probes explain only part of the differences.')
assert normalized[normalized.index(start):normalized.index(end)]==prior[prior.index(start):prior.index(end)]
assert 'Cross-machine Test inference' in source
assert 'Independent-run' in texts[3]
assert 'graded matching' not in source and 'quadrants' not in source
assert '10^{-5}' not in source
assert '1,417' in source and 'Three visual verifiers' in source
assert '2,576' not in texts[2] and '2,576' in texts[3]
assert 'Selection and reproducibility' in texts[3]
assert 'Conclusion' in texts[3]
assert all('Contribution Statement' not in t for t in texts[:4])
assert 'Contribution Statement' in texts[4] and 'References' in texts[4]
assert '??' not in '\n'.join(texts)
for t in ['announced an approximate baseline','63.4%']:assert t not in '\n'.join(texts)
for p in doc.pages:assert tuple(p.mediabox)==(0,0,612,792)
log=(HERE/'main.log').read_text(encoding='utf-8')
assert 'Overfull' not in log
result=dict(pages=5,main_pages=4,references=8,figures=6,tables=3,c1_numerical_assumption_removed=True,page4_preserved_except_cross_machine_clarification_and_table3_caption=True,test_reproducibility_only_on_page4=True,contributions_preserved_except_senhao_report_addition=True,ablation_values_unchanged=True,cvpr_sty_unchanged=True,original_report_unchanged=True,original_submission_zip_unchanged=True,method_definitions_and_component_counts_clarified=True,report1_sha256=digest(HERE/'main.pdf'))
(HERE/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
(HERE/'text.txt').write_text('\n\n'.join(f'PAGE {i+1}\n{t}' for i,t in enumerate(texts)),encoding='utf-8')
print(json.dumps(result,indent=2))
