from pathlib import Path
HERE=Path(__file__).resolve().parent
p=HERE/'main.tex';s=p.read_text(encoding='utf-8')
old="The instructor announced an approximate baseline of $Q = 0.30$. The 15-point performance band requires $(P-Q)/(1-Q)>0.50$, or $P>(1+Q)/2$. This gives an estimated test threshold of 0.65. Substituting our validation mean gives a projected improvement of 63.4\\%. The actual band depends on the hidden test similarity $P$ and the instructor's exact baseline."
new="The course grades test performance using $R=(P-Q)/(1-Q)$, where $P$ is the hidden-test mean and $0<Q<1$ is the instructor's fixed baseline. The 15-point band requires $P>(1+Q)/2$. Neither the hidden-test score nor a confirmed numerical baseline is available to us, so validation performance alone cannot establish a numerical test threshold or a performance grade."
assert old in s;s=s.replace(old,new)
s=s.replace(r'\caption{\textbf{Overlapping regional views.} Colored squares mark the retained area of each full image. Overlap preserves evidence near quadrant boundaries.}',r'\caption{\textbf{Actual regional inputs.} Validation image 01456 after square resizing, with four crop boxes and their corresponding views. Each crop $\rightarrow224$ px $\rightarrow3\times3$ pooled tokens; full-frame features are retained.}')
s=s.replace('Shared model: epochs 24/32/24, lexical weight one.','Shared model: epochs 24/32/24, lexical weight one. Parentheses show reranking gains from displayed means.')
s=s.replace('Visual encoder and input&Beam&Reranked','Encoder / input&Beam&Reranked (gain)')
for old,new in [('DINOv2-S, 336 px&0.6686&0.6766','DINOv2-S, 336&0.6686&0.6766 (+0.0080)'),('DINOv2-B, 224 px&0.6687&0.6808','DINOv2-B, 224&0.6687&0.6808 (+0.0121)'),('DINOv2-B, 336 px&0.6832&0.6900','DINOv2-B, 336&0.6832&0.6900 (+0.0068)'),('DINOv2-B, 448 px&0.6782&0.6854','DINOv2-B, 448&0.6782&0.6854 (+0.0072)'),('Shared B, three resolutions&0.6958&0.6988','Shared B, 3 sizes&0.6958&0.6988 (+0.0030)')]:
    assert old in s;s=s.replace(old,new)
s=s.replace('First four rows: epoch 32, beam five, lexical weight two.','Input sizes are in pixels. First four rows: epoch 32, beam five, lexical weight two.')
# Explicit column separation gives the historical analysis and the new ablation separate reading paths.
s=s.replace(r'\input{ablation_table}',r'\newpage'+'\n'+r'\input{ablation_table}')
p.write_text(s,encoding='utf-8')
p=HERE/'ablation_table.tex';s=p.read_text(encoding='utf-8')
s=s.replace('We zero one final-ranking weight while keeping the candidate pool and trained components fixed. All 2,500 full-score captions match independent inference, isolating final selection rather than training or candidate generation.','Unlike the historical comparison in Figure~\\ref{fig:subgroups}, we zero one final-ranking weight while fixing candidates and trained components. All 2,500 baseline captions match independent inference.')
s=s.replace('Validation mean and change from the full score; no retraining.','Independent-run mean and change from the full score; no retraining.')
s=s.replace('Likelihood and concept removal cause the largest drops. Removing word match or denoising slightly raises the mean, but both paired 95\\% intervals include zero; the selected weights are not uniformly beneficial.','Likelihood and concept removal cause the largest drops. Removing word match or denoising slightly raises the mean, but paired 95\\% bootstrap intervals include zero. These weights are not uniformly beneficial.')
p.write_text(s,encoding='utf-8')
