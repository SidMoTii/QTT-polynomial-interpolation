import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

base = Path('metrics/data/turbulence/fig6_rounding')
out = base/'matched_final_1e8'
def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))
native=read(out/'sampled_ensemble/centered_summary_by_M.csv')
cubic=read(out/'sampled_ensemble/cell_cubic_summary_by_M.csv')
capped=read(base/'capped_rank5_local/capped_rank5_repeat20.csv')
assert all(float(row['rounding_tolerance'])==1e-8 and int(row['seeds'])==20
           for row in native+cubic)
fig,(rank,div)=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
storage=rank.twinx()
for enc,name,color in [('interleaved','QTT-I · coarse cap 5','tab:blue'),('tucker','QTT-T','tab:green')]:
    results=(capped if enc=='interleaved' else [r for r in native if r['encoding']==enc])
    results=sorted(results,key=lambda row:int(row['M']))
    assert [int(r['M']) for r in results]==list(range(5,13))
    m=[int(r['M']) for r in results]
    def series(rows, field):
        return np.asarray([float(row[field]) for row in rows])
    rank.errorbar(m,series(results,'max_rank_after_mean'),yerr=series(results,'max_rank_after_sd'),
                  fmt='o--',color=color,ms=4,label=name)
    ratio=100*series(results,'mean_compression_after_mean')
    width=100*series(results,'mean_compression_after_sd')
    storage.plot(m,ratio,'s-',color=color,ms=4)
    storage.fill_between(m,np.maximum(ratio-width,ratio*.01),ratio+width,
                         color=color,alpha=.18,lw=0)
    rows=sorted((r for r in cubic if r['encoding']==enc),key=lambda row:int(row['M']))
    for stage,line,marker in [('before','--','o'),('after','-','s')]:
        stem=f'divergence_relative_{stage}'
        y=series(rows,stem+'_mean')
        sd=series(rows,stem+'_sd')
        div.plot(m,y,line,marker=marker,ms=4,color=color,label=f'{name} · {stage}')
        div.fill_between(m,np.maximum(y-sd,y*.01),y+sd,color=color,alpha=.2,lw=0)
rank.set(title='a. Maximum rank and compression',xlabel=r'$M$',ylabel='Maximum bond rank',xticks=[6,8,10,12])
rank.yaxis.set_major_locator(MaxNLocator(5,integer=True))
storage.set(yscale='log',ylabel='Stored parameters / grid entries (%)')
rank.legend(frameon=False,fontsize=8)
div.set(title='b. Before-and-after divergence',xlabel=r'$M$',ylabel=r'Normalized RMS divergence $\eta$',
        yscale='log',xticks=[6,8,10,12])
div.legend(frameon=False,fontsize=8)
fig.suptitle(r'Both encodings use a final rounding tolerance of $10^{-8}$')
fig.supxlabel('20 seeds per encoding and scale · Shading and rank error bars show one standard deviation',fontsize=9)
for ext in ('png','pdf'):
    fig.savefig(out/f'matched_final_rounding.{ext}',dpi=175)

