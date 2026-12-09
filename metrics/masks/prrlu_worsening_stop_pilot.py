"""Check the worsening stop, reporting/storing only the last TT per fit."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchtt

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from metrics.mutils import f_h3,ind_to_r_g
from metrics.masks.prrlu_ttcross import fit

DATA=ROOT/'metrics/data/masks/pilots/prrlu_worsening_stop_v1'
PLOTS=ROOT/'metrics/plots/one_dimensional/prrlu_vs_k/diagnostics'
POLICY={'worsening_patience':3,'worsening_rtol':.01,'worsening_min_sweeps':5}


def run(level):
    DATA.mkdir(parents=True,exist_ok=True)
    stem=DATA/f'p{level}'
    if stem.with_suffix('.json').exists():raise FileExistsError(stem)
    count=128 if level==6 else 4096
    seed=100_000+10*level
    iv=np.random.default_rng(10_000+level).integers(0,2,size=(count,level),dtype=np.int64)
    def oracle(indices):
        points=ind_to_r_g(indices,a=[0],b=[1],d=1,pdp=1)[:,0]
        return f_h3(torch.tensor(points,dtype=torch.float64)).numpy()
    yv=oracle(iv)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
    started=perf_counter()
    result=fit(oracle,[2]*level,max_sweeps=100,max_rank=201,rtol=0.,atol=0.,
               seed=seed,dtype=np.float64,I_vld=iv,y_vld=yv,e_vld=0.,
               min_validation_rank=5,validation_size=0,log=True,**POLICY)
    fit_time=perf_counter()-started
    # Evaluate and store the returned final TT. No best-sweep TT is kept.
    with torch.no_grad():
        dense=torchtt.TT([torch.as_tensor(g) for g in result.cores]).full().reshape(-1)
        truth=f_h3(torch.arange(2**level,dtype=torch.float64)/2**level)
        full_rmse=float(torch.linalg.vector_norm(dense-truth)/np.sqrt(2**level))
    rms=float(np.linalg.norm(yv)/np.sqrt(len(yv)))
    summary={'level':level,'seed':seed,'stop':result.stop_reason,'sweeps':result.sweeps,
             'returned_iterate':result.returned_iterate,'returned_sweep':result.sweeps,
             'rank_max':max(result.ranks),'ranks':result.ranks,
             'validation_rmse':result.relative_validation_error*rms,'full_rmse':full_rmse,
             'tt_storage_bytes':sum(g.nbytes for g in result.cores),
             'compression_percent':100*sum(g.size for g in result.cores)/2**level,
             'fit_seconds':fit_time,'fit_queries':result.unique_fit_queries,
             'tt_snapshots_kept':1,'stopping_state':'scalar reference and counter only',
             'worsening_increases':result.worsening_increases,**POLICY}
    trace=[{'sweep':sweep,'validation_rmse':error*rms,
            'rank_max':max(result.rank_history[sweep])}
           for sweep,error in result.validation_history]
    stem.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
    stem.with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in trace))
    np.savez(stem.with_suffix('.npz'),**{f'core{k}':g for k,g in enumerate(result.cores)})
    assert summary['returned_sweep']==trace[-1]['sweep']
    assert np.isclose(summary['validation_rmse'],trace[-1]['validation_rmse'],rtol=1e-12,atol=1e-30)
    print(json.dumps(summary),flush=True)
    return summary,trace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    summaries=[]
    levels=[6] if args.smoke else [19,21]
    fig,axes=plt.subplots(len(levels),2,figsize=(12,4*len(levels)),squeeze=False,layout='constrained')
    for q,level in enumerate(levels):
        summary,trace=run(level);summaries.append(summary)
        axes[q,0].semilogy([r['sweep'] for r in trace],[r['validation_rmse'] for r in trace],'.-',label='Validation RMSE')
        axes[q,0].scatter([summary['sweeps']],[summary['full_rmse']],marker='s',zorder=4,label='Last TT: full RMSE')
        axes[q,1].plot([r['sweep'] for r in trace],[r['rank_max'] for r in trace],'.-',label='Current rank')
        baseline=ROOT/f'metrics/data/masks/pilots/prrlu_convergence_v1/baseline_p{level}.jsonl'
        if baseline.exists():
            old=[json.loads(s) for s in baseline.read_text().splitlines()]
            axes[q,0].semilogy([r['sweep'] for r in old],[r['validation_rmse'] for r in old],color='0.6',linestyle='--',label='Previous 100-sweep trace')
            axes[q,1].plot([r['sweep'] for r in old],[r['rank_max'] for r in old],color='0.6',linestyle='--',label='Previous 100-sweep rank')
        axes[q,0].set_title(f'Level {level}: error at the last iterate')
        axes[q,1].set_title(f'Level {level}: rank growth')
        for axis in axes[q]:axis.set_xlabel('Sweep');axis.legend(fontsize=9)
    PLOTS.mkdir(parents=True,exist_ok=True)
    name='prrlu_worsening_stop_smoke' if args.smoke else 'prrlu_worsening_stop_v1'
    for ext in ('.png','.pdf'):fig.savefig(PLOTS/(name+ext),dpi=170)
    plt.close(fig)
    lines=['# Worsening-stop pilot','',
           'After five warm-up sweeps, stop after three successive significant validation-error increases. '
           'A change greater than 1% is significant; smaller changes are ignored and a significant decrease resets the count. '
           'Return the current TT. Only scalar traces and the final TT are stored; there is no rollback.', '',
           '| Level | Stop | Last sweep | Final full RMSE | Final max rank | TT storage (bytes) |',
           '|---|---|---:|---:|---:|---:|']
    for s in summaries:lines.append(f"| {s['level']} | {s['stop']} | {s['sweeps']} | {s['full_rmse']:.5e} | {s['rank_max']} | {s['tt_storage_bytes']} |")
    report='PRRLU_WORSENING_STOP_SMOKE.md' if args.smoke else 'PRRLU_WORSENING_STOP_PILOT.md'
    (ROOT/'metrics'/report).write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
