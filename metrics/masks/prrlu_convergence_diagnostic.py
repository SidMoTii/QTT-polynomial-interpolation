"""Fixed-size prrLU convergence audit; no changes to production pivoting.

The validation threshold is a plotted guide, never a success/retry condition.
Instrumentation is confined to this process and returns the original values.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import lu_factor, lu_solve
import torch
import torchtt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from metrics.mutils import f_h3, ind_to_r_g
from metrics.masks import prrlu_ttcross as cross

DATA = ROOT/'metrics/data/masks/pilots/prrlu_convergence_v1'
PLOTS = ROOT/'metrics/plots/one_dimensional/prrlu_vs_k/diagnostics'
CASES = {
    'baseline_p19':(19,100,0.0),
    'baseline_p21':(21,100,0.0),
    'local_cutoff_p19':(19,100,1e-14),
    'smoke_p6':(6,8,0.0),
}
GUIDE = 5e-15


def clean(value):
    if isinstance(value,dict): return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean(v) for v in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value): return None
    if isinstance(value,np.generic): return value.item()
    return value


def run_case(name):
    p,limit,local_rtol = CASES[name]
    seed = 100_000+10*p  # Exact benchmark repetition-1 seed.
    nvalidation = 128 if p==6 else 4096
    nprobe = 256 if p==6 else 8192
    checkpoints = {1,3,8} if p==6 else {5,10,16,25,40,60,100}
    DATA.mkdir(parents=True,exist_ok=True)
    path = DATA/(name+'.jsonl')
    if path.exists(): raise FileExistsError(f'Preserve existing diagnostic: {path}')
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','1')))

    def oracle(indices):
        x = ind_to_r_g(indices,a=[0],b=[1],d=1,pdp=1)[:,0]
        return f_h3(torch.tensor(x,dtype=torch.float64)).numpy()

    rng = np.random.default_rng(10_000+p)
    iv = rng.integers(0,2,size=(nvalidation,p),dtype=np.int64)
    yv = oracle(iv)
    probes = np.random.default_rng(900_000+p).integers(0,2,size=(nprobe,p),dtype=np.int64)
    truth_probe = oracle(probes)
    with torch.no_grad(): truth_dense = f_h3(torch.arange(2**p,dtype=torch.float64)/2**p)
    original_evaluate,original_visit,original_init = cross.evaluate,cross._Bond.visit,cross._Oracle.__init__
    bonds,cache_owner,records = {},[],[]
    dirty = False
    local_max = 0.0
    added_min = np.inf
    diagnostic_time = 0.0
    best = {'rmse':np.inf,'cores':None,'sweep':None}
    started = perf_counter()

    def full_rmse(cores):
        with torch.no_grad():
            dense = torchtt.TT([torch.as_tensor(g) for g in cores]).full().reshape(-1)
            error = dense-truth_dense
            return float(torch.linalg.vector_norm(error)/np.sqrt(2**p))

    def capture_init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        cache_owner.append(self)

    def visit(self,*args,**kwargs):
        nonlocal dirty,local_max,added_min
        result = original_visit(self,*args,**kwargs)
        bonds[len(self.left[0])] = self
        dirty = True
        local_max = max(local_max,result[0])
        if result[1] is not None: added_min = min(added_min,abs(result[1][2]))
        return result

    def observe(cores,indices):
        nonlocal dirty,local_max,added_min,diagnostic_time
        prediction = original_evaluate(cores,indices)
        if not dirty or indices is not iv: return prediction
        callback_start = perf_counter()
        sweep = len(records)+1
        rmse = float(np.linalg.norm(prediction-yv)/np.sqrt(len(yv)))
        if rmse < best['rmse']:
            best.update(rmse=rmse,cores=[g.copy() for g in cores],sweep=sweep)
        row = {'sweep':sweep,'validation_rmse':rmse,
               'relative_validation_error':float(np.linalg.norm(prediction-yv)/np.linalg.norm(yv)),
               'ranks':[1]+[g.shape[2] for g in cores],
               'rank_max':max(g.shape[2] for g in cores),
               'max_local_schur_residual':local_max,
               'min_added_pivot':added_min,'fit_queries':len(cache_owner[0].cache),
               'pivot_cutoff':max(local_rtol,8*np.finfo(float).eps)*cache_owner[0].scale,
               'fit_seconds_excluding_diagnostics':perf_counter()-started-diagnostic_time}
        if sweep in checkpoints or not np.isfinite(added_min):
            measured = []
            fresh = []
            cache = cache_owner[0].cache
            def block(left,right):
                # Read only values already queried by the production fit.
                return np.asarray([cache[a+b] for a in left for b in right]).reshape(len(left),len(right))
            for k in range(1,p):
                bond = bonds[k]
                matrix = block(bond.left,bond.right)
                denom = max(np.linalg.norm(matrix,np.inf),np.finfo(float).tiny)
                factor_residual = np.linalg.norm(bond.L@bond.U-matrix,np.inf)/denom
                prefixes = bonds[k-1].left if k>1 else [()]
                local_rows = [prefix+(s,) for prefix in prefixes for s in (0,1)]
                local = block(local_rows,bond.right)
                core = cores[k-1].reshape(len(local_rows),bond.rank)
                core_residual = np.linalg.norm(core@matrix-local,np.inf)/max(np.linalg.norm(local,np.inf),np.finfo(float).tiny)
                measured.append({'bond':k,'condition':float(np.linalg.cond(matrix)),
                                 'factorization_relative_residual':float(factor_residual),
                                 'core_equation_relative_residual':float(core_residual),
                                 'L_max':float(np.abs(bond.L).max()),
                                 'U_growth':float(np.linalg.norm(bond.U,np.inf)/denom)})
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('error')
                        factors = lu_factor(matrix,check_finite=False)
                        rebuilt = lu_solve(factors,local.T,trans=1,check_finite=False).T
                    fresh.append(rebuilt.reshape(cores[k-1].shape))
                except (Warning,ValueError,np.linalg.LinAlgError) as error:
                    row['fresh_lu_error'] = str(error)
            row['bond_diagnostics'] = measured
            row['max_skeleton_condition'] = max(m['condition'] for m in measured)
            row['max_factorization_relative_residual'] = max(m['factorization_relative_residual'] for m in measured)
            row['max_core_equation_relative_residual'] = max(m['core_equation_relative_residual'] for m in measured)
            row['independent_probe_rmse'] = float(np.linalg.norm(original_evaluate(cores,probes)-truth_probe)/np.sqrt(len(probes)))
            row['full_rmse'] = full_rmse(cores)
            if len(fresh)==p-1:
                fresh.append(cores[-1].copy())
                row['fresh_lu_validation_rmse'] = float(np.linalg.norm(original_evaluate(fresh,iv)-yv)/np.sqrt(len(yv)))
                row['fresh_lu_full_rmse'] = full_rmse(fresh)
        records.append(clean(row))
        with path.open('a') as stream:
            stream.write(json.dumps(clean(row),allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
        print(name,'sweep',sweep,'rank',row['rank_max'],'validation RMSE',f'{rmse:.6e}',flush=True)
        dirty,local_max,added_min = False,0.0,np.inf
        diagnostic_time += perf_counter()-callback_start
        return prediction

    with patch.object(cross._Oracle,'__init__',capture_init),patch.object(cross._Bond,'visit',visit),patch.object(cross,'evaluate',observe):
        result = cross.fit(oracle,[2]*p,max_rank=1+2*limit,max_sweeps=limit,
                           rtol=local_rtol,atol=0.0,seed=seed,dtype=np.float64,
                           I_vld=iv,y_vld=yv,e_vld=0.0,min_validation_rank=5,
                           validation_size=0,log=False)
    assert len(records)==result.sweeps
    assert np.isclose(records[-1]['relative_validation_error'],result.relative_validation_error,rtol=1e-12,atol=1e-30)
    summary = {'case':name,'level':p,'seed':seed,'sweep_limit':limit,'local_pivot_rtol':local_rtol,
               'threshold_policy':'5e-15 is a guide only; validation stopping is disabled',
               'reference_rmse_guide':GUIDE,'stop':result.stop_reason,'sweeps':result.sweeps,
               'best_validation_sweep':best['sweep'],'best_validation_rmse':best['rmse'],
               'best_snapshot_full_rmse':full_rmse(best['cores']),
               'final_validation_rmse':records[-1]['validation_rmse'],
               'final_full_rmse':full_rmse(result.cores),
               'final_rank':max(result.ranks),'wall_seconds':perf_counter()-started,
               'diagnostic_seconds':diagnostic_time,
               'source_sha256':hashlib.sha256(Path(cross.__file__).read_bytes()).hexdigest(),
               'instrumentation':'Read-only wrappers around visits/evaluation; training pivots and triangular solves unchanged',
               'fresh_lu_comparison':'Same cached skeleton entries/pivots, freshly pivoted LU solves for diagnostics only'}
    path.with_suffix('.json').write_text(json.dumps(clean(summary),indent=2,allow_nan=False)+'\n')
    plot_case(name,records)
    print(json.dumps(summary),flush=True)
    return summary


def plot_case(name,rows):
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':11})
    fig,axes = plt.subplots(2,3,figsize=(15,8),layout='constrained')
    def draw(axis,key,label,log=True):
        values=[(r['sweep'],r[key]) for r in rows if r.get(key) is not None]
        if values:axis.plot(*zip(*values),'.-',label=label)
        if log:axis.set_yscale('log')
        axis.set_xlabel('Sweep')
    draw(axes[0,0],'validation_rmse','Validation')
    draw(axes[0,0],'independent_probe_rmse','Independent probes')
    draw(axes[0,0],'full_rmse','Full grid')
    draw(axes[0,0],'fresh_lu_full_rmse','Fresh LU, same pivots')
    axes[0,0].axhline(GUIDE,color='0.5',linestyle=':',label='Reference guide')
    axes[0,0].set_title('Absolute RMSE');axes[0,0].legend(fontsize=8)
    draw(axes[0,1],'rank_max','Maximum rank',False);axes[0,1].set_title('Rank growth')
    draw(axes[0,2],'max_skeleton_condition','Skeleton condition');axes[0,2].set_title('Largest skeleton condition number')
    draw(axes[1,0],'max_factorization_relative_residual','LU factorization')
    draw(axes[1,0],'max_core_equation_relative_residual','Core interpolation equation')
    axes[1,0].set_title('Relative backward residuals');axes[1,0].legend(fontsize=8)
    draw(axes[1,1],'min_added_pivot','Smallest added pivot')
    draw(axes[1,1],'pivot_cutoff','Pivot cutoff');axes[1,1].set_title('Pivot sizes');axes[1,1].legend(fontsize=8)
    draw(axes[1,2],'max_local_schur_residual','Local Schur residual');axes[1,2].set_title('Largest local residual')
    fig.suptitle(name+' — fixed sweep limit; threshold is indicative')
    PLOTS.mkdir(parents=True,exist_ok=True)
    for ext in ('.png','.pdf'):fig.savefig(PLOTS/('prrlu_convergence_v1_'+name+ext),dpi=170)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=CASES,action='append')
    args=parser.parse_args()
    summaries=[run_case(name) for name in (args.case or ['baseline_p19','baseline_p21','local_cutoff_p19'])]
    text=['# prrLU convergence diagnostic','',
          'Fixed-size audit. Validation thresholds are guides; there are no success-driven retries.', '',
          '| Case | Sweeps | Best validation sweep | Best full RMSE | Final full RMSE | Final rank |',
          '|---|---:|---:|---:|---:|---:|']
    for s in summaries:
        text.append(f"| {s['case']} | {s['sweeps']} | {s['best_validation_sweep']} | {s['best_snapshot_full_rmse']:.4e} | {s['final_full_rmse']:.4e} | {s['final_rank']} |")
    dest=ROOT/('metrics/PRRLU_CONVERGENCE_SMOKE.md' if args.case==['smoke_p6'] else 'metrics/PRRLU_CONVERGENCE_DIAGNOSTIC.md')
    dest.write_text('\n'.join(text)+'\n')


if __name__=='__main__':main()
