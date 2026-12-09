"""Collect a requested number of full-grid passes, preserving every attempt."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from metrics.masks import prrlu_ttcross as cross
from metrics.masks.prrlu_distinct_initializations import (
    oracle, starting_pivot, make_full_reference, full_grid_errors)
from metrics.mutils import f_h3, ind_to_r_g

ATTEMPT_LIMIT_EXIT = 20


def derivative_oracle(indices, derivative):
    """Evaluate f_h3 or an autodiff derivative as a black-box sample oracle."""
    if derivative == 0:
        return oracle(indices)
    points = ind_to_r_g(indices, a=[0], b=[1], d=1, pdp=1)[:, 0]
    with torch.enable_grad():
        x = torch.as_tensor(points, dtype=torch.float64).detach().requires_grad_(True)
        values = f_h3(x)
        first, = torch.autograd.grad(
            values, x, grad_outputs=torch.ones_like(values),
            create_graph=derivative == 2)
        if derivative == 1:
            return first.detach().numpy()
        second, = torch.autograd.grad(
            first, x, grad_outputs=torch.ones_like(first))
        return second.detach().numpy()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value,stream,allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary,path)


def save_state(directory, rows, config):
    passed = [row for row in rows if row['meets_target']]
    status = {
        'level':config['level'], 'attempts':len(rows), 'passes':len(passed),
        'target_passes':config['target_passes'],
        'complete':len(passed)>=config['target_passes'],
        'construction_seconds_all_attempts':sum(row['time'] for row in rows),
        'construction_seconds_passed':sum(row['time'] for row in passed),
        'full_error_seconds':sum(row.get('full_error_seconds',0.) for row in rows),
        'numerical_failures':sum(row['status']=='numerical_failure' for row in rows),
    }
    atomic_json(directory/'status.json',status)
    temporary=directory/'attempts.jsonl.tmp'
    temporary.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
    os.replace(temporary,directory/'attempts.jsonl')
    print(json.dumps(status),flush=True)
    return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--level',type=int,required=True)
    parser.add_argument('--derivative',type=int,choices=(0,1,2),default=0)
    parser.add_argument('--target-passes',type=int,default=20)
    parser.add_argument('--max-attempts',type=int,default=250)
    parser.add_argument('--first-seed-repetition',type=int,default=61)
    parser.add_argument('--max-sweeps',type=int,default=100)
    parser.add_argument('--max-rank',type=int,help='Defaults to 1 + 2 * max-sweeps')
    parser.add_argument('--validation-size',type=int,default=4096)
    parser.add_argument('--target-rmse',type=float,default=1e-14)
    parser.add_argument('--worsening-patience',type=int,default=3,
                        help='Zero disables validation-error worsening stopping')
    parser.add_argument('--batch-size',type=int,default=262144)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    max_rank = args.max_rank if args.max_rank is not None else 1 + 2 * args.max_sweeps
    if min(args.level,args.target_passes,args.max_attempts,args.max_sweeps,
           args.validation_size,args.batch_size)<1:
        parser.error('Use positive levels, counts, and batch size')
    if max_rank < 5:
        parser.error('Use a max rank of at least 5 for the validation warmup')
    if args.worsening_patience<0 or not np.isfinite(args.target_rmse) or args.target_rmse<=0:
        parser.error('Use nonnegative worsening patience and a finite positive RMSE target')
    threads=int(os.environ.get('SLURM_CPUS_PER_TASK','1'))
    torch.set_num_threads(threads)
    torch.set_default_dtype(torch.float64)
    config={
        'level':args.level,'derivative_order':args.derivative,
        'target_passes':args.target_passes,
        'max_attempts':args.max_attempts,'target_rmse':args.target_rmse,
        'max_sweeps':args.max_sweeps,'max_rank':max_rank,
        'first_seed_repetition':args.first_seed_repetition,
        'initialization':'uniform_nonzero','validation_size':args.validation_size,
        'validation_seed':10000+1000*args.derivative+args.level,
        'validation_rmse_target':args.target_rmse,
        'worsening_patience':args.worsening_patience,'worsening_rtol':.01,'worsening_min_sweeps':5,
        'threads':threads,'openblas_threads':os.environ.get('OPENBLAS_NUM_THREADS'),
        'full_rmse_batch':args.batch_size,'returned_iterate':'last',
        'timing_definition':'initial pivot selection plus solver fit; full-grid checking excluded',
        'selection_policy':'First target_passes successes in trial order; retain every failed attempt',
        'solver_sha256':hashlib.sha256(Path(cross.__file__).read_bytes()).hexdigest(),
        'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'oracle_helper_sha256':hashlib.sha256(Path(__file__).with_name('prrlu_distinct_initializations.py').read_bytes()).hexdigest(),
        'execution_host':socket.gethostname(),
        'execution_backend':'slurm' if os.environ.get('SLURM_JOB_ID') else 'local',
        'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
        'cpu_affinity':sorted(os.sched_getaffinity(0)),
    }
    directory=args.output
    directory.mkdir(parents=True,exist_ok=True)
    attempts=directory/'attempts'
    attempts.mkdir(exist_ok=True)
    config_path=directory/'configuration.json'
    if config_path.exists():
        if json.loads(config_path.read_text())!=config:
            raise ValueError('Existing experiment configuration differs; use another output directory')
    else:
        atomic_json(config_path,config)
    rows=[json.loads(path.read_text()) for path in sorted(attempts.glob('attempt*.json'))]
    if [row['attempt'] for row in rows]!=list(range(1,len(rows)+1)):
        raise ValueError('Missing or duplicate saved attempts')
    used={tuple(row['initial_pivot']) for row in rows}
    if len(used)!=len(rows):
        raise ValueError('Initial pivots must be distinct within a level')
    status=save_state(directory,rows,config)
    if status['complete']:
        return
    level=args.level
    fit_oracle=lambda indices: derivative_oracle(indices,args.derivative)
    indices=np.random.default_rng(config['validation_seed']).integers(
        0,2,size=(config['validation_size'],level),dtype=np.int64)
    values=fit_oracle(indices)
    rms=float(np.linalg.norm(values)/np.sqrt(len(values)))
    reference=make_full_reference(level,args.batch_size,args.derivative)
    for attempt in range(len(rows)+1,args.max_attempts+1):
        seed=100000*(args.first_seed_repetition+attempt-1)+10*level+args.derivative
        started=perf_counter()
        initial,magnitude=starting_pivot(
            level,seed,used,'uniform_nonzero',oracle_fn=fit_oracle)
        initialization_seconds=perf_counter()-started
        row={
            'level':level,'derivative_order':args.derivative,
            'attempt':attempt,'training_seed':seed,
            'initial_pivot':initial,'initial_value_magnitude':magnitude,
            'initialization_seconds':initialization_seconds,
            'meets_target':False,'full_error_points':2**level,
            'returned_iterate':'last','reference_rms':rms,
            'validation_size':args.validation_size,'target_rmse':args.target_rmse,
            'worsening_patience':args.worsening_patience,
            'execution_host':config['execution_host'],
            'execution_backend':config['execution_backend'],
            'slurm_job_id':config['slurm_job_id'],
        }
        started=perf_counter()
        fit_seconds = None
        evaluated = None
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                result=cross.fit(
                    fit_oracle,[2]*level,initial_pivot=initial,seed=seed,dtype=np.float64,
                    max_rank=config['max_rank'],max_sweeps=args.max_sweeps,
                    rtol=0.,atol=0.,I_vld=indices,y_vld=values,e_vld=args.target_rmse/rms,
                    min_validation_rank=5,validation_size=0,
                    worsening_patience=args.worsening_patience or None,
                    worsening_rtol=.01,worsening_min_sweeps=5)
            fit_seconds=perf_counter()-started
            assert result.returned_iterate=='last'
            assert all(core.dtype==np.float64 for core in result.cores)
            validation_errors = [error for _,error in result.validation_history]
            validation_errors.append(result.relative_validation_error)
            if not np.isfinite(validation_errors).all():
                raise FloatingPointError('Nonfinite validation error')
            evaluated=perf_counter()
            error,linf=full_grid_errors(result.cores,reference,args.batch_size)
            evaluation_seconds=perf_counter()-evaluated
            if not np.isfinite(error) or not np.isfinite(linf):
                raise FloatingPointError('Nonfinite full-grid error')
            ranks=list(map(int,result.ranks))
            pivots=[{'sweep':p.sweep,'bond':p.bond,'prefix':p.prefix,'suffix':p.suffix,
                     'schur_value':float(p.schur_value)} for p in result.pivots]
            structural=[(p.sweep,p.bond,p.prefix,p.suffix) for p in result.pivots]
            meets_target=error<=args.target_rmse
            core_file=pivot_file=None
            if meets_target:
                core_path=attempts/f'cores{attempt:04d}.npz'
                temporary=core_path.with_suffix('.npz.tmp')
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream,**{f'core{k}':g for k,g in enumerate(result.cores)})
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary,core_path)
                pivot_path=attempts/f'pivots{attempt:04d}.json'
                atomic_json(pivot_path,pivots)
                core_file=str(core_path.relative_to(directory))
                pivot_file=str(pivot_path.relative_to(directory))
            row.update({
                'status':'finite_final_TT','fit_seconds':fit_seconds,
                'time':initialization_seconds+fit_seconds,
                'full_error_seconds':evaluation_seconds,
                'full_rmse':error,'full_linf_error':linf,'meets_target':meets_target,
                'ranks':ranks,'rank_max':max(ranks),
                'erank':sum(2*a*b for a,b in zip(ranks[:-1],ranks[1:]))/2**level,
                'sweeps':result.sweeps,'stop_reason':result.stop_reason,
                'validation_rmse':result.relative_validation_error*rms,
                'validation_relative_error':result.relative_validation_error,
                'validation_relative_target':args.target_rmse/rms,
                'validation_history':result.validation_history,
                'fit_queries':result.unique_fit_queries,
                'artifacts_retained':meets_target,
                'core_file':core_file,'pivot_file':pivot_file,
                'pivot_trajectory_sha256':hashlib.sha256(json.dumps(structural).encode()).hexdigest(),
            })
            del result
        except (FloatingPointError,np.linalg.LinAlgError) as failure:
            elapsed = perf_counter() - started
            fit_seconds = elapsed if fit_seconds is None else fit_seconds
            row.update(status='numerical_failure',stop_reason='numerical_failure',
                       failure=str(failure),fit_seconds=fit_seconds,
                       time=initialization_seconds+fit_seconds,
                       full_error_seconds=perf_counter()-evaluated if evaluated is not None else 0.,
                       full_rmse=None)
        row['attempt_elapsed_seconds'] = initialization_seconds + perf_counter() - started
        atomic_json(attempts/f'attempt{attempt:04d}.json',row)
        rows.append(row)
        used.add(initial)
        status=save_state(directory,rows,config)
        if status['complete']:
            return
    print(f'M={level}: only {status["passes"]}/{args.target_passes} passes '
          f'after {args.max_attempts} attempts; all partial work retained', file=sys.stderr)
    raise SystemExit(ATTEMPT_LIMIT_EXIT)


if __name__=='__main__':
    main()
