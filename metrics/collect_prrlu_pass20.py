"""Export twenty full-grid function passes and update the general K comparison."""

import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from metrics.masks.prrlu_collect_passes import atomic_json
from metrics.masks.prrlu_distinct_initializations import summarize

MANIFEST=ROOT/'metrics/prrlu_kbaseline_hard_v4_uniform_pass20.json'


def write_jsonl(path, rows):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
    os.replace(temporary,path)


def update_latest_plots(path, manifest, hosts):
    pointer=ROOT/'metrics/plots/one_dimensional/latest_plots.json'
    latest=json.loads(pointer.read_text()) if pointer.exists() else {}
    figures=[]
    for key in ('plot_stem','total_time_plot_stem','rank_plot_stem','passing_error_plot_stem'):
        stem=manifest[key]
        pdf=stem+'.pdf'
        if not (ROOT/pdf).is_file():
            raise ValueError(f'Cannot select missing plot: {pdf}')
        figures.append({'pdf':pdf,'comparison':True})
    retained=[{'pdf':item['pdf']} for item in latest.get('retained_figures',[])
              if not item.get('comparison') and '/prrlu_vs_k/' not in item['pdf']]
    latest.update({
        'updated_at':datetime.now(ZoneInfo('Asia/Dubai')).isoformat(),
        'default_plot':manifest['plot_stem']+'.pdf',
        'latest_comparison_manifest':str(path.resolve().relative_to(ROOT)),
        'retained_figures':retained+figures,'figure_count':len(retained)+len(figures),
        'comparison_coverage':f"Function: {manifest['target_passes']} full-grid passes per level, "
            f"RMSE <= {manifest['budgets'][0]:.0e}, {manifest['validation_size']:,} validation points, "
            'worsening stopping disabled; saved v3 derivative and K measurements reused.',
        'function_execution_hosts':sorted(hosts),
    })
    latest.pop('pending_comparison_manifest',None)
    latest.pop('pending_comparison_job_id',None)
    atomic_json(pointer,latest)


def normalize(row, ordinal, directory, manifest):
    level=row['level']
    method=manifest.get('target_method','cross')
    derivative_order=manifest.get('target_derivative_order',0)
    budget_index=manifest.get('target_budget_index',derivative_order)
    budget=manifest['budgets'][budget_index]
    if row.get('derivative_order',0)!=derivative_order:
        raise ValueError('Accepted row has the wrong derivative order')
    if not row['meets_target'] or row['full_rmse']>budget:
        raise ValueError('Cannot export a failed full-grid fit')
    ranks=row['ranks']
    if (len(ranks)!=level+1 or ranks[0]!=1 or ranks[-1]!=1
            or min(ranks)<1 or max(ranks)!=row['rank_max']):
        raise ValueError('Invalid accepted TT ranks')
    for key in ('core_file','pivot_file'):
        if not (directory/row[key]).exists():
            raise ValueError(f'Missing accepted artifact: {row[key]}')
    return {
        'benchmark_version':manifest.get('benchmark_version','prrlu_uniform_pass20_hard_v4'),
        'experiment':manifest['experiment_family'],
        'experiment_family':manifest['experiment_family'],
        'run_group':'prrlu','cross_backend':'prrlu','budget_profile':'hard',
        'reference_baseline':'six_tap_K','rep':ordinal,'scale':level,'method':method,
        'derivative_order':derivative_order,
        'source_attempt':row['attempt'],'cross_initial_seed':row['training_seed'],
        'initial_pivot':row['initial_pivot'],
        'pivot_trajectory_sha256':row['pivot_trajectory_sha256'],
        'source_checkpoint':str((directory/'attempts'/f"attempt{row['attempt']:04d}.json").relative_to(ROOT)),
        'source_core_file':str((directory/row['core_file']).relative_to(ROOT)),
        'source_pivot_file':str((directory/row['pivot_file']).relative_to(ROOT)),
        'source_threads':manifest['cpus_per_task'],'initialization':'uniform_nonzero',
        'execution_host':row.get('execution_host'),
        'execution_backend':row.get('execution_backend'),
        'slurm_job_id':row.get('slurm_job_id'),
        'accuracy_budget':budget,'accuracy_met':True,
        'error':row['full_rmse'],'linf_error':row['full_linf_error'],'serror':0.,
        'error_metric':'uniform_full_rmse','error_points':row['full_error_points'],
        'time':row['time'],'fit_seconds':row['fit_seconds'],
        'initialization_seconds':row['initialization_seconds'],
        'ranks':ranks,'rmax':row['rank_max'],'erank':row['erank'],
        'cross_stop':row['stop_reason'],'cross_sweeps':row['sweeps'],
        'validation_size':row.get('validation_size',manifest['validation_size']),
        'validation_relative_target':row['validation_relative_target'],
        'validation_relative_error':row['validation_relative_error'],
        'validation_rmse':row['validation_rmse'],'validation_history':row['validation_history'],
        'validation_target_reached':row['stop_reason']=='e_vld',
        'sweep_limit_reached':row['stop_reason'] in ('sweep_limit','nswp'),
        'sweep_policy':'capped','sweep_cap':manifest['max_cross_sweeps'],
        'core_dtype':'float64','fit_queries':row['fit_queries'],
        'returned_iterate':'last','final_global_round_count':0,
        'convergence_status':'full_grid_target_passed',
        'three_cross_total_time':None,'tti_timings':{},
        **manifest['worsening_policy'],
    }


def collect(path, make_plots):
    manifest=json.loads(path.read_text())
    method=manifest.get('target_method','cross')
    derivative_order=manifest.get('target_derivative_order',0)
    budget_index=manifest.get('target_budget_index',derivative_order)
    budget=manifest['budgets'][budget_index]
    root=ROOT/manifest['collection_directory']
    source_root=ROOT/manifest.get('source_collection_directory',manifest['collection_directory'])
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.collection.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        costs,selected,diagnostics=[],[],[]
        all_attempts=[]
        execution_hosts=set()
        affinities=set()
        for level in manifest['target_levels']:
            override=manifest.get('level_collection_directories',{}).get(str(level))
            directory=ROOT/override if override else source_root/f'M{level}'
            configuration=directory/'configuration.json'
            if configuration.exists():
                cfg=json.loads(configuration.read_text())
                if (cfg['threads']!=manifest['cpus_per_task']
                        or cfg['solver_sha256']!=manifest['solver_sha256']
                        or cfg['target_passes']!=manifest['target_passes']
                        or cfg['target_rmse']!=budget
                        or cfg.get('derivative_order',0)!=derivative_order
                        or cfg['validation_size']!=manifest['validation_size']
                        or cfg['max_sweeps']!=manifest['max_cross_sweeps']
                        or cfg['max_rank']!=manifest['max_cross_rank']
                        or any(cfg.get(key)!=value for key,value in manifest['worsening_policy'].items())):
                    raise ValueError(f'Incompatible worker configuration at M={level}')
                if cfg.get('execution_host'):
                    execution_hosts.add(cfg['execution_host'])
                if cfg.get('cpu_affinity'):
                    affinities.add(tuple(cfg['cpu_affinity']))
                worker_settings=dict(manifest.get('strict_worker_settings',{}))
                worker_settings.update(manifest.get('level_worker_settings',{}).get(str(level),{}))
                if any(cfg.get(key)!=value for key,value in worker_settings.items()):
                    raise ValueError(f'Worker settings differ from the requested criteria at M={level}')
            rows=[json.loads(item.read_text())
                  for item in sorted((directory/'attempts').glob('attempt*.json'))]
            if [row['attempt'] for row in rows]!=list(range(1,len(rows)+1)):
                raise ValueError(f'Nonconsecutive attempt checkpoints at M={level}')
            if len({tuple(row['initial_pivot']) for row in rows})!=len(rows):
                raise ValueError(f'Repeated initial pivot at M={level}')
            if manifest.get('all_attempts_file'):
                for row in rows:
                    checkpoint = directory/'attempts'/f"attempt{row['attempt']:04d}.json"
                    all_attempts.append(dict(row,source_checkpoint=str(checkpoint.relative_to(ROOT))))
            passed=[row for row in rows if row['meets_target']]
            if len(passed)>manifest['target_passes']:
                raise ValueError(f'Too many passes at M={level}')
            for ordinal,row in enumerate(passed,1):
                normalized=normalize(row,ordinal,directory,manifest)
                normalized.update(manifest.get('level_execution',{}).get(str(level),{}))
                selected.append(normalized)
                diagnostics.append(dict(row,trial=row['attempt']))
            errors=np.asarray([row['full_rmse'] for row in passed],dtype=float)
            total=sum(row['time'] for row in rows)
            accepted=sum(row['time'] for row in passed)
            costs.append({
                'M':level,'attempts':len(rows),'passes':len(passed),
                'target_passes':manifest['target_passes'],
                'missing':max(0,manifest['target_passes']-len(passed)),
                'failed_attempts':len(rows)-len(passed),
                'numerical_failures':sum(row['status']=='numerical_failure' for row in rows),
                'uncapped_attempts':sum(row['status']=='finite_final_TT'
                                        and row['stop_reason'] not in ('sweep_limit','nswp','rank_cap')
                                        for row in rows),
                'capped_attempts':sum(row.get('stop_reason') in ('sweep_limit','nswp','rank_cap')
                                      for row in rows),
                'mean_passed_rmse':float(errors.mean()) if len(errors) else None,
                'sem_passed_rmse':float(errors.std(ddof=1)/np.sqrt(len(errors))) if len(errors)>1 else 0.,
                'construction_seconds_all_attempts':total,
                'construction_seconds_accepted':accepted,
                'construction_seconds_failed':total-accepted,
                'mean_accepted_construction_seconds':accepted/len(passed) if passed else None,
                'amortized_construction_seconds_per_pass':total/len(passed) if passed else None,
                'full_error_seconds':sum(row.get('full_error_seconds',0.) for row in rows),
            })
        if manifest.get('require_single_execution_host') and len(execution_hosts)>1:
            raise ValueError(f'Function timings mix execution hosts: {sorted(execution_hosts)}')
        if manifest.get('require_same_cpu_affinity') and len(affinities)>1:
            raise ValueError('Function timings use different CPU affinity masks')
        write_jsonl(ROOT/manifest['method_sources'][method]['file'],selected)
        write_jsonl(root/'results.jsonl',diagnostics)
        if manifest.get('all_attempts_file'):
            write_jsonl(ROOT/manifest['all_attempts_file'],all_attempts)
        with (ROOT/manifest['collection_cost_csv']).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=costs[0])
            writer.writeheader()
            writer.writerows(costs)
        complete=all(row['missing']==0 for row in costs)
        status={
            'complete':complete,'method':method,'derivative_order':derivative_order,
            'accepted_fits':len(selected),
            'target_fits':manifest['target_passes']*len(manifest['target_levels']),
            'total_attempts':sum(row['attempts'] for row in costs),'coverage':costs,
            'job_id':manifest.get('job_id'),'finalizer_job_id':manifest.get('finalizer_job_id'),
            'statistics_population':'First 20 actual full-grid passes per dimension',
            'time_population':'Accepted construction times; all failed-attempt costs retained separately',
            'source_collection_directory':str(source_root.relative_to(ROOT)),
            'level_collection_directories':manifest.get('level_collection_directories',{}),
            'level_execution':manifest.get('level_execution',{}),
            'function_execution_hosts':sorted(execution_hosts),
        }
        if method == 'cross':
            status['accepted_function_fits']=len(selected)
            status['target_function_fits']=manifest['target_passes']*len(manifest['target_levels'])
        atomic_json(root/'status.json',status)
        if make_plots:
            summarize(root,ROOT/manifest['passing_error_plot_stem'],
                      {'levels':manifest['target_levels'],'target_rmse':budget,
                       'trials_per_level':manifest['target_passes'],
                       'selection_policy':'First 20 full-grid passing starts at each level'},passing_only=True)
        print(json.dumps(status),flush=True)
        if make_plots:
            if not complete:
                raise SystemExit('Twenty passes are not yet available at every level; partial results retained.')
            subprocess.run([sys.executable,str(ROOT/'metrics/plot_prrlu_kbaseline.py'),
                            '--manifest',str(path),'--no-tex'],check=True,cwd=ROOT)
            if manifest.get('update_latest_plots'):
                update_latest_plots(path,manifest,execution_hosts)
        return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=MANIFEST)
    parser.add_argument('--plot',action='store_true')
    args=parser.parse_args()
    collect(args.manifest,args.plot)


if __name__=='__main__':
    main()
