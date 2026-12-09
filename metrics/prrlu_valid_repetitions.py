"""Collect twenty complete, converged, full-RMSE-valid triples per level."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('cross', 'd cross', 'dd cross')


def valid_row(config, row):
    if row.get('method') not in METHODS:
        return False
    budget = config['budgets'][METHODS.index(row['method'])]
    return (
        row.get('experiment_family') == config['experiment_family']
        and row.get('cross_stop') == 'e_vld'
        and row.get('validation_target_reached') is True
        and row.get('accuracy_met') is True
        and row.get('accuracy_budget') == budget
        and row.get('sweep_cap') == config['max_cross_sweeps']
        and row.get('error_metric') == 'uniform_full_rmse'
        and row.get('error_points') == 2**row['scale']
        and all(math.isfinite(float(row[k])) and float(row[k]) >= 0
                for k in ('error','time','erank'))
        and row['error'] <= budget
        and row['validation_relative_error'] <= row['validation_relative_target'])


def read_rows(config):
    records = {}
    for name in config['cross_files']:
        path = ROOT/name
        if not path.exists():
            continue
        lines = path.read_text().splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines)-1:
                    continue  # A live upstream job may be appending this line.
                raise
            key = row['rep'],row['scale'],row['method']
            if key in records:
                raise ValueError(f'Duplicate repetition/level/method: {key}')
            records[key] = row
    return list(records.values())


def valid_blocks(config, rows):
    grouped = defaultdict(dict)
    for row in rows:
        if row['scale'] not in config['target_levels']:
            continue
        key = row['scale'],row['rep']
        if row['method'] in grouped[key]:
            raise ValueError(f'Duplicate method in block {key}')
        grouped[key][row['method']] = row
    result = {level:[] for level in config['target_levels']}
    for (level,rep), block in sorted(grouped.items()):
        if set(block) == set(METHODS) and all(valid_row(config,r) for r in block.values()):
            result[level].append((rep,block))
    return result


def selected_rows(config, rows):
    target = config['valid_repetitions']
    return [block[method] for blocks in valid_blocks(config,rows).values()
            for rep,block in blocks[:target] for method in METHODS]


def coverage(config, rows):
    blocks = valid_blocks(config,rows)
    target = config['valid_repetitions']
    return [{'scale':level, 'valid':len(blocks[level]),
             'selected':min(target,len(blocks[level])),
             'missing':max(0,target-len(blocks[level]))}
            for level in config['target_levels']]


def progress_markdown():
    lines = ['## Twenty valid repetitions per level', '',
             'A valid event contains all three converged fits, each meeting its measured full-RMSE budget. '
             'Strict-success collection was stopped at the user\'s request; thresholds are now indicative and convergence is being diagnosed.', '',
             '| Batch | Replacement job | Collection status | Level | Valid triples | Missing |',
             '|---|---|---|---:|---:|---:|']
    paths = sorted((ROOT/'metrics').glob('prrlu_k_valid20_v*.json'))
    if not paths:
        return []
    for path in paths:
        config = json.loads(path.read_text())
        for item in coverage(config,read_rows(config)):
            lines.append(f"| {config['batch_label']} | {config.get('job_id') or 'not submitted'} | "
                         f"{config.get('collection_status','collecting')} | "
                         f"{item['scale']} | {item['selected']}/{config['valid_repetitions']} | {item['missing']} |")
    return lines+['']


def run(config, manifest):
    if config.get('collection_status') == 'stopped_by_user':
        raise SystemExit('Strict-success collection was stopped; use the bounded convergence diagnostic.')
    while True:
        rows = read_rows(config)
        status = coverage(config,rows)
        print(json.dumps({'coverage':status}),flush=True)
        if all(item['missing']==0 for item in status):
            subprocess.run([sys.executable,str(ROOT/'metrics/plot_prrlu_kbaseline.py'),
                            '--manifest',str(manifest),'--no-tex'],check=True,cwd=ROOT)
            return
        # Round-robin over deficient levels: a difficult coarse level must not
        # prevent the other levels from reaching twenty valid repetitions.
        for level in config['target_levels']:
            rows = read_rows(config)
            if len(valid_blocks(config,rows)[level]) >= config['valid_repetitions']:
                continue
            rep = max([config['original_repetitions']]+[r['rep'] for r in rows])+1
            env = dict(os.environ)
            env.update({
                'QTT_RUN_GROUP':'prrlu', 'QTT_CROSS_BACKEND':'prrlu',
                'QTT_EXPERIMENT_FAMILY':config['experiment_family'],
                'QTT_REFERENCE_BASELINE':'six_tap_K',
                'QTT_EXPERIMENT_TAG':config['repair_tag'], 'QTT_BUDGET_PROFILE':'hard',
                'QTT_BUDGET_F':str(config['budgets'][0]),
                'QTT_BUDGET_D':str(config['budgets'][1]),
                'QTT_BUDGET_DD':str(config['budgets'][2]),
                'QTT_ERROR_METRIC':'full_rmse', 'QTT_REPS':'1', 'QTT_REP_START':str(rep),
                'QTT_P_COARSE':str(config['coarse_level']),
                'QTT_P_FINAL':str(max(config['target_levels'])), 'QTT_TARGET_LEVELS':str(level),
                'QTT_UNLIMITED_SWEEPS':'0', 'QTT_MAX_SWEEPS':str(config['max_cross_sweeps']),
                'QTT_VALIDATION_ORDER_ONLY':'0', 'QTT_VALIDATION_SIZE':str(config['validation_size']),
                'QTT_FULL_RMSE_BATCH':'262144', 'PYTHONUNBUFFERED':'1',
            })
            print(f'Replacement event: level {level}, fresh repetition/seed {rep}',flush=True)
            subprocess.run([sys.executable,str(ROOT/'metrics/masks/1d_metrics_ed.py')],
                            env=env,cwd=ROOT,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--audit',action='store_true')
    args = parser.parse_args()
    config = json.loads(args.manifest.read_text())
    if args.audit:
        print(json.dumps(coverage(config,read_rows(config)),indent=2))
    else:
        run(config,args.manifest.resolve())


if __name__=='__main__':
    main()
