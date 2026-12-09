#!/usr/bin/env python3
"""Report only the latest 1D simulation, refreshed every ten minutes."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT/'metrics/TTI_SPLIT_V8_STATUS.md'
DEFAULT_MANIFEST = ROOT/'metrics/prrlu_kbaseline_hard_v5_uniform_pass20_val32768_no_worsening.json'
TIMEZONE = ZoneInfo('Asia/Dubai')
TERMINAL = {'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED'}


def read_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def latest_manifest():
    pointer=read_json(ROOT/'metrics/plots/one_dimensional/latest_plots.json')
    name=pointer.get('pending_comparison_manifest') or pointer.get('latest_comparison_manifest')
    candidate=ROOT/name if name else DEFAULT_MANIFEST
    return candidate if candidate.exists() else DEFAULT_MANIFEST


def command(*args):
    return subprocess.run(args,text=True,capture_output=True,check=False).stdout.strip()


def job_status(job_id):
    line=command('squeue','-h','-j',str(job_id),'-o','%T|%M|%R')
    if line:
        state,elapsed,location=line.splitlines()[0].split('|',2)
        return {'state':state,'elapsed':elapsed,'location':location}
    lines=command('sacct','-n','-X','-j',str(job_id),'--format=State,Elapsed,ExitCode','-P').splitlines()
    if lines:
        state,elapsed,code=lines[0].strip().split('|',2)
        return {'state':state.rstrip('+').split()[0],'elapsed':elapsed,'location':f'exit {code}'}
    return {'state':'UNKNOWN','elapsed':'—','location':'not found'}


def duration(seconds):
    if seconds is None or not math.isfinite(seconds) or seconds<0:
        return 'pending more completed fits'
    minutes=max(1,round(seconds/60))
    days,minutes=divmod(minutes,1440)
    hours,minutes=divmod(minutes,60)
    return (f'{days}d ' if days else '')+(f'{hours}h ' if hours else '')+f'{minutes}m'


def scientific(value):
    return f'{value:.2e}' if isinstance(value,(int,float)) and math.isfinite(value) else '—'


def write_dashboard(output, manifest=None):
    path=manifest or latest_manifest()
    batch=read_json(path)
    job_id=str(batch['job_id'])
    state=job_status(job_id)
    now=datetime.now(TIMEZONE)
    target=batch['target_passes']
    levels=batch['target_levels']
    directory=ROOT/batch['collection_directory']
    total_passes=0
    total_attempts=0
    failed_seconds=0.
    entries=[]
    current=None
    latest=None
    hosts=set()
    for level in levels:
        level_dir=directory/f'M{level}'
        status=read_json(level_dir/'status.json')
        settings=read_json(level_dir/'configuration.json')
        passes=status.get('passes',0)
        attempts=status.get('attempts',0)
        last_path=level_dir/'attempts'/f'attempt{attempts:04d}.json'
        last=read_json(last_path) if attempts else {}
        total_passes+=passes
        total_attempts+=attempts
        failed_seconds+=status.get('construction_seconds_all_attempts',0.)-status.get('construction_seconds_passed',0.)
        if settings.get('execution_host'):
            hosts.add(settings['execution_host'])
        label='Done' if passes>=target else 'Waiting'
        if settings and passes<target and attempts>=settings['max_attempts']:
            label='Attempt limit'
        elif settings and passes<target:
            label='Running' if state['state'] in ('RUNNING','COMPLETING') else state['state'].title()
            if current is None:
                current=(level,passes,attempts,level_dir/'configuration.json')
        entries.append(f"| {level} | {passes}/{target} | {attempts} | {scientific(last.get('full_rmse'))} | {label} |")
        if last:
            stamp=last_path.stat().st_mtime
            if latest is None or stamp>latest[0]:
                latest=(stamp,level,last)
    worsening='disabled' if not batch['worsening_policy']['worsening_patience'] else 'enabled'
    lines=[
        '# Current 1D simulation','',
        f"Updated: {now.strftime('%Y-%m-%d %H:%M %Z')} · refreshes every 10 minutes",'',
        f"**Job {job_id}: {state['state']}** · elapsed {state['elapsed']} · host {', '.join(sorted(hosts)) or state['location']}",'',
        f"Function: f · full-grid RMSE budget {batch['budgets'][0]:.0e} · validation points {batch['validation_size']:,}",
        f"Maximum sweeps: {batch['max_cross_sweeps']} · worsening stop {worsening} · {batch['cpus_per_task']} threads · {batch['memory_per_task']} memory",'',
        f"**Progress: {total_passes}/{target*len(levels)} passing fits**, from {total_attempts} completed attempts.",'',
        f"Attempts above the budget or with numerical failures: {total_attempts-total_passes}. "
        f"Their total construction time is {failed_seconds:,.1f} s.",'',
        '| M | Passes | Attempts | Last full RMSE | Status |',
        '|---:|---:|---:|---:|---|',
        *entries,'',
    ]
    if current and state['state'] in ('RUNNING','COMPLETING'):
        level,passes,attempts,configuration=current
        lines.append(f'Now: M={level}, attempt {attempts+1} in progress.')
        remaining=None
        if passes>=3:
            elapsed=max(0,now.timestamp()-configuration.stat().st_mtime)
            remaining=elapsed/passes*(target-passes)
        estimate=duration(remaining)
        if remaining is not None:
            finish=(now+timedelta(seconds=remaining)).strftime('%Y-%m-%d %H:%M %Z')
            estimate+=f' (about {finish}; observed pass rate)'
        lines.extend([f'ETA for this M: {estimate}.',''])
    if latest:
        _,level,row=latest
        lines.extend([f"Last finished fit at M={level}, attempt {row['attempt']}, took "
                      f"{row['time']:.2f} s and stopped after {row.get('sweeps','—')} sweeps "
                      f"({row.get('stop_reason',row['status'])}).",''])
    plot=ROOT/(batch['plot_stem']+'.png')
    if plot.exists():
        lines.append(f'[Updated comparison plot]({plot})')
    elif state['state'] in TERMINAL:
        lines.append('A complete comparison plot is unavailable. Completed attempts are saved in the run directory.')
    else:
        lines.append('Plots update automatically after every M reaches 20 full-grid passes.')
    lines.extend(['',f'[Run settings]({path.resolve()})',''])
    output.parent.mkdir(parents=True,exist_ok=True)
    fd,temporary=tempfile.mkstemp(prefix=f'.{output.name}.',dir=output.parent,text=True)
    try:
        with os.fdopen(fd,'w') as stream:
            stream.write('\n'.join(lines))
        os.replace(temporary,output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return state['state'] in TERMINAL


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--interval',type=int,default=600)
    args=parser.parse_args()
    if args.interval<60:
        parser.error('--interval must be at least 60 seconds')
    while True:
        terminal=write_dashboard(args.output.resolve(),args.manifest)
        if not args.watch or terminal:
            break
        time.sleep(args.interval)


if __name__=='__main__':
    main()
