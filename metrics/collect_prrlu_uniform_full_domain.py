"""Collect all final fits from the twenty-start, full-domain uniform batch."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics.masks.prrlu_distinct_initializations import summarize

MANIFEST = ROOT / 'metrics/prrlu_uniform_full_domain_f1e14_r20_v1.json'


def collect(manifest_path):
    manifest = json.loads(manifest_path.read_text())
    directory = ROOT / manifest['output_directory']
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.collection.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        rows, coverage = [], []
        for level in manifest['levels']:
            source = directory/f'M{level}/results.jsonl'
            group = []
            configuration = source.parent/'configuration.json'
            if configuration.exists():
                config = json.loads(configuration.read_text())
                if (config['levels'] != [level]
                        or config['trials_per_level'] != manifest['trials_per_level']
                        or config['validation_rmse_guide'] != manifest['target_rmse']
                        or config['initialization'] != 'uniform among 64 random nonzero probes'
                        or config['solver_sha256'] != manifest['solver_sha256']):
                    raise ValueError(f'Incompatible experiment configuration at {configuration}')
            if source.exists():
                content = source.read_bytes()
                complete = content[:content.rfind(b'\n')+1]
                group = [json.loads(line) for line in complete.splitlines() if line.strip()]
            if len({row['trial'] for row in group}) != len(group):
                raise ValueError(f'Duplicate trial at M={level}')
            if len({tuple(row['initial_pivot']) for row in group}) != len(group):
                raise ValueError(f'Duplicate initial pivot at M={level}')
            if len(group) > manifest['trials_per_level']:
                raise ValueError(f'Too many trials at M={level}')
            for original in group:
                if (original['level'] != level or original['returned_iterate'] != 'last'
                        or original['full_error_points'] != 2**level):
                    raise ValueError(f'Unexpected result metadata at {source}')
                row = dict(original)
                row['source_file'] = str(source.relative_to(ROOT))
                row['pivot_file'] = str(Path(f'M{level}')/row['pivot_file'])
                rows.append(row)
            coverage.append({'M':level, 'starts':len(group),
                             'target_starts':manifest['trials_per_level'],
                             'passes':sum(row['meets_target'] for row in group)})
        temporary = directory/'results.jsonl.tmp'
        temporary.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
        os.replace(temporary,directory/'results.jsonl')
        config = {
            'levels':manifest['levels'], 'trials_per_level':manifest['trials_per_level'],
            'target_rmse':manifest['target_rmse'], 'validation_rmse_guide':manifest['target_rmse'],
            'initialization':'uniform nonzero starts over the entire dyadic domain',
            'full_error_evaluation':'every grid point, reference and residuals evaluated in blocks',
            'selection_policy': ('Statistics and plotted points use only final full-grid RMSE passes.'
                                 if manifest.get('summary_selection') == 'passed' else
                                 'All final fits; no retry until success and no error-based exclusion'),
        }
        passing_only = manifest.get('summary_selection') == 'passed'
        summarize(directory,ROOT/manifest['plot_stem'],config, passing_only=passing_only)
        if passing_only:
            for level in manifest['levels']:
                source = directory/f'M{level}'
                if (source/'results.jsonl').exists():
                    summarize(source,ROOT/(manifest['plot_stem']+f'_M{level}'),
                              dict(config,levels=[level]),passing_only=True)
        status = {
            'complete':all(row['starts']==row['target_starts'] for row in coverage),
            'completed_starts':len(rows),
            'target_starts':len(manifest['levels'])*manifest['trials_per_level'],
            'summary_selection':'passed' if passing_only else 'all',
            'included_starts':sum(row['passes'] for row in coverage) if passing_only else len(rows),
            'coverage':coverage,
            'summary_csv':str((directory/'summary.csv').relative_to(ROOT)),
            'array_job_id':manifest.get('array_job_id'),
            'finalizer_job_id':manifest.get('finalizer_job_id'),
        }
        (directory/'status.json').write_text(json.dumps(status,indent=2)+'\n')
        with (directory/'coverage.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=coverage[0])
            writer.writeheader()
            writer.writerows(coverage)
        print(json.dumps(status),flush=True)
        return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=MANIFEST)
    parser.add_argument('--require-complete',action='store_true')
    args=parser.parse_args()
    status=collect(args.manifest)
    if args.require_complete and not status['complete']:
        raise SystemExit('Some declared starts are missing; partial results and coverage were retained.')


if __name__=='__main__':
    main()
