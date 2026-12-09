"""Render the current v8 comparisons without modifying benchmark JSONL files."""

from collections import Counter
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from html import escape
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics import plot_tti_budget_reset as comparison
from metrics import plot_total_three_function_time as total_time


SCALES = tuple(range(19, 29))
BOND_PROFILES = ROOT / 'metrics/data/masks/v8_bond_profiles_M28.json'


def snapshot_sources(data, directory):
    """Read each append-only source once, ignoring an unfinished final line."""
    snapshots, sources = {}, {}
    for path in sorted(data.glob('1d_function_ed_vld_reset_v8_split_*.jsonl')):
        with path.open('rb') as stream:
            content = stream.read()
            stat = os.fstat(stream.fileno())
        complete_end = content.rfind(b'\n') + 1
        complete = content[:complete_end]
        snapshot = directory / path.name
        snapshot.write_bytes(complete)
        os.utime(snapshot, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        snapshots[path.name] = snapshot
        sources[path.name] = {
            'file': str(path.relative_to(ROOT)),
            'bytes_collected': len(complete),
            'pending_tail_bytes': len(content)-len(complete),
            'sha256': hashlib.sha256(complete).hexdigest(),
        }
    return snapshots, sources


def audit(paths, target_repetitions):
    rows = [json.loads(line) for path in paths
            for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f'No complete records in {paths}')
    identities = {(r['experiment_family'], r['run_group'], r['cross_backend'],
                   r['budget_profile'], r['error_metric']) for r in rows}
    if len(identities) != 1:
        raise ValueError(f'Incompatible result shards: {paths}')
    methods = {r['method'] for r in rows}
    expected = (total_time.METHODS - total_time.CROSS_METHODS
                if rows[0]['run_group'] == 'tti' else total_time.CROSS_METHODS)
    if methods != expected:
        raise ValueError(f'Unexpected method set in {paths}: {methods}')
    if any(r['scale'] not in SCALES or not 1 <= r['rep'] <= target_repetitions
           for r in rows):
        raise ValueError(f'Repetition or level outside the configured target in {paths}')
    counts = Counter((r['method'], r['scale']) for r in rows)
    usable = Counter((r['method'], r['scale']) for r in rows
                     if r.get('cross_stop') not in comparison.CAPPED)
    blocks = Counter((r['rep'], r['scale']) for r in rows)
    keys = {(r['rep'], r['scale'], r['method']) for r in rows}
    if len(keys) != len(rows):
        raise ValueError(f'Duplicate repetition/level/method records across {paths}')
    complete_blocks = Counter(scale for (_, scale), count in blocks.items()
                              if count == len(expected))
    per_point = [{'method': method, 'scale': scale, 'saved': counts[method, scale],
                  'usable': usable[method, scale]}
                 for method in sorted(expected) for scale in SCALES]
    return {
        'files': [str(Path('metrics/data/masks') / path.name) for path in paths],
        'rows': len(rows), 'target_repetitions': target_repetitions,
        'repetitions_min': min(point['saved'] for point in per_point),
        'repetitions_max': max(point['saved'] for point in per_point),
        'usable_min': min(point['usable'] for point in per_point),
        'usable_max': max(point['usable'] for point in per_point),
        'complete': all(point['saved'] == target_repetitions for point in per_point),
        'complete_blocks_per_scale': {scale: complete_blocks[scale] for scale in SCALES},
        'capped_records': sum(r.get('cross_stop') in comparison.CAPPED for r in rows),
        'per_point': per_point,
    }


def coverage(info):
    return (f"{info['repetitions_min']}–{info['repetitions_max']} saved repetitions "
            f"per point (target {info['target_repetitions']}); "
            f"{info['usable_min']}–{info['usable_max']} usable after excluding "
            f"{info['capped_records']} sweep-capped rows.")


def invoke(module, args, reuse_existing=False):
    if reuse_existing:
        stem = Path(args[args.index('--output') + 1])
        exports = [stem.with_suffix(extension) for extension in ('.pdf', '.png')]
        dependencies = [Path(comparison.__file__), ROOT / 'metrics/split_1d_data.py']
        if module is total_time:
            dependencies.append(Path(total_time.__file__))
            exports.append(stem.parent / (stem.name + '_fits.csv'))
        else:
            dependencies.append(BOND_PROFILES)
        data_paths = [Path(args[index+1]) for index, arg in enumerate(args)
                      if arg == '--data']
        manifest_path = stem.parent / 'v8_plot_manifest.json'
        previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        known_sources = previous.get('source_files', {})
        # A source may append after collection but before a figure is saved.
        # Compare collected content rather than relying on export timestamps.
        same_inputs = (stem.name in {item['stem'] for item in previous.get('figures', [])}
                       and all(known_sources.get(path.name, {}).get('sha256')
                               == hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in data_paths))
        dependency_time = max(path.stat().st_mtime for path in dependencies)
        if same_inputs and all(path.exists() and path.stat().st_mtime >= dependency_time
                               for path in exports):
            print(f'Reusing current exports: {stem.name}', flush=True)
            return
    sys.argv = [module.__file__, *map(str, args)]
    module.main()


def render(options, snapshot_directory):
    data = ROOT / 'metrics/data/masks'
    plots = ROOT / 'metrics/plots/one_dimensional/v8'
    plots.mkdir(parents=True, exist_ok=True)
    snapshots, sources = snapshot_sources(data, snapshot_directory)
    collected_at = datetime.now(timezone.utc).isoformat()
    job_manifest = ROOT / 'cluster/masks/1d_split_v8_jobs.json'
    targets = json.loads(job_manifest.read_text()) if job_manifest.exists() else {}
    figures, inputs = [], {}

    def group_paths(group, profile, metric):
        prefix = f'1d_function_ed_vld_reset_v8_split_{group}_{profile}_{metric}_r'
        paths = [path for name, path in snapshots.items() if name.startswith(prefix)]
        if not paths:
            raise ValueError(f'No input shards for {group}/{profile}/{metric}')
        return paths

    for metric in ('fullrmse', 'sampled'):
        target = int(targets.get('full_rmse_repetitions_target' if metric == 'fullrmse'
                                 else 'sampled_repetitions_target', 20))
        shared = group_paths('tti', 'shared', metric)
        shared_info = audit(shared, target)
        inputs[f'tti/shared/{metric}'] = shared_info
        for profile in ('hard', 'loose'):
            cross_paths = []
            any_preview = not shared_info['complete']
            details = []
            for backend in ('maxvol', 'prrlu'):
                paths = group_paths(backend, profile, metric)
                info = audit(paths, target)
                inputs[f'{backend}/{profile}/{metric}'] = info
                preview = not info['complete'] or not shared_info['complete']
                any_preview |= preview
                cross_paths.extend(paths)
                details.append(f'{backend}: {coverage(info)}')
                suffix = '_preview' if preview else ''
                stem = plots / f'v8_{backend}_{profile}_{metric}{suffix}_3x4'
                args = ['--profile', profile, '--output', stem]
                for path in paths + shared:
                    args.extend(['--data', path])
                if preview:
                    args.append('--preview')
                print(f'Rendering {stem.name}: {coverage(info)}', flush=True)
                invoke(comparison, args, options.reuse_existing)
                figures.append({
                    'title': f'{backend} / {profile} / {metric}'
                             + (' (preview)' if preview else ''),
                    'stem': stem.name,
                    'coverage': f'{backend}: {coverage(info)} TTI: {coverage(shared_info)}',
                })
            suffix = '_preview' if any_preview else ''
            stem = plots / f'v8_combined_{profile}_{metric}{suffix}_3x4'
            args = ['--profile', profile, '--output', stem]
            for path in shared + cross_paths:
                args.extend(['--data', path])
            invoke(comparison, args, options.reuse_existing)
            all_details = ' '.join(details) + f' TTI: {coverage(shared_info)}'
            figures.append({
                'title': f'Maxvol + PRRLU / {profile} / {metric}'
                         + (' (preview)' if any_preview else ''),
                'stem': stem.name,
                'coverage': 'Both backends are shown separately; shared TTI '
                            'records are counted once. ' + all_details,
            })
            for time_scale in ('log', 'linear'):
                scale_suffix = '_linear' if time_scale == 'linear' else ''
                stem = plots / (f'v8_K_vs_cross_{profile}_{metric}_total_time'
                                f'{scale_suffix}')
                args = ['--profile', profile,
                        '--output', stem, '--k-only', '--time-scale', time_scale]
                for path in shared + cross_paths:
                    args.extend(['--data', path])
                if any_preview:
                    args.append('--preview')
                invoke(total_time, args, options.reuse_existing)
                figures.append({
                    'title': f'Total time: K vs both crosses / {profile} / {metric}'
                             f' / {time_scale} axis',
                    'stem': stem.name,
                    'fit': stem.name + '_fits.csv',
                    'coverage': 'K uses one shared coarse setup for all three outputs. '
                                'Cross totals sum three independent fits. '
                                'Lines fit T = a + b M in seconds to the per-level means; '
                                'a and b are printed inside each total-time plot. '
                                'Totals use complete paired cross/TTI blocks; capped '
                                'blocks are excluded. ' + all_details,
                })
    cards = []
    for item in figures:
        name = item['stem']
        cards.append(
            f'<article><h2>{escape(item["title"])}</h2>'
            f'<p>{escape(item["coverage"])}</p>'
            f'<p><a href="{name}.pdf">PDF</a> | <a href="{name}.png">PNG</a>'
            + (f' | <a href="{item["fit"]}">Fit coefficients</a>'
               if 'fit' in item else '') + '</p>'
            f'<a href="{name}.png"><img src="{name}.png" '
            f'alt="{escape(item["title"])}"></a></article>')
    html = ('<!doctype html><meta charset="utf-8"><title>1D benchmark plots</title>'
            '<style>body{font:16px system-ui;margin:2rem auto;max-width:1600px;'
            'padding:0 1rem}article{margin:3rem 0;border-top:1px solid #ccc}'
            'img{width:100%;height:auto}h2{font-size:1.2rem}</style>'
            '<h1>1D benchmark plots</h1>'
            f'<p>Results collected at {escape(collected_at)}. '
            '<a href="v8_repetition_coverage.csv">Repetition counts per point</a>.</p>'
            '<p>Function and first derivative: Keys and K. Second derivative: B3 and K. '
            'Compression: Keys for f and f\u2032; B3 for f\u2033, plus TT-cross. '
            'Insets show internal bond dimensions versus bond index at M=28, '
            'using reconstructed repetition 1. Compression is 100 times TT storage '
            'divided by dense storage. '
            'Error bars show mean ± standard error. Sweep-capped fits are excluded '
            'following the existing plotting policy.</p>' + ''.join(cards))
    (plots / 'v8_all_plots.html').write_text(html)
    bond_artifact = json.loads(BOND_PROFILES.read_text())
    (plots / 'v8_plot_manifest.json').write_text(json.dumps(
        {'collected_at': collected_at, 'source_files': sources,
         'inputs': inputs, 'figures': figures,
         'bond_profiles': {
             'file': str(BOND_PROFILES.relative_to(ROOT)),
             'scale': bond_artifact['scale'], 'rep': bond_artifact['rep'],
             'description': 'Representative reconstructed core ranks, not repetition averages.',
         }}, indent=2))
    with (plots / 'v8_repetition_coverage.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            'group', 'profile', 'metric', 'target', 'method', 'scale', 'saved', 'usable'))
        writer.writeheader()
        for key, info in inputs.items():
            group, profile, metric = key.split('/')
            for point in info['per_point']:
                writer.writerow({'group': group, 'profile': profile, 'metric': metric,
                                 'target': info['target_repetitions'], **point})
    with ZipFile(plots / 'v8_all_plots.zip', 'w', compression=ZIP_DEFLATED) as archive:
        for item in figures:
            for extension in ('.pdf', '.png'):
                path = plots / (item['stem'] + extension)
                archive.write(path, path.name)
            if 'fit' in item:
                path = plots / item['fit']
                archive.write(path, path.name)
        for name in ('v8_all_plots.html', 'v8_plot_manifest.json',
                     'v8_repetition_coverage.csv'):
            archive.write(plots / name, name)
        archive.write(BOND_PROFILES, BOND_PROFILES.name)
    if options.delete_previous:
        keep = {item['stem'] + extension for item in figures for extension in ('.pdf', '.png')}
        keep.update(item['fit'] for item in figures if 'fit' in item)
        old_export = re.compile(
            r'v8_(?:maxvol|prrlu|combined|K_vs_cross)_(?:hard|loose)_'
            r'(?:fullrmse|sampled)(?:_(?:preview|finished))?_'
            r'(?:3x4|total_time(?:_linear)?)(?:_fits)?\.(?:png|pdf|csv)$')
        deleted = []
        for directory in [plots, *plots.glob('.previous-v8-*')]:
            if not directory.is_dir():
                continue
            for path in directory.iterdir():
                if (path.is_file() and old_export.fullmatch(path.name)
                        and (directory != plots or path.name not in keep)):
                    path.unlink()
                    deleted.append(str(path.relative_to(plots)))
            if directory != plots and not any(directory.iterdir()):
                directory.rmdir()
        print(f'Deleted {len(deleted)} superseded plot exports: {deleted}', flush=True)
    print(f'Saved {plots / "v8_all_plots.html"}', flush=True)
    print(f'Packaged {len(figures)} figures in {plots / "v8_all_plots.zip"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-existing', action='store_true',
                        help='Reuse exports with matching input contents and current plotting code.')
    parser.add_argument('--delete-previous', action='store_true',
                        help='Delete superseded v8 plot exports after successful rendering.')
    options = parser.parse_args()
    with TemporaryDirectory(prefix='v8-plot-inputs-') as directory:
        render(options, Path(directory))


if __name__ == '__main__':
    main()
