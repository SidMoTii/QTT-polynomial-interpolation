"""Plot new prrLU metrics against cached six-tap K; never construct a K TT."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator, MaxNLocator, NullLocator, ScalarFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics.plot_tti_budget_reset import configure_style, exact_curves  # noqa: E402
from metrics.prrlu_valid_repetitions import selected_rows, valid_blocks  # noqa: E402

PREFIXES = ('', 'd ', 'dd ')
K_METHODS = tuple(prefix+'TTI K' for prefix in PREFIXES)
CROSS_METHODS = tuple(prefix+'cross' for prefix in PREFIXES)
CAPPED = {'sweep_limit', 'nswp', 'rank_cap'}
STYLES = {'prrlu': ('black', '--', 'o'), 'K': ('black', '-', 'o')}
LABELS = {'prrlu': 'TT-cross (prrLU)', 'K': r'$K_3$'}
ROW_COLORS = plt.cm.tab10.colors[:3]
COARSE_TTSVD_STYLE = {'color': '0.35', 'linestyle': 'none', 'marker': 'x',
                      'markersize': 8, 'markeredgewidth': 2}


def notebook_style(use_tex):
    """Match metrics/plotting.ipynb cell 9, with regular-weight titles."""
    configure_style()
    plt.rcParams.update({'text.usetex':use_tex, 'axes.titleweight':'normal',
                         'font.weight':'normal'})
    if not use_tex:
        # Bundled Computer Modern keeps compute-node output close to the
        # notebook even when that node lacks the external TeX font files.
        plt.rcParams.update({'font.serif':['cmr10'],
                             'axes.formatter.use_mathtext':True})


def power_ticks(axis):
    axis.set_yscale('log')
    axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1,)))
    axis.yaxis.set_major_formatter(LogFormatterMathtext(labelOnlyBase=True))
    axis.yaxis.set_minor_locator(NullLocator())


def family_handles():
    return [Line2D([0],[0],color='black',linestyle=STYLES[k][1],
                   linewidth=3.2,label=LABELS[k]) for k in ('K','prrlu')]


def read_records(paths, missing_ok=False):
    unique = {}
    for path in paths:
        path = Path(path)
        if missing_ok and not path.exists():
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid checkpoint at {path}:{number}') from exc
            key = row['rep'], row['scale'], row['method']
            if key in unique:
                raise ValueError(f'Duplicate checkpoint {key}')
            unique[key] = row
    return list(unique.values())


def load_inputs(config, cross_paths=None):
    n = config['repetitions']
    levels = config['target_levels']
    reference = [r for r in read_records(ROOT/p for p in config['baseline_files'])
                 if r['method'] in K_METHODS and 1 <= r['rep'] <= n
                 and r['scale'] in levels]
    expected = {(rep, level, method) for rep in range(1, n+1)
                for level in levels for method in K_METHODS}
    if {(r['rep'], r['scale'], r['method']) for r in reference} != expected:
        raise ValueError('Cached K data does not cover the requested pilot')
    if config.get('method_sources') and cross_paths is None:
        sources = config['method_sources']
        if config.get('cached_derivative_source_sha256'):
            for name in {sources[m]['file'] for m in CROSS_METHODS[1:]}:
                if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != config['cached_derivative_source_sha256']:
                    raise ValueError('Cached derivative source changed')
        by_file = {name:read_records([ROOT/name],missing_ok=True)
                   for name in {source['file'] for source in sources.values()}}
        cross = [row for method,source in sources.items()
                 for row in by_file[source['file']] if row['method']==method]
    else:
        paths = cross_paths or [ROOT/path for path in config.get(
            'cross_files',[chunk['file'] for chunk in config['chunks']])]
        cross = read_records(paths, missing_ok=True)
    for row in reference+cross:
        if row.get('error_metric') != 'uniform_full_rmse':
            raise ValueError('This experiment requires full uniform RMSE')
        if row['error_points'] != 2**row['scale']:
            raise ValueError('RMSE did not evaluate the complete target grid')
        if not all(np.isfinite(float(row[field])) for field in ('error', 'time', 'erank')):
            raise ValueError('Nonfinite checkpoint metric')
    for row in cross:
        source_family = config.get('method_sources',{}).get(row['method'],{}).get(
            'experiment_family',config['experiment_family'])
        if (row['experiment_family'] != source_family
                or row['run_group'] != 'prrlu'
                or row['method'] not in CROSS_METHODS
                or row['rep'] < 1
                or (not config.get('valid_repetitions') and row['rep'] > n)
                or row['scale'] not in levels):
            raise ValueError('Cross checkpoint belongs to another experiment')
        q = CROSS_METHODS.index(row['method'])
        if row['accuracy_budget'] != config['budgets'][q]:
            raise ValueError('Cross checkpoint has a different budget')
        source_policy=config.get('method_sources',{}).get(row['method'],{})
        if row.get('sweep_cap') != source_policy.get('max_cross_sweeps',config['max_cross_sweeps']):
            raise ValueError('Cross checkpoint has a different sweep cap')
        for key,value in source_policy.get('worsening_policy',config.get('worsening_policy',{})).items():
            if row.get(key) != value:
                raise ValueError(f'Cross checkpoint has a different {key}')
        expected_validation_size=source_policy.get('validation_size',config.get('validation_size'))
        if expected_validation_size is not None and row.get('validation_size')!=expected_validation_size:
            raise ValueError('Cross checkpoint has a different validation size')
        if config.get('returned_iterate') and row.get('returned_iterate') != config['returned_iterate']:
            raise ValueError('Cross checkpoint is not the requested returned iterate')
        ranks = row.get('ranks', [])
        if (len(ranks) != row['scale']+1 or ranks[0] != 1 or ranks[-1] != 1
                or min(ranks) < 1 or max(ranks) != row['rmax']):
            raise ValueError('New cross checkpoints must store valid bond ranks')
    for method, count in config.get('full_grid_pass_repetitions', {}).items():
        for level in levels:
            passed=[row for row in cross if row['method']==method and row['scale']==level]
            if (len(passed)!=count or any(row['error']>row['accuracy_budget'] for row in passed)
                    or len({tuple(row['initial_pivot']) for row in passed})!=count):
                raise ValueError(f'Expected {count} distinct full-grid passes for {method}, M={level}')
    if config.get('require_single_execution_host'):
        hosts={row.get('execution_host') for row in cross if row['method']=='cross'}
        if len(hosts)!=1 or None in hosts:
            raise ValueError(f'Function timings must use one recorded host: {hosts}')
    artifact = json.loads((ROOT/config['baseline_bond_profiles']).read_text())
    profiles = {r['method']: r for r in artifact['profiles']
                if r['cross_backend'] == 'tti' and r['method'] in K_METHODS}
    if set(profiles) != set(K_METHODS):
        raise ValueError('Cached K bond profiles are missing')
    for method, profile in profiles.items():
        source = next(r for r in reference if r['method'] == method
                      and r['scale'] == profile['scale'] and r['rep'] == profile['rep'])
        ranks = profile['ranks']
        storage = sum(2*a*b for a, b in zip(ranks[:-1], ranks[1:]))/2**source['scale']
        if (len(ranks) != source['scale']+1 or ranks[0] != 1 or ranks[-1] != 1
                or max(ranks) != source['rmax']
                or not np.isclose(storage, source['erank'], rtol=1e-12, atol=1e-16)):
            raise ValueError('Cached K ranks do not match the saved K metrics')
    return reference, cross, profiles


def reported_rows(config, cross):
    if config.get('valid_repetitions'):
        return selected_rows(config,cross)
    if config.get('include_all_final_iterates'):
        return list(cross)
    return [row for row in cross if row.get('cross_stop') not in CAPPED]


def coarse_ttsvd_mean(reference):
    """Average the single coarse TT-SVD recorded per benchmark repetition."""
    timings = {}
    for row in reference:
        rep = row['coarse_timing_rep']
        elapsed = float(row['tti_timings']['six_tap']['coarse_ttsvd_time'])
        if rep != row['rep'] or row['coarse_ttsvd_count_per_rep'] != 1:
            raise ValueError(f'Expected one shared coarse TT-SVD for repetition {rep}')
        if not np.isfinite(elapsed) or elapsed <= 0 or timings.setdefault(rep, elapsed) != elapsed:
            raise ValueError(f'Invalid or inconsistent coarse TT-SVD time for repetition {rep}')
    return float(np.mean(list(timings.values())))


def curve(rows, method, field, scale=1.0):
    groups = defaultdict(list)
    for row in rows:
        if row['method'] == method:
            groups[row['scale']].append(float(row[field])*scale)
    values = []
    for level, group in sorted(groups.items()):
        data = np.asarray(group)
        sem = data.std(ddof=1)/np.sqrt(len(data)) if len(data)>1 else 0.0
        values.append((level, float(data.mean()), float(sem)))
    return values


def draw_curve(axis, values, style, *, color=None, levels=None, markersize=4.0,
               linewidth=1.8, band_alpha=.16):
    if not values:
        return
    default_color, linestyle, marker = STYLES[style]
    color = color or default_color
    if levels is not None:
        lookup = {item[0]: item for item in values}
        # A missing accepted level stays a gap, without connecting across it.
        values = [lookup.get(level,(level,np.nan,np.nan)) for level in levels]
    points, mean, sem = np.asarray(values,dtype=float).T
    axis.fill_between(points,mean-sem,mean+sem,color=color,alpha=band_alpha,
                      linewidth=0,zorder=1)
    axis.plot(points,mean,color=color,linestyle=linestyle,marker=marker,
              linewidth=linewidth,markersize=markersize,zorder=2)


def draw_rank_profile(axis, rows, profile, method, color='black'):
    level = profile['scale']
    kranks = profile['ranks'][1:-1]
    axis.plot(range(1, level), kranks, color=color, linewidth=1.1)
    values = np.asarray([r['ranks'][1:-1] for r in rows
                         if r['method'] == method and r['scale'] == level])
    if values.size:
        median = np.median(values, axis=0)
        low, high = np.percentile(values, (25, 75), axis=0)
        axis.plot(range(1, level), median, color=color,
                  linestyle=STYLES['prrlu'][1], linewidth=1.1)
        axis.fill_between(range(1, level), low, high,
                          color=color, alpha=0.18)
    axis.set_xlim(1, level-1)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
    axis.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
    return len(values)


def save_figure(figure, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    figure.savefig(stem.with_suffix('.png'), dpi=190, bbox_inches='tight', facecolor='white')
    plt.close(figure)
    print(f'Saved {stem.with_suffix(".png")}', flush=True)


def render(config, reference, cross, profiles, stem, rank_stem, *, use_tex=True,
           first_row_only=False, coarse_ttsvd_time=None):
    usable = reported_rows(config,cross)
    notebook_style(use_tex)
    # Follow the notebook geometry, row colors, and legend. The last column is
    # compression with internal bond ranks inset; uncertainty is shaded SEM.
    derivatives = (0,) if first_row_only else (0, 1, 2)
    figure, axes = plt.subplots(len(derivatives), 4,
                               figsize=(20, 5.1 if first_row_only else 13),
                               sharex='col', squeeze=False)
    figure.subplots_adjust(left=.07, right=.985,
                           bottom=.18 if first_row_only else .09,
                           top=.76 if first_row_only else .84,
                           wspace=.25, hspace=.12)
    for axis, title in zip(axes[0], ('a. Function', 'b. RMSE',
                                    'c. Time (s)',
                                    r'd. Compression (\%)' if use_tex else 'd. Compression (%)')):
        axis.set_title(title, pad=8, fontweight='normal')
    x, exact = exact_curves()
    coverage = []
    collection = {}
    if config.get('collection_cost_csv') and (ROOT/config['collection_cost_csv']).exists():
        with (ROOT/config['collection_cost_csv']).open() as stream:
            collection={int(row['M']):row for row in csv.DictReader(stream)}
    levels = config['target_levels']
    even_levels = [p for p in levels if p%2==0] or levels
    for row, q in enumerate(derivatives):
        function_axis, error_axis, time_axis, compression_axis = axes[row]
        row_color = ROW_COLORS[q]
        function_axis.plot(x, exact[q], color=row_color, linewidth=1.8)
        symbol = (r'$f$',r'$\partial_x f$',r'$\partial_x^2 f$')[q]
        function_axis.text(.96,.08,symbol,transform=function_axis.transAxes,
                           ha='right',va='bottom',fontsize=24)
        function_axis.set_xlim(0,1)
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0,0))
        function_axis.yaxis.set_major_formatter(formatter)
        for axis, field, multiplier in ((error_axis,'error',1),
                                       (time_axis,'time',1),
                                       (compression_axis,'erank',100)):
            draw_curve(axis,curve(reference,K_METHODS[q],field,multiplier),'K',
                       color=row_color,levels=levels)
            draw_curve(axis,curve(usable,CROSS_METHODS[q],field,multiplier),'prrlu',
                       color=row_color,levels=levels)
            axis.set_xticks(even_levels)
        for axis in (error_axis,compression_axis):
            power_ticks(axis)
        if config.get('error_axis_decades'):
            low,high=error_axis.get_ylim()
            error_axis.set_ylim(10**np.floor(np.log10(low)),10**np.ceil(np.log10(high)))
        if config.get('time_axis_scale')=='linear':
            time_axis.set_yscale('linear')
            minimum_upper=config.get('time_min_upper_by_derivative',{}).get(str(q),3.2)
            time_axis.set_ylim(0,max(minimum_upper,time_axis.get_ylim()[1]))
            ticks=config.get('time_ticks_by_derivative',{}).get(str(q),config.get('time_ticks',[1,3]))
            if time_axis.get_ylim()[1]>2*max(ticks):
                # Slow successful fits must remain visible in the mean and
                # its SEM; extend the integer ticks with the expanded range.
                time_axis.yaxis.set_major_locator(MaxNLocator(nbins=3,integer=True))
            else:
                time_axis.set_yticks(ticks)
            time_axis.yaxis.set_minor_locator(NullLocator())
        else:
            power_ticks(time_axis)
        if coarse_ttsvd_time is not None:
            if time_axis.get_yscale() == 'linear':
                low, high = time_axis.get_ylim()
                # Give the marker clearance above the bottom spine.
                time_axis.set_ylim(bottom=min(low, coarse_ttsvd_time - .035 * (high - low)))
            time_axis.plot([0], [coarse_ttsvd_time], transform=time_axis.get_yaxis_transform(),
                           clip_on=False, zorder=4, **COARSE_TTSVD_STYLE)
        if config.get('rmse_yticks'):
            error_axis.set_yticks(config['rmse_yticks'][q])
        attempted = [r for r in cross if r['method']==CROSS_METHODS[q]]
        accepted = [r for r in usable if r['method']==CROSS_METHODS[q]]
        inset = compression_axis.inset_axes([.26,.44,.71,.48],zorder=0)
        inset.patch.set_alpha(0)
        draw_rank_profile(inset,usable,profiles[K_METHODS[q]],CROSS_METHODS[q],row_color)
        inset.tick_params(axis='both',which='both',labelsize=12,width=1,length=2)
        inset.set_title('Rank distribution',fontsize=14,pad=3,fontweight='normal')
        inset.set_xlabel(r'$k$',fontsize=16,labelpad=1)
        inset.set_ylabel(r'$r_k$',fontsize=16,labelpad=1)
        for level in config['target_levels']:
            all_level = [r for r in attempted if r['scale']==level]
            good_level = [r for r in accepted if r['scale']==level]
            source_cost=collection.get(level) if q==0 else None
            coverage.append({'method':CROSS_METHODS[q],'scale':level,
                             'attempted':int(source_cost['attempts']) if source_cost else len(all_level),
                             'source_rows':len(all_level),
                             'uncapped':int(source_cost['uncapped_attempts']) if source_cost else sum(r.get('cross_stop') not in CAPPED for r in all_level),
                             'capped':int(source_cost['capped_attempts']) if source_cost else sum(r.get('cross_stop') in CAPPED for r in all_level),
                             'selected':len(good_level),
                             'missing':max(0,(config['repetitions'] if config.get('include_all_final_iterates')
                                             else config.get('valid_repetitions',0))-len(good_level)),
                             'budget_passes':sum(bool(r['accuracy_met']) for r in all_level)})
    axes[-1,0].set_xlabel(r'$x$')
    for axis in axes[-1,1:]: axis.set_xlabel(r'$M$')
    type_handles = [Line2D([0],[0],linestyle='None',marker='o',color=color,
                          markersize=16,label=label)
                    for q,(color,label) in enumerate(zip(ROW_COLORS,
                        (r'$f$',r'$\partial_x f$',r'$\partial_x^2 f$')))
                    if q in derivatives]
    handles = family_handles()
    if coarse_ttsvd_time is not None:
        handles.append(Line2D([0], [0], label='Initial TT-SVD', **COARSE_TTSVD_STYLE))
    figure.legend(handles=type_handles+handles,loc='upper center',
                  ncol=len(type_handles)+len(handles),
                  frameon=False,fontsize=26,bbox_to_anchor=(.52,.975),
                  handlelength=3.2,handletextpad=.8,
                  columnspacing=1.35 if coarse_ttsvd_time is not None else 1.8,
                  markerscale=1.55)
    # Compute the scientific scale once, suppress the external offset, and
    # place the same multiplicative factor inside each function panel.
    figure.canvas.draw()
    for axis in axes[:,0]:
        offset = axis.yaxis.get_major_formatter().get_offset()
        axis.yaxis.get_offset_text().set_visible(False)
        axis.text(.96,.97,offset,transform=axis.transAxes,ha='right',va='top',
                  fontsize=18)
    save_figure(figure,stem)
    if first_row_only:
        return coverage

    figure, axes = plt.subplots(3,2,figsize=(15,13))
    figure.subplots_adjust(left=.09,right=.98,bottom=.08,top=.90,wspace=.30,hspace=.42)
    for q in range(3):
        level=profiles[K_METHODS[q]]['scale']
        draw_rank_profile(axes[q,0],usable,profiles[K_METHODS[q]],CROSS_METHODS[q],ROW_COLORS[q])
        axes[q,0].set_title(rf'Internal ranks, $M={level}$, derivative {q}',fontsize=19)
        axes[q,0].set_xlabel(r'TT bond $k$',fontsize=18)
        axes[q,0].set_ylabel(r'$r_k$',fontsize=18)
        kvals=[r['rmax'] for r in reference if r['method']==K_METHODS[q] and r['scale']==level]
        luvals=[r['rmax'] for r in usable if r['method']==CROSS_METHODS[q] and r['scale']==level]
        lo,hi=min(kvals+luvals),max(kvals+luvals)
        bins=np.arange(lo-.5,hi+1.5)
        axes[q,1].hist(kvals,bins=bins,color=ROW_COLORS[q],alpha=.35,label=LABELS['K'])
        if luvals:
            axes[q,1].hist(luvals,bins=bins,color=ROW_COLORS[q],histtype='step',
                           linestyle='--',linewidth=1.8,label=LABELS['prrlu'])
        axes[q,1].set_title(rf'Maximum-rank distribution, $M={level}$',fontsize=19)
        axes[q,1].set_xlabel(r'$r_{\max}$',fontsize=18)
        axes[q,1].set_ylabel('Repetitions',fontsize=18)
        axes[q,1].xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
        axes[q,1].yaxis.set_major_locator(MaxNLocator(integer=True,nbins=4))
        for axis in axes[q]: axis.tick_params(labelsize=13)
    figure.legend(handles=handles,loc='upper center',ncol=2,frameon=False,
                  bbox_to_anchor=(.52,.99),fontsize=20)
    save_figure(figure,rank_stem)
    return coverage


def total_time_blocks(reference, cross, config=None):
    """Pair uncapped triples by repetition/level; charge K's shared setup once."""
    grouped = defaultdict(dict)
    balanced = config is not None and config.get('valid_repetitions')
    include_capped = config is not None and config.get('include_all_final_iterates')
    for row in (reported_rows(config,cross) if config is not None else cross):
        grouped[row['rep'], row['scale']][row['method']] = row
    k_rows = {(row['rep'], row['scale']): row for row in reference
              if row['method'] == 'TTI K'}
    phases = ('coarse_ttsvd_time', 'mpo_shifts_time', 'coarse_round_time',
              'polynomial_round_time', 'label_contraction_time')
    result = []
    level_indices = defaultdict(int)
    for (rep, level), rows in sorted(grouped.items()):
        if set(rows) != set(CROSS_METHODS) or (not include_capped and any(
                row.get('cross_stop') in CAPPED for row in rows.values())):
            continue
        cross_total = sum(float(rows[m]['time']) for m in CROSS_METHODS)
        if not (config is not None and config.get('method_sources')):
            for row in rows.values():
                if not np.isclose(cross_total, row['three_cross_total_time'],
                                  rtol=1e-9, atol=1e-12):
                    raise ValueError('Saved three-cross time disagrees with method sum')
        level_indices[level] += 1
        # K's cached timings are independent trials. Balance both methods to
        # twenty samples per level without requiring new K benchmark runs.
        k_rep = level_indices[level] if balanced else rep
        parts = k_rows[k_rep, level]['tti_timings']['six_tap']
        if (not all(np.isfinite(parts[p]) and parts[p] >= 0 for p in phases)
                or not np.isclose(parts['total_time'], sum(parts[p] for p in phases),
                                  rtol=1e-9, atol=1e-12)):
            raise ValueError('Invalid shared six-tap K timing breakdown')
        result.append({'rep':rep, 'K_rep':k_rep, 'scale':level, 'prrlu_total_time':cross_total,
                       'K_total_time':parts['total_time'],
                       **{f'K_{phase}':parts[phase] for phase in phases}})
    return result


def render_total_time(config, reference, cross, stem, *, use_tex=True):
    blocks = total_time_blocks(reference, cross, config)
    notebook_style(use_tex)
    figure, axis = plt.subplots(figsize=(11, 7))
    figure.subplots_adjust(left=.12, right=.97, bottom=.13, top=.77)
    for key, style in (('prrlu_total_time','prrlu'), ('K_total_time','K')):
        rows = [{'method':style, 'scale':b['scale'], 'time':b[key]} for b in blocks]
        draw_curve(axis, curve(rows, style, 'time'), style,
                   levels=config['target_levels'])
    if config.get('total_time_axis_scale')=='linear':
        axis.set_ylim(bottom=0)
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_minor_locator(NullLocator())
    else:
        power_ticks(axis)
    axis.set_xticks(config['target_levels'][1::2])
    axis.set_xlim(config['target_levels'][0]-.2,config['target_levels'][-1]+.2)
    axis.set_xlabel(r'$M$')
    if not config.get('omit_ylabels'):
        axis.set_ylabel('Total construction time (s)')
    axis.set_title(r'Total time: $f$, $\partial_x f$, $\partial_x^2 f$', fontsize=25)
    figure.legend(handles=family_handles(),loc='upper center',ncol=2,frameon=False,
                  bbox_to_anchor=(.52,.995),fontsize=17)
    counts = {level:sum(b['scale']==level for b in blocks)
              for level in config['target_levels']}
    save_figure(figure,stem)
    with stem.with_suffix('.csv').open('w',newline='') as stream:
        fields = (list(blocks[0]) if blocks else
                  ['rep','scale','prrlu_total_time','K_total_time'])
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(blocks)
    return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--manifest', type=Path,
        default=ROOT/'metrics/prrlu_kbaseline_hard_v13_M23_M27_repeats_ttsvd.json',
    )
    parser.add_argument('--cross-data',type=Path,action='append',help='Override cross files for a smoke preview')
    parser.add_argument('--output',type=Path,help='Override comparison figure stem')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--first-row-only',action='store_true',
                        help='Save only the f comparison row, without derivative or total-time figures')
    parser.add_argument('--no-tex',action='store_true',help='Use Matplotlib fonts on compute nodes')
    parser.add_argument('--show-coarse-ttsvd', action='store_true',
                        help='Mark mean initial TT-SVD time on each timing axis')
    args=parser.parse_args()
    config=json.loads(args.manifest.read_text())
    reference,cross,profiles=load_inputs(config,args.cross_data)
    if args.first_row_only:
        reference=[row for row in reference if row['method']==K_METHODS[0]]
        cross=[row for row in cross if row['method']==CROSS_METHODS[0]]
    expected=config['repetitions']*len(config['target_levels'])*(1 if args.first_row_only else 3)
    chosen=selected_rows(config,cross) if config.get('valid_repetitions') else cross
    complete=len(chosen)==expected
    if not complete and not args.preview:
        raise ValueError(f'Comparison incomplete: {len(chosen)}/{expected} selected rows; use --preview')
    stem=args.output or ROOT/(config.get('first_row_plot_stem',config['plot_stem']+'_f_only')
                             if args.first_row_only else config['plot_stem'])
    rank_stem=(stem.with_name(stem.name+'_rank_distribution') if args.output
               else ROOT/config['rank_plot_stem'])
    show_coarse_ttsvd = args.show_coarse_ttsvd or config.get('show_coarse_ttsvd',False)
    coarse_ttsvd_time = coarse_ttsvd_mean(reference) if show_coarse_ttsvd else None
    coverage=render(config,reference,cross,profiles,stem,rank_stem,
                    use_tex=not args.no_tex,first_row_only=args.first_row_only,
                    coarse_ttsvd_time=coarse_ttsvd_time)
    total_stem=(stem.with_name(stem.name+'_total_time') if args.output else
                ROOT/config.get('total_time_plot_stem',config['plot_stem']+'_total_time'))
    total_counts=({} if args.first_row_only else
                  render_total_time(config,reference,cross,total_stem,use_tex=not args.no_tex))
    metadata={'complete':complete,'prrlu_rows':len(cross),'expected_rows':expected,
              'K_rows_reused':len(reference),'K_recomputed':False,'budgets':config['budgets'],
              'max_cross_sweeps':config['max_cross_sweeps'],
              'coverage':coverage,'total_time_paired_counts':total_counts,
              'selected_prrlu_rows':len(chosen),
              'plotted_derivatives':[0] if args.first_row_only else [0,1,2],
              'valid_repetitions_target':config.get('valid_repetitions'),
              'validity_policy':config.get('validity_policy','uncapped fits'),
              'worsening_policy':config.get('worsening_policy'),
              'validation_size':config.get('validation_size'),
              'method_validation_sizes':{method:source.get('validation_size',config.get('validation_size'))
                                         for method,source in config.get('method_sources',{}).items()},
              'method_worsening_policies':{method:source.get('worsening_policy',config.get('worsening_policy'))
                                          for method,source in config.get('method_sources',{}).items()},
              'function_execution_hosts':sorted({row['execution_host'] for row in cross
                                                 if row['method']=='cross' and row.get('execution_host')}),
              'returned_iterate':config.get('returned_iterate'),
              'include_all_final_iterates':config.get('include_all_final_iterates',False),
              'method_sources':config.get('method_sources'),
              'method_source_sha256':({source['file']:hashlib.sha256((ROOT/source['file']).read_bytes()).hexdigest()
                                      for source in config['method_sources'].values()}
                                     if config.get('method_sources') else None),
              'total_times_recomputed_from_method_times':bool(config.get('method_sources')),
              'plot_format_source':'metrics/plotting.ipynb cell 9; compression column with internal-rank inset, shaded uncertainty, regular titles, scientific function axes, renamed methods',
              'uncertainty':config.get('uncertainty_policy',('mean +/- SEM across all finite final iterates'
                             if config.get('include_all_final_iterates') else
                             'mean +/- SEM across uncapped repetitions')),
              'full_grid_pass_repetitions':config.get('full_grid_pass_repetitions'),
              'collection_cost_csv':config.get('collection_cost_csv'),
              'time_curve_population':config.get('time_curve_population'),
              'source_collection_directory':config.get('source_collection_directory'),
              'level_collection_directories':config.get('level_collection_directories'),
              'level_worker_settings':config.get('level_worker_settings'),
              'level_execution':config.get('level_execution'),
              'uncertainty_display':'shaded bands',
              'rank_inset':('Internal bond ranks at cached profile level: K cached repetition 1; '
                            'prrLU median and interquartile range across reported repetitions'),
              'stop_counts':{method:{reason:sum(r['method']==method and r.get('cross_stop')==reason for r in cross)
                                    for reason in sorted({r.get('cross_stop','unknown') for r in cross if r['method']==method})}
                             for method in CROSS_METHODS},
              'missing_point_policy':('All finite final iterates are included regardless of stop reason or guide pass'
                                      if config.get('include_all_final_iterates') else
                                      'No accepted point when all fits at a level hit the sweep/rank cap; lines do not bridge missing levels'),
              'total_time_definition':'prrLU=sum(three method times); K=one shared coarse setup plus three fine builds',
              'baseline_sha256':{
                  path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
                  for path in config['baseline_files']+[config['baseline_bond_profiles']]}}
    if coarse_ttsvd_time is not None:
        metadata['coarse_ttsvd_mean_seconds'] = coarse_ttsvd_time
        metadata['coarse_ttsvd_repetitions'] = config['repetitions']
    stem.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
    with stem.with_name(stem.name+'_coverage').with_suffix('.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(coverage[0]))
        writer.writeheader()
        writer.writerows(coverage)


if __name__=='__main__':
    main()
