"""Render completed turbulence JSON results; no simulations or external TeX needed."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'metrics/data/turbulence/fig6_rounding'
OUT = ROOT / 'metrics/plots/turbulence/completed_cluster'
ENC = [('interleaved', 'QTT-I', '#1769aa'), ('tucker', 'QTT-T', '#22963b')]

def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=170, bbox_inches='tight')
    plt.close(fig)

def table(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def ensemble(group, encoding):
    records = [json.loads((DATA/group/f'{encoding}-{seed}.json').read_text()) for seed in range(20)]
    assert [r['seed'] for r in records] == list(range(20))
    assert all(r['encoding'] == encoding and r['grid_size'] == 1024 for r in records)
    return records

def spectra(variants=False):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
    specs = [('archive_grouped_rank10', 'interleaved', 'QTT-I: grouped rank 10', '#1769aa'),
             ('archive_grouped_rank10', 'tucker', 'QTT-T: reference', '#22963b')]
    if variants:
        specs += [('manuscript_rank10', 'interleaved', 'QTT-I: binary rank 10', '#b84e12'),
                  ('variance_normalized', 'interleaved', 'QTT-I: variance normalized', '#8650ad')]
    summary = []
    points = []
    for group, enc, label, color in specs:
        records = ensemble(group, enc)
        for ax, qty, coord, field in [(axes[0], 'energy_spectrum', 'k', 'E_k'),
                                       (axes[1], 'flatness', 'separation', 'value')]:
            x = np.asarray(records[0][qty][coord], dtype=float)
            assert all(np.array_equal(x, r[qty][coord]) for r in records)
            samples = np.asarray([r[qty][field] for r in records])
            y, sd = samples.mean(axis=0), samples.std(axis=0, ddof=1)
            if qty == 'energy_spectrum':
                # Common physical axes: preserve E(k) dk; omit incomplete Fourier shells.
                assert all(r['box_length'] == 1 for r in records)
                mask = (x > 0) & (x+(x[1]-x[0])/2 <= np.pi*1024)
                x, y, sd = x[mask]/(2*np.pi), y[mask]*(2*np.pi), sd[mask]*(2*np.pi)
                if enc == 'tucker':
                    gx = np.geomspace(5, 160, 100)
                    axes[0].plot(gx, np.interp(30, x, y)*(gx/30)**(-5/3), '--', color='.25',
                                 lw=1.5, label=r'$k^{-5/3}$ guide')
            else:
                mask = x > 0
                x, y, sd = x[mask], y[mask], sd[mask]
                summary.append(dict(variant=label, seeds=20, first_separation=x[0],
                                    flatness_mean=y[0], flatness_sd=sd[0],
                                    final_tolerance=records[0]['rounding_tolerance']))
            assert np.all(np.isfinite(y)) and np.all(np.isfinite(sd))
            points.extend(dict(variant=label, quantity=qty, x=a, mean=b, sd=c) for a,b,c in zip(x,y,sd))
            ax.plot(x, y, color=color, label=label)
            ax.fill_between(x, np.maximum(y-sd, y*1e-6), y+sd, color=color, alpha=.17, linewidth=0)
    axes[0].set(xscale='log', yscale='log', xlabel=r'Wavenumber $kL/(2\pi)$',
                ylabel=r'Spectral density $(2\pi/L)E(k)$', title='(a) Energy spectrum')
    axes[1].set(xscale='log', yscale='log' if variants else 'linear', xlabel=r'Separation $r/L$',
                ylabel='Longitudinal flatness', title='(b) Velocity-increment flatness')
    axes[1].axhline(3, color='.3', ls='--', lw=1.4, label='Gaussian value = 3')
    for ax in axes:
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=.15)
    fig.suptitle('Completed cluster ensembles: $1024^3$ grid, 20 realizations per curve')
    fig.supxlabel(r'Bands: ±1 SD. Final rounding: QTT-I $10^{-8}$; QTT-T reference $10^{-12}$.', fontsize=9)
    name = 'initialization_comparison' if variants else 'grouped_spectrum_flatness'
    save(fig, name)
    table(name+'_summary.csv', summary)
    table(name+'_curves.csv', points)

def diagnostics():
    rows = []
    for enc, _, _ in ENC:
        for m in range(5, 13):
            method = 'dense' if m <= 6 else 'sampled'
            path = DATA/'absolute_no_interp_truncation'/f'{enc}_M{m}_{method}.json'
            if not path.exists():
                continue
            r = json.loads(path.read_text())
            assert r['levels'] == m and r['rounding_tolerance'] == 1e-8
            assert r['interpolation_tolerance'] == 0 and r['seed'] == 0
            assert r['grid_size'] == 2**(m+3)
            row = dict(M=m, encoding=enc, method=method, grid_size=r['grid_size'],
                       samples=r.get('sample_count'), source=str(path.relative_to(ROOT)))
            for stage in ('before', 'after'):
                row['divergence_'+stage] = r['divergence_mean_abs_'+stage]
                row[stage+'_mc_se'] = r.get('divergence_mean_abs_'+stage+'_mc_se', 0)
                row['max_rank_'+stage] = max(r[stage]['max_ranks'])
                row['storage_'+stage+'_pct'] = 100*np.mean(r[stage]['compression'])
            rows.append(row)
    table('absolute_diagnostics.csv', rows)
    fig, ax = plt.subplots(figsize=(9, 4.9), layout='constrained')
    for enc, label, color in ENC:
        runs = [r for r in rows if r['encoding'] == enc]
        for stage, ls in [('before', '--'), ('after', '-')]:
            ax.errorbar([r['M'] for r in runs], [r['divergence_'+stage] for r in runs],
                        yerr=[r[stage+'_mc_se'] for r in runs], color=color, ls=ls, marker='o',
                        ms=4, mfc='white' if stage == 'before' else color, capsize=2,
                        label=f'{label}: {stage}')
    ax.set(xlabel=r'Cascade scale $M$', ylabel=r'Mean absolute divergence $\langle|\nabla\cdot\mathbf{u}|\rangle$',
           yscale='log', xticks=range(5, 13), title=r'Divergence before and after one final $10^{-8}$ round')
    ax.legend(frameon=False, ncol=2, fontsize=10)
    ax.grid(alpha=.18)
    ax.text(.02, .03, 'QTT-I M=12: canceled; no completed result', transform=ax.transAxes, fontsize=9,
            bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
    fig.supxlabel(r'Exact spline interpolation; seed 0. Dense M=5,6; $10^6$ paired uniform samples for M≥7.'
                  '\nError bars: Monte Carlo SE, not variation across realizations.', fontsize=9)
    save(fig, 'completed_absolute_divergence')
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), layout='constrained')
    for enc, label, color in ENC:
        runs = [r for r in rows if r['encoding'] == enc]
        for stage, ls in [('before', '--'), ('after', '-')]:
            for ax, key in zip(axes, ['max_rank_'+stage, 'storage_'+stage+'_pct']):
                ax.plot([r['M'] for r in runs], [r[key] for r in runs], color=color, ls=ls,
                        marker='o', ms=4, mfc='white' if stage == 'before' else color, label=f'{label}: {stage}')
    axes[0].set(title='(a) Maximum bond rank', ylabel='Maximum rank')
    axes[1].set(title='(b) Storage per velocity component',
                ylabel='Mean stored parameters / grid entries (%)', yscale='log')
    for ax in axes:
        ax.set(xlabel=r'Cascade scale $M$', xticks=range(5,13))
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False, fontsize=9, ncol=2)
    fig.suptitle(r'Completed divergence runs: rank and storage, final round $10^{-8}$')
    fig.supxlabel(r'Seed 0 only; grid $N=2^{M+3}$ per axis. This differs from the native-grid Fig. 6(c) ensemble.'
                  '\nQTT-I M=12 excluded: canceled.', fontsize=9)
    save(fig, 'completed_high_resolution_rank_storage')
    print('Divergence coverage:', {e: [r['M'] for r in rows if r['encoding'] == e] for e,_,_ in ENC})

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'text.usetex': False, 'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.titlesize': 13, 'lines.linewidth': 2})
    spectra()
    spectra(variants=True)
    diagnostics()
    print('Wrote four PNG/PDF figures and CSV summaries to', OUT)
