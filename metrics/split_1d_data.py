"""Join independently checkpointed cross and shared TTI rows for plotting."""

import json
from pathlib import Path


def load_comparison(paths, profile):
    """Reuse one shared TTI dataset for either cross backend/budget.

    Input files remain independent. Returned copies retain their source
    experiment labels, so the plotting view cannot overwrite raw results.
    """
    if profile not in ('hard', 'loose'):
        raise ValueError('comparison profile must be hard or loose')
    raw = []
    for path in paths:
        with Path(path).open() as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    raw.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Invalid JSON at {path}:{number}') from exc
    metrics = {row.get('error_metric') for row in raw}
    if len(metrics) != 1:
        raise ValueError('Supply one error measure at a time: full RMSE or sampled')
    selected = [row for row in raw if row.get('budget_profile') == profile]
    shared = [row for row in raw if row.get('run_group') == 'tti'
              and row.get('budget_profile') == 'shared']
    contexts = {
        (row.get('experiment_family', row['experiment']), row['cross_backend'])
        for row in selected
    }
    if shared and not contexts:
        contexts = {(row['experiment_family'], 'tti') for row in shared}

    def normalize(source, family, backend):
        row = dict(source)
        row['source_experiment'] = source.get('source_experiment', source['experiment'])
        row['source_cross_backend'] = source['cross_backend']
        row['experiment'] = f"{family}_{backend}_{profile}_{row['error_metric']}"
        row['cross_backend'] = backend
        row['budget_profile'] = profile
        if source.get('budget_profile') == 'shared':
            row['accuracy_budget'] = source['accuracy_budget_by_profile'][profile]
            row['accuracy_met'] = source['accuracy_met_by_profile'][profile]
        return row

    rows = []
    for source in selected:
        rows.append(normalize(
            source, source.get('experiment_family', source['experiment']),
            source['cross_backend']))
    for family, backend in sorted(contexts):
        for source in shared:
            if source['experiment_family'] == family:
                rows.append(normalize(source, family, backend))
    unique = {}
    for row in rows:
        key = (row['experiment'], row['cross_backend'], row['rep'],
               row['scale'], row['method'])
        unique[key] = row
    return list(unique.values())
