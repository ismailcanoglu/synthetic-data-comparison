"""Reproduce global CTGAN epoch selection from development validation AP only.

This module never imports training code or reads evaluation result files.
The historical rule equally weights scenario-seed records, including repeated
training distributions in s1/s3a/s3b; it does not make those records independent.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ('LR', 'RF')
KEYS = ['scenario', 'seed', 'epoch', 'model']
HERE = Path(__file__).resolve().parent


def select_global_epochs(records, selection_manifest, protocol):
    """Validate the complete development grid and select the best epoch per model."""
    if set(records.columns) != set(KEYS + ['validation_ap']):
        raise ValueError('Expected development validation records, not evaluation results')
    if selection_manifest.get('metric') != 'mean_validation_average_precision':
        raise ValueError('Selection metric must be validation AP')
    if selection_manifest.get('tie_break') != 'lowest_epoch':
        raise ValueError('Tie-break must select the lowest epoch')
    dimensions = {name: selection_manifest.get(name) for name in ('seeds', 'epochs', 'scenarios')}
    for name, values in dimensions.items():
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f'{name} must be nonempty and unique')
    for name, minimum in [('seeds', 0), ('epochs', 1)]:
        if any(type(value) is not int or value < minimum for value in dimensions[name]):
            raise ValueError(f'Invalid {name}')
    if any(not isinstance(s, str) or not s for s in dimensions['scenarios']):
        raise ValueError('Invalid scenarios')
    if set(dimensions['seeds']) != set(protocol['development_seeds']):
        raise ValueError('Development seeds do not match protocol')
    if set(dimensions['seeds']) & set(protocol['evaluation_seeds']):
        raise ValueError('Development and evaluation seeds overlap')
    if set(dimensions['scenarios']) != set(protocol['scenarios']) or set(protocol['models']) != set(MODELS):
        raise ValueError('Scenarios or models do not match protocol')
    if protocol.get('selection_uses_evaluation_results') is not False:
        raise ValueError('Protocol must exclude evaluation results from selection')
    if records[KEYS].isna().any().any() or records.duplicated(KEYS).any():
        raise ValueError('Missing or duplicate development keys')
    for name in ('seed', 'epoch'):
        values = records[name].to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f'{name} must contain finite integers')
    expected = set(itertools.product(dimensions['scenarios'], dimensions['seeds'],
                                    dimensions['epochs'], MODELS))
    actual = set(records[KEYS].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError('Incomplete or unexpected development grid')
    values = records.validation_ap.to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('Validation AP must be finite and within [0, 1]')
    summary = (records.groupby(['model', 'epoch'], as_index=False)
               .agg(mean_validation_ap=('validation_ap', 'mean'),
                    sd_validation_ap=('validation_ap', 'std'), n=('validation_ap', 'size')))
    selected = (summary.sort_values(['model', 'mean_validation_ap', 'epoch'],
                                   ascending=[True, False, True], kind='stable')
                .drop_duplicates('model').sort_values('model').reset_index(drop=True))
    return summary, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, default=HERE / 'epoch_selection_final' / 'validation_per_seed.csv')
    parser.add_argument('--selection-manifest', type=Path, default=HERE / 'epoch_selection_final' / 'selection_manifest.json')
    parser.add_argument('--protocol', type=Path, default=HERE / 'protocol_preflight.json')
    parser.add_argument('--output', type=Path, default=HERE / 'epoch_selection_reproduced')
    args = parser.parse_args()
    output_files = [args.output / name for name in ('global_validation_summary.csv',
                    'global_selected_epochs.csv', 'global_selection_manifest.json')]
    sources = [args.records, args.selection_manifest, args.protocol]
    if any(dst.resolve() == src.resolve() for dst in output_files for src in sources):
        parser.error('Outputs must not overwrite an input file')
    if args.output.resolve() in {src.parent.resolve() for src in sources}:
        parser.error('Use a separate output directory to preserve historical artifacts')
    selection = json.loads(args.selection_manifest.read_text(encoding='utf-8-sig'))
    protocol = json.loads(args.protocol.read_text(encoding='utf-8-sig'))
    summary, selected = select_global_epochs(pd.read_csv(args.records), selection, protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_files[0], index=False)
    selected.to_csv(output_files[1], index=False)
    manifest = {
        'status': 'DEVELOPMENT_SELECTION_REPRODUCTION',
        'criterion': 'mean_validation_ap_over_scenario_seed_records_per_model',
        'weighting': 'equal_scenario_seed_record_weight', 'tie_break': 'lowest_epoch',
        'development_seeds': selection['seeds'], 'candidate_epochs': selection['epochs'],
        'scenarios': selection['scenarios'],
        'selected_epochs_by_model': {row.model: int(row.epoch) for row in selected.itertuples()},
        'input_sha256': {label: hashlib.sha256(path.read_bytes()).hexdigest()
                         for label, path in zip(('records', 'selection_manifest', 'protocol'), sources)},
        'evaluation_results_read': False, 'training_run': False,
        'warning': 's1/s3a/s3b reuse training distributions; n counts records, not independent datasets. '
                   'This reproduces historical weighting and does not certify prospective freezing.',
    }
    output_files[2].write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(selected.to_string(index=False))


if __name__ == '__main__':
    main()
