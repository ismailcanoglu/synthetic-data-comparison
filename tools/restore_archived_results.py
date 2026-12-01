"""Restore complete results only when an archived run extends the saved checkpoint.

No training is performed. Existing numeric values must match exactly after CSV parsing.
"""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

KEYS = ['scenario', 'seed', 'method', 'model', 'threshold_policy']
NUMERIC = ['threshold', 'ap', 'roc_auc', 'f1', 'balanced_accuracy']


def verify_extension(complete, existing, manifest, existing_manifest):
    if manifest != existing_manifest:
        raise ValueError('Run manifests differ')
    protocol, config = manifest['protocol'], manifest['config']
    expected = set(itertools.product(config['scenarios'], config['seeds'],
                                    config['methods'], protocol['models'],
                                    ('default', 'val_tuned')))
    frames = []
    for label, frame in [('archive', complete), ('checkpoint', existing)]:
        if set(frame.columns) != set(KEYS + NUMERIC + ['test_sha256']):
            raise ValueError(f'{label}: unexpected columns')
        if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
            raise ValueError(f'{label}: missing or duplicate keys')
        values = frame[NUMERIC].to_numpy(dtype=float)
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f'{label}: invalid metric or threshold values')
        hashes = frame['test_sha256']
        if hashes.isna().any() or not hashes.astype(str).str.fullmatch('[0-9a-f]{64}').all():
            raise ValueError(f'{label}: invalid test fingerprint')
        if frame.groupby(['scenario', 'seed']).test_sha256.nunique().ne(1).any():
            raise ValueError(f'{label}: inconsistent test fingerprints')
        frames.append(frame.set_index(KEYS).sort_index())
    full, old = frames
    if set(full.index) != expected:
        raise ValueError('Archive is not the complete configured experiment')
    if not set(old.index).issubset(expected):
        raise ValueError('Checkpoint has extra experiment keys')
    shared = full.loc[old.index, old.columns]
    if not shared.eq(old).all().all():
        raise ValueError('Checkpoint values differ from archive')
    for metric in ['ap', 'roc_auc']:
        if complete.groupby(KEYS[:-1])[metric].nunique().ne(1).any():
            raise ValueError(f'{metric}: threshold policies disagree')
    added = full.index.difference(old.index)
    return {
        'status': 'VERIFIED_ARCHIVE_EXTENSION',
        'checkpoint_rows': len(existing), 'archive_rows': len(complete),
        'added_rows': len(added), 'shared_rows_identical': True,
        'run_manifests_identical': True,
        'added_rows_by_scenario': pd.Series([key[0] for key in added], dtype=str).value_counts().to_dict(),
        'added_keys': [dict(zip(KEYS, key)) for key in added.tolist()],
        'scope': 'Stored records verified; no training rerun or prospective-freeze certification.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--existing', required=True, type=Path)
    parser.add_argument('--existing-manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.existing.resolve():
        parser.error('Use a separate output path; never overwrite the input checkpoint')
    with zipfile.ZipFile(args.archive) as archive:
        complete_bytes = archive.read('results_per_seed.csv').replace(b'\r\n', b'\n')
        complete = pd.read_csv(io.BytesIO(complete_bytes))
        manifest = json.loads(archive.read('run_manifest.json'))
    report = verify_extension(complete, pd.read_csv(args.existing), manifest,
                              json.loads(args.existing_manifest.read_text(encoding='utf-8')))
    report.update(archive_name=args.archive.name,
                  archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                  checkpoint_sha256=hashlib.sha256(args.existing.read_bytes()).hexdigest(),
                  restored_csv_sha256=hashlib.sha256(complete_bytes).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(complete_bytes)
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f"Verified {report['checkpoint_rows']} shared rows; restored {report['added_rows']} rows")


if __name__ == '__main__':
    main()
