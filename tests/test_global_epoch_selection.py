import copy
import json
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location('global_epochs', ROOT / 'research/benchmark_v2/select_global_ctgan_epochs.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GlobalEpochSelectionTests(unittest.TestCase):
    def setUp(self):
        self.manifest = dict(seeds=[10, 11], epochs=[10, 50], scenarios=['s1', 's2a'],
                             metric='mean_validation_average_precision', tie_break='lowest_epoch')
        self.protocol = dict(development_seeds=[10, 11], evaluation_seeds=[10000],
                             scenarios=['s1', 's2a'], models=['LR', 'RF'], selection_uses_evaluation_results=False)
        self.records = pd.DataFrame([
            dict(scenario=sc, seed=seed, epoch=epoch, model=model,
                 validation_ap=(.8 if epoch == (10 if model == 'LR' else 50) else .4))
            for sc in self.manifest['scenarios'] for seed in self.manifest['seeds']
            for epoch in self.manifest['epochs'] for model in ('LR', 'RF')])

    def select(self, records=None, protocol=None):
        return module.select_global_epochs(self.records if records is None else records,
            self.manifest, self.protocol if protocol is None else protocol)

    def test_archived_development_records_reproduce_stored_selection(self):
        root = ROOT / 'research/benchmark_v2'
        records = pd.read_csv(root / 'epoch_selection_final/validation_per_seed.csv')
        manifest = json.loads((root / 'epoch_selection_final/selection_manifest.json').read_text())
        protocol = json.loads((root / 'protocol_preflight.json').read_text())
        _, selected = module.select_global_epochs(records, manifest, protocol)
        stored = pd.read_csv(root / 'epoch_selection_final/global_selected_epochs.csv')
        pd.testing.assert_frame_equal(selected, stored, check_exact=False, rtol=1e-12, atol=1e-14)

    def test_classifier_specific_winners(self):
        _, selected = self.select()
        self.assertEqual(dict(zip(selected.model, selected.epoch)), {'LR': 10, 'RF': 50})
        self.assertEqual(selected.n.tolist(), [4, 4])

    def test_tie_chooses_lowest_epoch_even_after_shuffle(self):
        records = self.records.copy(); records['validation_ap'] = .5
        _, chosen = self.select(records.sample(frac=1, random_state=3))
        self.assertEqual(chosen.epoch.tolist(), [10, 10])

    def test_missing_candidate_record_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'grid'): self.select(self.records.iloc[:-1])

    def test_duplicate_record_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.select(pd.concat([self.records, self.records.iloc[:1]]))

    def test_nan_and_out_of_range_scores_are_rejected(self):
        for value in (np.nan, np.inf, -.1, 1.1):
            with self.subTest(value=value):
                bad = self.records.copy(); bad.loc[0, 'validation_ap'] = value
                with self.assertRaisesRegex(ValueError, 'Validation AP'): self.select(bad)

    def test_development_evaluation_overlap_is_rejected(self):
        protocol = copy.deepcopy(self.protocol); protocol['evaluation_seeds'] = [10]
        with self.assertRaisesRegex(ValueError, 'overlap'): self.select(protocol=protocol)

    def test_evaluation_schema_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'development validation'):
            self.select(self.records.rename(columns={'validation_ap': 'ap'}))

    def test_fractional_seed_is_rejected(self):
        bad = self.records.astype({'seed': float}); bad.loc[0, 'seed'] = 10.5
        with self.assertRaisesRegex(ValueError, 'finite integers'): self.select(bad)

    def test_unexpected_seed_is_rejected(self):
        bad = self.records.copy(); bad.loc[0, 'seed'] = 999
        with self.assertRaisesRegex(ValueError, 'grid'): self.select(bad)


if __name__ == '__main__': unittest.main()
