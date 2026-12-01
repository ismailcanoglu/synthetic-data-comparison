import importlib.util
from pathlib import Path
import unittest
import pandas as pd

spec = importlib.util.spec_from_file_location('restore', Path(__file__).parents[1] / 'tools' / 'restore_archived_results.py')
restore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restore)


class ArchiveExtensionTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {'config': {'scenarios': ['s1'], 'seeds': [10000], 'methods': ['baseline']},
                         'protocol': {'models': ['LR']}}
        self.full = pd.DataFrame([
            dict(scenario='s1', seed=10000, method='baseline', model='LR', threshold_policy=policy,
                 threshold=.5, ap=.4, roc_auc=.7, f1=.3, balanced_accuracy=.6, test_sha256='a'*64)
            for policy in ('default', 'val_tuned')])
        self.old = self.full.iloc[:1].copy()

    def verify(self, full=None, old=None, manifest=None):
        return restore.verify_extension(self.full if full is None else full,
            self.old if old is None else old, self.manifest,
            self.manifest if manifest is None else manifest)

    def test_valid_extension(self):
        self.assertEqual(self.verify()['added_rows'], 1)

    def test_changed_shared_metric_is_rejected(self):
        old = self.old.copy(); old.loc[0, 'ap'] = .41
        with self.assertRaisesRegex(ValueError, 'values differ'): self.verify(old=old)

    def test_duplicate_archive_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.verify(full=pd.concat([self.full, self.full.iloc[:1]]))

    def test_incomplete_archive_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'complete'): self.verify(full=self.old)

    def test_different_manifest_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'manifests differ'): self.verify(manifest={})

    def test_missing_fingerprint_is_rejected(self):
        bad = self.full.copy(); bad.loc[0, 'test_sha256'] = None
        with self.assertRaisesRegex(ValueError, 'fingerprint'): self.verify(full=bad)

    def test_policy_ap_mismatch_is_rejected(self):
        bad = self.full.copy(); bad.loc[1, 'ap'] = .45
        with self.assertRaisesRegex(ValueError, 'policies disagree'): self.verify(full=bad)


if __name__ == '__main__': unittest.main()
