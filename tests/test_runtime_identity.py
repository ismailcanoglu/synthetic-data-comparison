import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research' / 'benchmark_v2'))
import runtime_identity as identity
import benchmark_v2_4 as runner

CFG = dict(status='EXPLORATORY', scenarios=['s1'], methods=['baseline'], seeds=[1],
           ctgan_epochs_by_model={'LR': 10, 'RF': 10}, fit_n=75,
           validation_n=25, test_n=100, rf_trees=2)


class RuntimeIdentityTests(unittest.TestCase):
    def test_same_identity_and_package_change(self):
        current = identity.capture_identity()
        identity.require_same_identity({'runtime_identity': current}, copy.deepcopy(current))
        old = copy.deepcopy(current)
        old['packages']['numpy'] = 'different'
        with self.assertRaisesRegex(ValueError, 'packages'):
            identity.require_same_identity({'runtime_identity': old}, current)

    def test_source_change_and_line_endings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in identity.SOURCES:
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b'a\r\nb\r\n')
            before = identity.capture_identity(root)
            (root / identity.SOURCES[0]).write_bytes(b'a\nb\n')
            self.assertEqual(before, identity.capture_identity(root))
            (root / identity.SOURCES[0]).write_text('changed')
            with self.assertRaisesRegex(ValueError, 'source_sha256'):
                identity.require_same_identity({'runtime_identity': before}, identity.capture_identity(root))

    def test_missing_package_recorded(self):
        with patch.object(identity.metadata, 'version', side_effect=identity.metadata.PackageNotFoundError):
            self.assertTrue(all(v is None for v in identity.capture_identity()['packages'].values()))

    def test_legacy_manifest_rejected_without_training_or_mutation(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(runner, 'sample') as sample:
            path = Path(folder) / 'run_manifest.json'
            original = '{"config_sha256": "legacy"}'
            path.write_text(original)
            with self.assertRaisesRegex(ValueError, 'Legacy manifest'):
                runner.run(CFG, folder)
            self.assertEqual(path.read_text(), original)
            sample.assert_not_called()

    def test_orphan_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(runner, 'sample') as sample:
            (Path(folder) / 'results_per_seed.csv').write_text('historical')
            with self.assertRaisesRegex(ValueError, 'without a manifest'):
                runner.run(CFG, folder)
            self.assertFalse((Path(folder) / 'run_manifest.json').exists())
            sample.assert_not_called()

    def test_new_run_resume_and_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            first = runner.run(CFG, folder)
            manifest = json.loads((Path(folder) / 'run_manifest.json').read_text())
            self.assertIn('runtime_identity', manifest)
            with patch.object(runner, 'model_for', side_effect=AssertionError('retraining')):
                resumed = runner.run(CFG, folder)
            self.assertEqual(len(first), len(resumed))
            with patch.object(runner, 'capture_identity', return_value={'changed': True}), patch.object(runner, 'sample') as sample:
                with self.assertRaisesRegex(ValueError, 'Runtime identity changed'):
                    runner.run(CFG, folder)
                sample.assert_not_called()
