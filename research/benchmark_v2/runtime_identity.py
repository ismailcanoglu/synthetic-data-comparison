"""Record current runtime identity and prevent incompatible checkpoint resumes."""
import hashlib
from importlib import metadata
import platform
from pathlib import Path
import subprocess

PACKAGES = ('numpy', 'pandas', 'scikit-learn', 'imbalanced-learn', 'ctgan', 'torch', 'scipy')
SOURCES = ('benchmark_v2/benchmark_v2_4.py', 'benchmark_v2/benchmark_v2.py',
           'benchmark_v2/confirmatory_protocol.py', 'benchmark_v2/runtime_identity.py',
           'generator_v2/generators.py')


def capture_identity(research_root=None):
    root = Path(research_root) if research_root else Path(__file__).resolve().parents[1]
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    sources = {name: hashlib.sha256((root / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
               for name in SOURCES}
    return {'schema_version': 1, 'python': platform.python_version(),
            'implementation': platform.python_implementation(),
            'platform': platform.platform(), 'machine': platform.machine(),
            'packages': packages, 'source_sha256': sources}


def git_commit():
    try:
        return subprocess.run(['git', '-C', str(Path(__file__).resolve().parent), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, check=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def require_same_identity(previous, current):
    recorded = previous.get('runtime_identity')
    if recorded is None:
        raise ValueError('Legacy manifest has no runtime identity. Preserve historical outputs; use a new output directory. Do not backfill current versions as historical metadata.')
    if recorded != current:
        changed = sorted(key for key in set(recorded) | set(current)
                         if recorded.get(key) != current.get(key))
        raise ValueError('Runtime identity changed: ' + ', '.join(changed) + '. Use the original code/environment or a new output directory.')
