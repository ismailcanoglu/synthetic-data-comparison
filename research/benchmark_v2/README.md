# Completed evaluation: validated archive restoration

The canonical stored result is `outputs_confirmatory/results_per_seed.csv` (3,000 rows).
The previous Git checkpoint had 2,928 rows. All common keys, numeric values, test
fingerprints and run-manifest fields match the author's completed archive. The
restoration adds only the 72 missing records from s3b, seeds 10026-10029.
No model training was performed during restoration.

## Recompute the primary analysis

From the repository root, in an environment with NumPy, pandas and SciPy:

```bash
python research/benchmark_v2/confirmatory_protocol.py --protocol research/benchmark_v2/protocol_preflight.json --results research/benchmark_v2/outputs_confirmatory/results_per_seed.csv --output research/benchmark_v2/outputs_confirmatory/analysis
```

The stored paired summary contains 40 comparisons, with 25 Holm-significant
AP decreases and no Holm-significant AP increases. Its estimates, intervals,
and p-values match the completed archive. The 95% t intervals are unadjusted.
The two threshold policies do not constitute independent AP observations.

## Restoration audit and regression checks

- `outputs_confirmatory/archive_sync_audit.json` records source identities and added keys.
- `tools/restore_archived_results.py` rejects changed common values, mismatched
  manifests, duplicate/missing experiment keys, invalid values and inconsistent fingerprints.
- Run `python -m unittest discover -s tests -v` for the restoration regression tests.
- See [RESULTS_RESTORATION.md](RESULTS_RESTORATION.md) for provenance and limits.

## Reproduce global CTGAN epoch selection without training

From the repository root:

```powershell
python research/benchmark_v2/select_global_ctgan_epochs.py
```

This reads only the archived development validation records, their selection manifest,
and the protocol's development/evaluation seed definitions. It neither trains CTGAN
nor reads final test-result CSVs. Outputs go to `epoch_selection_reproduced/`:

- `global_validation_summary.csv`: all candidate epochs, separately for LR and RF.
- `global_selected_epochs.csv`: highest mean validation AP per classifier, with exact
  ties resolved toward the smaller epoch.
- `global_selection_manifest.json`: criterion, candidate epochs and input checksums.

The complete scenario × development-seed × epoch × classifier grid is required.
Duplicate/missing rows, invalid AP values, evaluation-style inputs, and overlapping
seed sets are rejected. The stored records reproduce LR=10 and RF=10, including
the archived mean AP, standard deviation and n=50 records per candidate/model.

**Historical weighting:** this intentionally reproduces equal scenario-seed record
weighting. s1, s3a and s3b share training distributions, so n=50 is not 50 independent
development datasets. Scenario-specific selection and alternative weighting remain
separate sensitivity analyses. The original selection artifacts and frozen protocol
are preserved. This reproduction does not prove prospective registration.

Run all restoration and selection tests with:

```powershell
python -m unittest discover -s tests -v
```

## Remaining methodological work

This restoration does not change the historical training or selection procedure.
Source/environment fingerprinting, the SMOTE
scaling sensitivity study, and real-data extension remain separate follow-ups.
Protocol labels alone do not prove prospective preregistration.

---

## Earlier benchmark documentation

# Benchmark v2 — exploratory protocol

This is a **review branch**, not a frozen confirmatory experiment. It reuses `research/generator_v2/generators.py` without changing the existing pilot or benchmark v1.

## Smoke run

```powershell
python -m pytest research/benchmark_v2/test_benchmark_v2.py -v
python research/benchmark_v2/benchmark_v2.py --seeds 1 --scenarios s1 --ctgan-epochs 10 --output research/benchmark_v2/outputs_smoke
```

Outputs: `results_per_seed.csv`, `results_summary.csv`, `quality_per_seed.csv`, `splits.csv`, `failures.csv`, and `manifest.json`.

**Design:** 750 fit / 250 validation / 2000 test; validation-only F1 threshold selection; unchanged test data for all methods; 10 epochs CTGAN for plumbing only; seed-specific SHA-256 test fingerprints. Oracle draws from the *training* DGP only, not the shifted test DGP. CTGAN is fit on minority-class training observations to generate minority samples. Its class-conditional training differs from the mixed-class conditional CTGAN approach in benchmark v1, so compare results cautiously.

**Interpretation:** AP and ROC-AUC are threshold-independent and duplicated across the two threshold-policy rows: do not count those rows as independent replicates. Structural residual is computed on observed noisy features and compared with an independent reference sample; zero is not expected. The simple mean residual gap is descriptive, not a full fidelity test.

**Before confirmatory runs:** inspect the augmentation budget, CTGAN architecture and epoch selection, test shift assumptions, multi-seed reproducibility, quality metric choice, statistical analysis plan, and dataset scenario definitions. Commit a protocol freeze separately. Outputs should not be interpreted as confirmatory evidence.

**Note:** Creating this branch remotely does not alter an existing local `feature/benchmark-integration` branch.




### Runtime identity and safe resume

New v2.4 runs record Python, OS/architecture, seven numerical/ML package versions,
and SHA-256 hashes of the runner, augmentation, generator, protocol and identity
modules in `run_manifest.json`. Source text uses normalized line endings. The Git
commit is recorded when available; unrelated commits do not block resume when
the identity is unchanged. Relevant uncommitted source changes affect the hashes.

Resume checks identity before reading checkpoints or training. A mismatch, legacy
manifest without identity, or checkpoint files without a manifest is rejected.
Restore the original code/environment or choose a new output directory. Never
backfill old manifests with current versions as historical metadata. Archived
3,000-row results remain unchanged and can still be analyzed/restored with the
existing tools; this does not certify their historical environment.

This is a conservative compatibility check, not a guarantee of bitwise reproduction:
CPU/BLAS, transitive packages, threads and hardware can also affect results. Keep
the local `pip freeze` separately.
