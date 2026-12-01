# Completed results restoration

## Source and decision

The starting checkpoint is commit `24aebc071b8729933dc6188e91127e79060ae189`
on `benchmark-v2-4-runner-review`. The supplied `final_experiment_results.zip`
contains the completed run. Checksums are recorded in `outputs_confirmatory/archive_sync_audit.json`.
The checkpoint checksum identifies the UTF-8 working copy obtained through GitHub's file connector;
newline normalization may differ from the original Git blob. The pinned source commit remains authoritative.

Before replacing the result CSV, all 2,928 shared observations matched exactly
after CSV parsing, including every metric, threshold and test fingerprint.
The run manifests also matched. The archive has exactly the configured 3,000
unique keys. Only 72 rows were absent from the checkpoint, all in s3b, seeds
10026-10029. Existing historical records were not re-estimated or tuned.

## Recomputed outputs

The existing `confirmatory_protocol.py` regenerated 40 paired AP comparisons.
Every mean, standard deviation, unadjusted 95% interval, raw p-value and Holm
p-value matches the archived final statistical table within floating-point
roundoff (rtol 1e-10, atol 1e-14). All significance decisions match: 25 significant
decreases, zero significant increases. `results_summary.csv` uses the current
runner's aggregation schema and was regenerated from the restored results.

## Reproduce an archive/checkpoint comparison

Use a checkpoint obtained from the pinned source commit, not the restored output:

```bash
python tools/restore_archived_results.py --archive /path/to/final_experiment_results.zip --existing /path/to/old/results_per_seed.csv --existing-manifest /path/to/old/run_manifest.json --output /path/to/restored/results_per_seed.csv --report /path/to/restored/audit.json
```

The command requires a separate output path. It verifies the archive before writing
and does not train any model. The supplied archive is not republished here because
it duplicates historical checkpoints and outputs; the restored result and audit
are committed directly.

## Limits

This is an output-restoration and analysis check, not a retraining or a proof of
prospective freezing. Exact training-environment versions and source fingerprints
remain to be documented. No retrospective protocol changes have been made.
