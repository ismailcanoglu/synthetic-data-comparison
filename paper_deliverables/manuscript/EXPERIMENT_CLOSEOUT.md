# Experimental closeout — 1 December 2026

Decision: close the existing experiment for manuscript reporting. Do not rerun or tune against its evaluation results. Additional experiments, if needed for review, must be identified separately.

## Verified evidence

- Repository baseline: `5ed4461f03b97b2d443e934e775d853ec27e0630` on `benchmark-v2-4-runner-review`.
- Repository results and completed archive: exact equality after CSV parsing and sorting by the five result keys; 3,000 rows, no duplicate keys.
- Five scenarios × 30 evaluation seeds × five methods × two classifiers × two threshold policies = 3,000 records from 1,500 classifier fits. Policy records are not independent AP replicates.
- Archived failures table: zero records.
- Re-executing `confirmatory_protocol.analyze_confirmatory` reproduces 40 paired comparisons and 25 Holm-significant decreases; no adjusted significant increases.
- Global development selection: 10 epochs for LR and RF among 10, 50, 100. Development seeds 9100–9109 are separate from evaluation seeds 10000–10029.
- User confirmed all 23 regression/integration tests pass locally after merging PR #9. These tests validate software behavior, not statistical power or universal method superiority.

| Alternative | Descriptive mean AP difference across ten settings | Holm-significant decreases |
|---|---:|---:|
| Class weighting | -0.016680 | 6 |
| SMOTE | -0.037508 | 9 |
| CTGAN | -0.051886 | 8 |
| Oracle simulation | -0.001762 | 2 |

The across-setting means are descriptive; do not treat them as a pooled independent-sample hypothesis test. Ordinary 95% t confidence intervals are not multiplicity-adjusted.

## Reporting boundaries

1. The study is a controlled simulation benchmark, not evidence of universal baseline superiority. No significant improvement is not proof of equivalence.
2. CTGAN was trained on minority-class features only. Do not describe implementation as a joint feature-and-label conditional model.
3. SMOTE operates before LR scaling, in the observed six-feature space. All three augmentation methods balance the fitting labels to parity; validation/test distributions are unaltered.
4. Oracle draws from the training generator; it neither knows the shifted test distribution nor represents a theoretical performance upper bound.
5. S3b is informative-variable distribution shift, not established strict covariate shift.
6. S1, S3a and S3b share training data for a given seed, including development data. Global epoch selection therefore repeatedly weights that mechanism. Scenario results are not all independent.
7. No independent timestamped preregistration or full historical package lock has been established. Current requirements and new runtime identity checks are later reproducibility improvements, not retrospective evidence.
8. Ten epochs won only among the tested candidates. Do not claim universally optimal CTGAN training or broadly tuned classifiers.

## Remaining manuscript work

Use the completed results as the reporting dataset. Finalize scenario-level AP/effect tables and figures, integrate the Methods/Results draft, verify references, write the introduction and discussion around these boundaries, then apply the target journal's current author instructions. Author affiliations, corresponding author, funding, conflicts and any AI-use declaration require factual author input before submission.
