# A Comparative Evaluation of SMOTE, CTGAN, and Simulation-Based Data Generation

Authors: İsmail CANOĞLU; Emel KURUOĞLU KANDEMİR

Working Methods and Results text. References, full scenario-level tables and submission metadata remain to be integrated. This is not a submission-ready manuscript.

## Methods

### Experimental design

We conducted a controlled simulation study comparing five approaches to imbalanced binary classification: learning from the original fitting data (baseline), class weighting, SMOTE, CTGAN and oracle-based simulation. Logistic regression (LR) and random forest (RF) were evaluated in five scenarios. Each scenario used 30 evaluation seeds, numbered 10000–10029. For each seed, a training pool of 1,000 observations was split by stratified random sampling into 750 fitting and 250 validation observations. A separate test set contained 2,000 observations. Within each scenario and seed, all approaches shared the same data partitions. Split-specific random streams separated training-pool and test generation.

The positive-class probability was 0.10; realized class counts were random. The full experiment comprised 1,500 classifier fits. Default and validation-tuned thresholds produced two records per fit, yielding 3,000 records. These two records share the same predicted scores and are not independent replicates for ranking performance.

### Data-generating scenarios

Three latent coordinates were initially drawn from independent standard normal distributions. In the overlapping-distribution scenario (S1), the first and second coordinates were shifted by 1.1 and -0.8, respectively, for positive-class observations. Two nonlinear scenarios (S2a and S2b) placed observations around concentric rings with class-specific nominal radii of 0.55 and 2.3, uniformly sampled angles and radial Gaussian noise with standard deviations of 0.28 and 0.85. Their third latent coordinate included a positive-class shift of 0.4.

The distribution-shift scenarios used the S1 training mechanism. At test time, S3a added 1.5 to the third, nuisance coordinate, while S3b added 1.5 to the first, informative coordinate for both classes. S3b is described as informative-variable distribution shift; conditional invariance was not established.

The observed feature vector contained the three latent coordinates, their first-two-coordinate product, the square of the first coordinate and the sine of the third coordinate. Independent Gaussian measurement noise with standard deviation 0.08 was added to each observed feature. S1, S3a and S3b have identical training data for a given seed; their distinction concerns the test mechanism.

### Learning and minority-class interventions

Baseline models used the original fitting observations. Class-weighted models used the same observations with the classifier's balanced class weights. Augmentation methods added enough positive-class observations to match the majority-class count in the fitting set. Neither validation nor test observations were augmented.

SMOTE used five nearest neighbors and interpolated in the unstandardized observed feature space. LR standardization occurred after augmentation. CTGAN was fitted only to the six feature columns of positive-class fitting observations, using a batch size of 100 and CPU execution. Thus, the evaluated implementation learned a minority-class feature distribution rather than a joint feature-and-label model. Generated observations were assigned positive labels.

Oracle simulation generated fresh labeled observations from the known training mechanism and retained positive-class observations until the target count was reached. Its access to the generating process is privileged, but it does not adapt to the shifted test distribution. It provides a reference for augmentation from the training distribution, not a theoretical upper bound on classifier performance.

LR used standardized features and a maximum of 2,000 optimization iterations. RF used 80 trees. Model and augmentation random states were derived deterministically from the evaluation seed. The conclusions concern these implementations and settings.

### CTGAN training-duration selection

CTGAN duration was selected separately for LR and RF using development seeds 9100–9109, which were disjoint from the evaluation seeds. The candidate durations were 10, 50 and 100 epochs. For each classifier, candidates were ranked by mean validation Average Precision (AP) across the five scenarios and ten development seeds, with ties resolved in favor of the lower epoch count. Ten epochs was selected for both classifiers.

The 50 scenario–seed validation entries per candidate are not 50 independent training datasets: S1, S3a and S3b share their training mechanism and data within a seed. The selection criterion therefore repeatedly weights the S1-like mechanism. Selection identifies the preferred duration among the investigated candidates and is not an unbiased estimate of final predictive performance.

### Outcomes and statistical analysis

AP was the primary outcome. ROC-AUC, F1-score and balanced accuracy were secondary outcomes. Threshold-dependent measures were evaluated at 0.5 and at a threshold maximizing F1 on the validation set. Candidate thresholds comprised unique validation predicted probabilities together with 0 and 1. Ties were resolved in favor of the lowest threshold. Threshold selection did not use test labels.

For each scenario and classifier, each of the four alternatives was compared with baseline using within-seed AP differences, defined as alternative minus baseline. Primary analysis used one policy record per fit because AP does not depend on the classification threshold. Each comparison contained 30 paired differences. Two-sided one-sample t-tests of these differences against zero were adjusted by the Holm procedure across all 40 comparisons, using a familywise significance level of 0.05. Reported 95% Student t confidence intervals are ordinary, unadjusted intervals on mean paired differences.

Mean AP differences averaged across the ten scenario–classifier settings are descriptive summaries. They are not pooled tests treating settings as independent replicates. Protocol labels and configuration files document the intended analysis; an independently timestamped preregistration has not been established.

## Results

### Experiment completion

The completed experiment contained all 3,000 expected records, with no duplicate scenario–seed–method–classifier–policy keys. The completed archive and repository results agreed exactly after CSV parsing. The archived failure table contained no records. Reanalysis of the completed data reproduced all 40 primary comparisons.

### Primary ranking performance

Twenty-five of the 40 comparisons showed a statistically significant AP difference after Holm adjustment. All 25 favored baseline. No alternative produced an adjusted statistically significant AP improvement.

| Approach | Descriptive mean AP difference from baseline | Significant decreases out of ten settings |
|---|---:|---:|
| Class weighting | -0.0167 | 6 |
| SMOTE | -0.0375 | 9 |
| CTGAN | -0.0519 | 8 |
| Oracle simulation | -0.0018 | 2 |

Oracle simulation had the smallest absolute descriptive mean difference from baseline among the evaluated alternatives. This summary does not establish equivalence with baseline or superiority over the other alternatives: the primary tests compared each method with baseline, not all methods with one another.

The direction and magnitude of effects depended on the scenario and classifier. Accordingly, scenario-level AP means and paired effect estimates should accompany the aggregate summary. Nonsignificant comparisons should be interpreted with their confidence intervals rather than as evidence of no effect. Secondary threshold-dependent outcomes require separate reporting because a change in classification decisions need not imply improved ranking.

## Interpretation boundaries for the Discussion

The results show that balancing fitting labels through generation or weighting did not reliably improve AP in the examined settings. They do not establish that augmentation is generally ineffective. Interpretation should account for the chosen preprocessing, fixed augmentation ratio, limited CTGAN duration grid, classifier settings, repeated development mechanisms and simulated test distributions. Current package locks and runtime checks improve future traceability but do not establish the exact environment that produced the historical results.
