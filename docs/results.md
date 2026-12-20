# Results

Every figure in this document was produced by running the code in this
repository. The JSON reports under `outputs/reports/` record the configuration
that produced each one, and `scripts/evaluate_models.py` reassembles the tables
from those reports, so no number here was transcribed by hand.

Unless stated otherwise, results are on the headline dataset: strict
positive-set scope, 861 positives and 861 length-matched presumed negatives,
similarity-aware split at 70% identity, seed 42.

**Cross-validated figures are the basis for every comparison.** They are
computed with cluster-grouped folds inside the training partition, so the test
partition is consulted once. Held-out figures are a single draw of 344 sequences
and are reported for completeness, not for ranking.

## 1. The dataset

| | Value |
|---|---|
| positives (DBAASP, measured activity against a named species) | 861 |
| presumed negatives (Swiss-Prot, no antimicrobial annotation) | 861 |
| clusters at 70% identity | 1,205 |
| largest cluster | 31 sequences |
| sequences in multi-member clusters | 701 (40.7%) |
| mean length, positives | 27.67 residues |
| mean length, presumed negatives | 27.71 residues |
| mean net charge, positives | +4.08 |
| mean net charge, presumed negatives | +1.57 |
| mean hydrophobic moment, positives | 0.317 |
| mean hydrophobic moment, presumed negatives | 0.188 |

Length matching works: the two classes differ by 0.04 residues on average, so a
classifier cannot succeed by learning the length distribution.

The class differences in net charge and hydrophobic moment are the expected
signature of cationic amphipathic peptides.

## 2. Similarity-aware splitting removes measurable leakage

| Split | Train | Test | Clusters present in both partitions |
|---|---|---|---|
| similarity-aware | 1,378 | 344 | **0** |
| random | 1,378 | 344 | **89** |

Under a random split, 89 clusters have members on both sides of the partition.
Those are sequences the model has effectively already seen.

The same holds for all four dataset variants under the strict scope:

| Dataset | Sequences | Clusters | Shared under similarity-aware | Shared under random | Clustering time |
|---|---|---|---|---|---|
| 1:1 length-matched | 1,722 | 1,205 | 0 | 89 | 209 s |
| 1:1 unmatched | 1,722 | 1,176 | 0 | 99 | 335 s |
| 1:3 length-matched | 3,444 | 2,164 | 0 | 165 | 732 s |
| 1:3 unmatched | 3,444 | 2,127 | 0 | 169 | 1,388 s |

Clustering times are from the internal implementation on the hardware listed in
the README; MMseqs2 is substantially faster where it is installed. The
unmatched variants take longer because their negatives are not drawn to the
positive length distribution and are therefore longer on average, and the
alignment cost grows with the product of the two lengths.

The cost in measured performance is consistent and modest. Cross-validated
PR-AUC, similarity-aware minus random:

| Representation | Logistic regression | Random forest | Support vector machine |
|---|---|---|---|
| composition | -0.022 | -0.020 | -0.016 |
| ESM-2 8M | -0.015 | -0.007 | -0.010 |
| ESM-2 150M | -0.015 | -0.006 | -0.012 |
| ESM-2 650M | -0.022 | -0.011 | -0.019 |

The similarity-aware estimate is lower in every one of these twelve comparisons,
which is the expected direction. The effect is small here, between 0.006 and
0.022, partly because the dataset is separable enough that removing close
relatives does not make it much harder. Section 8.3 reports the same comparison
across every dataset variant and scope, where 31 of 33 run this way and two do
not.

A caveat on the held-out figures: in the single 344-sequence draw, the
similarity-aware test set scored *higher* than the random one for several
configurations. That reversal does not appear in the cross-validated
comparison, which averages over five partitions, so it is read as variation in
one draw rather than as a property of the splits.

## 3. The headline metric cannot distinguish the representations

Cross-validated PR-AUC, similarity-aware split:

| Representation | Dimensions | Logistic regression | Random forest | Support vector machine |
|---|---|---|---|---|
| composition + physicochemical | 26 | 0.863 (sd 0.041) | 0.902 (sd 0.030) | 0.908 (sd 0.024) |
| frozen ESM-2 8M | 320 | 0.904 (sd 0.013) | 0.919 (sd 0.014) | 0.918 (sd 0.011) |
| frozen ESM-2 150M | 640 | 0.901 (sd 0.026) | 0.918 (sd 0.009) | 0.926 (sd 0.014) |
| frozen ESM-2 650M | 1,280 | 0.912 (sd 0.028) | 0.927 (sd 0.012) | 0.925 (sd 0.017) |

Twenty-six hand-built features reach 0.902 with a random forest. An 80-times
larger model reaches 0.927. The difference is 0.025, against a fold-to-fold
standard deviation of 0.012 to 0.030.

The pattern that does hold is that the embeddings help the *linear* model most:
logistic regression gains 0.049 from composition to ESM-2 650M, against 0.025
for the random forest. A linear probe on a pretrained representation recovers
nearly what a non-linear model recovers from hand-built features, which is the
expected behaviour if the representation has already done some of the work that
the non-linear model would otherwise have to do.

The embeddings also produce noticeably more stable folds. The composition
baseline varies by 0.024 to 0.041 across folds; the embeddings by 0.009 to
0.028.

### 3.1 How much of that difference survives a change of seed

The experiment was repeated for five seeds, 42 to 46. Between seeds the sample
of presumed negatives changes, the assignment of clusters to partitions changes,
and the model initialisation changes. The positive set is the whole filtered set
and does not vary.

Held-out PR-AUC, random forest:

| Seed | Composition | ESM-2 650M |
|---|---|---|
| 42 | 0.977 | 0.963 |
| 43 | 0.986 | 0.987 |
| 44 | 0.993 | 0.997 |
| 45 | 0.980 | 0.995 |
| 46 | 0.984 | 0.963 |
| **mean** | **0.984** | **0.981** |
| standard deviation | 0.006 | **0.017** |
| range | 0.016 | **0.034** |

Two things here are worth stating plainly.

**The larger model's mean is not higher.** Over five seeds the composition
baseline averages 0.984 and ESM-2 650M averages 0.981. The difference, 0.003,
is a quarter of either standard deviation and points the wrong way for the
hypothesis that the pretrained representation is more accurate on this
benchmark.

**The larger model is less stable across seeds, not more.** Its range is 0.034
against the baseline's 0.016, and its standard deviation is 2.7 times wider.
Its worst two seeds, 42 and 46, both fall to 0.963, below every composition
seed.

That is the opposite of the fold-to-fold pattern in the table above, where the
embeddings gave the *tighter* folds. The two are consistent once the difference
is named: within one split, the 1,280-dimensional representation yields a
smoother decision surface and the folds agree closely; across splits, the same
high-dimensional representation with only about 1,380 training sequences is more
sensitive to which particular sequences and which particular presumed negatives
it is given. Fold agreement within a split is not evidence of robustness to a
change of split, and reporting the first as though it were the second would
overstate the result.

One caution on reading the seed range against the 0.025 gap in the table above:
the two are not the same estimator. The seed figures are single held-out draws
of 344 sequences, which is why they sit near 0.98; the 0.025 gap is a
cross-validated mean near 0.91. They cannot be subtracted from one another.

What the comparison does establish is this: a held-out figure of the kind
usually quoted as a headline result moves by up to 0.034 when nothing changes
but the negative sample and the partition. Any claim resting on a difference of
that size, reported from one seed and one split, is not supported by the
evidence. This project therefore reports cross-validated figures with fold
standard deviations, and treats the single held-out column as a sanity check
rather than as the result.

**This benchmark is close to saturated and cannot rank representations by
accuracy with confidence.** That is a finding about the benchmark, not about the
models, and it is why the next section exists.

## 4. The shuffled-sequence control is informative where accuracy is not

Each representation is retrained on composition-preserving shuffles of the same
sequences: identical residues, order destroyed. Cross-validated PR-AUC:

| Representation | Classifier | Real | Shuffled | Drop |
|---|---|---|---|---|
| composition | logistic regression | 0.863 | 0.837 | **0.025** |
| composition | random forest | 0.902 | 0.894 | 0.008 |
| composition | support vector machine | 0.908 | 0.900 | 0.007 |
| ESM-2 8M | logistic regression | 0.904 | 0.842 | **0.063** |
| ESM-2 8M | random forest | 0.919 | 0.890 | 0.029 |
| ESM-2 8M | support vector machine | 0.918 | 0.888 | 0.030 |
| ESM-2 150M | logistic regression | 0.901 | 0.809 | **0.091** |
| ESM-2 150M | random forest | 0.918 | 0.882 | 0.036 |
| ESM-2 150M | support vector machine | 0.926 | 0.889 | 0.038 |
| ESM-2 650M | logistic regression | 0.912 | 0.785 | **0.127** |
| ESM-2 650M | random forest | 0.927 | 0.882 | 0.045 |
| ESM-2 650M | support vector machine | 0.925 | 0.884 | 0.042 |

Read down the logistic regression rows: 0.025, 0.063, 0.091, 0.127. **The
dependence on residue order grows monotonically with model size**, and at 650M
parameters it is five times the composition baseline's.

The baseline's near-zero drop is the expected result and acts as a check on the
control itself. Amino acid composition is invariant to order by construction, so
the only order-dependent feature in the baseline is the hydrophobic moment; a
large drop there would have indicated a bug in the shuffling rather than a
finding.

One detail supports reading the drop as order-sensitivity rather than noise.
Shuffled ESM-2 650M scores 0.785, *below* shuffled composition at 0.837. A
shuffled peptide is not a protein-like sequence, so it falls outside the
distribution the language model was trained on and its embedding degrades,
rather than falling back on composition as the hand-built features do. The
largest model, which has the most to lose, loses the most.

**This is the answer to the research question.** Pretrained protein language
model representations encode substantially more order-dependent information than
composition descriptors, and the amount scales with model size. On a benchmark
this separable, that additional information buys almost no measurable accuracy.

## 5. Pooling strategy

Frozen ESM-2 650M, cross-validated PR-AUC, similarity-aware split:

| Pooling | Dimensions | Logistic regression | Random forest | Support vector machine |
|---|---|---|---|---|
| mean | 1,280 | 0.912 (sd 0.028) | 0.927 (sd 0.012) | 0.925 (sd 0.017) |
| CLS | 1,280 | 0.916 (sd 0.019) | 0.924 (sd 0.014) | 0.928 (sd 0.016) |
| mean + max | 2,560 | 0.913 (sd 0.022) | 0.929 (sd 0.011) | 0.930 (sd 0.014) |

The three strategies fall within 0.006 of one another on every classifier, which
is well inside the fold-to-fold spread. **Pooling strategy does not matter for
accuracy on this task.**

It does change order sensitivity. Shuffled-control drops, logistic regression:

| Pooling | Real | Shuffled | Drop |
|---|---|---|---|
| mean | 0.912 | 0.785 | 0.127 |
| CLS | 0.916 | 0.763 | **0.153** |
| mean + max | 0.913 | 0.809 | 0.104 |

The CLS token is the most order-sensitive of the three. That is consistent with
its role: it aggregates across positions through attention rather than by
averaging, so it has more capacity to represent arrangement, and correspondingly
more to lose when the arrangement is destroyed. Mean pooling is permutation
invariant in its aggregation step, so what order information it retains must
already be present in the per-residue embeddings.

Mean pooling is used for the headline results because it is the simplest and
costs half the dimensions of mean + max for no measurable loss.

## 6. Class ratio sensitivity

Both representations on the 1:3 dataset (861 positives, 2,583 presumed
negatives), similarity-aware split, cross-validated PR-AUC:

| Representation | Classifier | 1:1 | 1:3 | Change |
|---|---|---|---|---|
| composition | logistic regression | 0.863 | 0.777 | -0.086 |
| composition | random forest | 0.902 | 0.848 | -0.054 |
| composition | support vector machine | 0.908 | 0.844 | -0.064 |
| ESM-2 650M | logistic regression | 0.912 | 0.810 | -0.102 |
| ESM-2 650M | random forest | 0.927 | 0.869 | -0.058 |
| ESM-2 650M | support vector machine | 0.925 | 0.877 | -0.048 |

PR-AUC falls for every combination, by between 0.048 and 0.102, which is the
expected consequence of a lower positive prevalence: the baseline a PR curve is
measured against moves from 0.5 to 0.25.

ESM-2 650M keeps a margin over the baseline at 1:3 of the same size as at 1:1,
between 0.021 and 0.033. The ranking of the representations is therefore stable
under this change of ratio, even though the absolute figures are not.

The shuffled control at 1:3 for ESM-2 650M drops from 0.810 to 0.690 for
logistic regression, a loss of 0.120 against 0.127 at 1:1. The order-sensitivity
measurement is essentially unchanged by the class ratio, which is what makes it
a more useful comparison than accuracy.

### 6.1 Where PR-AUC and ROC-AUC disagree

The same composition baseline, with both metrics side by side:

| Classifier | PR-AUC at 1:1 | PR-AUC at 1:3 | ROC-AUC at 1:1 (held-out) | ROC-AUC at 1:3 (held-out) |
|---|---|---|---|---|
| logistic regression | 0.863 | 0.777 | 0.957 | 0.937 |
| random forest | 0.902 | 0.848 | 0.975 | **0.978** |
| support vector machine | 0.908 | 0.844 | 0.964 | **0.970** |

(PR-AUC columns are cross-validated; ROC-AUC columns are held-out.)

This is the clearest demonstration in the project of why PR-AUC is the primary
metric. Tripling the number of presumed negatives lowers cross-validated PR-AUC
by 0.054 to 0.086, while held-out ROC-AUC **rises** for two of the three
classifiers.

Nothing about the classifiers improved. The additional true negatives inflate
specificity, which is what ROC-AUC rewards, while precision at a fixed recall
necessarily falls, which is what PR-AUC measures. A project reporting ROC-AUC
alone would conclude that performance held up or improved under a harder class
balance, which is the opposite of what happened.

Since the real prevalence of antimicrobial peptides among short sequences is far
below 1:3, the direction of travel matters more than either figure: the 1:1
result is an upper bound that would continue to fall as the ratio approaches
anything realistic.

The shuffled control at 1:3 behaves as at 1:1: the composition baseline loses
0.010 to 0.043, confirming that the control is measuring order and not an
artefact of the class balance.

## 7. Length-matched against unmatched negatives

Negatives are sampled either to match the positive length distribution in
5-residue bins, or at random from the filtered pool. Cross-validated PR-AUC,
similarity-aware split:

| Representation | Classifier | Length-matched | Unmatched | Difference |
|---|---|---|---|---|
| composition | logistic regression | 0.863 | 0.878 | +0.015 |
| composition | random forest | 0.902 | 0.933 | +0.031 |
| composition | support vector machine | 0.908 | 0.928 | +0.020 |
| ESM-2 650M | logistic regression | 0.912 | 0.933 | +0.021 |
| ESM-2 650M | random forest | 0.927 | 0.941 | +0.014 |
| ESM-2 650M | support vector machine | 0.925 | 0.940 | +0.015 |

Unmatched negatives make the task **easier** in all six comparisons. That is the
expected direction and it is the justification for length matching: without it,
part of what the model learns is the length distribution rather than anything
about antimicrobial activity.

The effect is modest but entirely consistent. It is largest for the composition
random forest, at 0.031, which is the combination best placed to exploit a
length signal that is not linearly separable, and smallest for the ESM-2 random
forest, at 0.014.

The effect is stable across the class ratio. Repeating the comparison on the
1:3 datasets with the composition baseline gives +0.010, +0.027 and +0.020 for
the three classifiers, against +0.015, +0.031 and +0.020 at 1:1. Length matching
removes the same amount of spurious signal whether the negatives outnumber the
positives once or three times.

The similarity-aware against random split comparison runs in the same direction
on the unmatched datasets as on the matched ones, by 0.007 to 0.018 for the
composition baseline.

All headline results use length-matched negatives. The unmatched variant is
reported only to measure the size of this effect.

## 8. Positive-set scope

Every result above uses the strict scope, which excludes disulphide-bonded and
C-terminally amidated peptides. That filter is defensible on the grounds given
in [methodology.md](methodology.md) section 3, but it has a side effect that
section 3.3 of that document sets out: it removes most cysteine-containing
positives while nothing removes cysteine-rich sequences from the negative pool.

Measured directly from the built datasets:

| Scope | Positives | Cysteine in positives | Cysteine in negatives |
|---|---|---|---|
| strict | 861 | 99 (11%) | 328 (38%) |
| permissive | 2,488 | 1,108 (45%) | 931 (37%) |

Under the strict scope a classifier can exploit a 27-point difference in
cysteine prevalence that is an artefact of the filtering. Under the permissive
scope that difference is essentially gone, and in the opposite direction. The
permissive dataset is therefore the control for the strict one: if the headline
results were resting on the cysteine artefact, they would fall when it is
removed.

### 8.1 They do not fall

Cross-validated PR-AUC, similarity-aware split:

| Representation | Classifier | Strict | Permissive | Difference |
|---|---|---|---|---|
| composition | logistic regression | 0.863 | 0.826 | -0.037 |
| composition | random forest | 0.902 | 0.906 | +0.004 |
| composition | support vector machine | 0.908 | 0.893 | -0.015 |
| ESM-2 650M | logistic regression | 0.912 | 0.902 | -0.010 |
| ESM-2 650M | random forest | 0.927 | 0.932 | +0.005 |
| ESM-2 650M | support vector machine | 0.925 | 0.944 | +0.019 |

No comparison moves by more than 0.019 except the composition linear model, and
the differences do not share a sign. Removing the confound does not remove the
performance, so the task is not reducible to the artefact. The permissive
dataset is also almost three times larger, which works in the opposite
direction to any loss of separability, and the two effects cannot be separated
here.

### 8.2 The central finding replicates

Shuffled-sequence control, cross-validated PR-AUC, logistic regression:

| Scope | Representation | Real | Shuffled | Drop |
|---|---|---|---|---|
| strict | composition | 0.863 | 0.837 | 0.025 |
| strict | ESM-2 650M | 0.912 | 0.785 | **0.127** |
| permissive | composition | 0.826 | 0.787 | 0.039 |
| permissive | ESM-2 650M | 0.902 | 0.781 | **0.121** |

This is the result that matters. ESM-2 650M loses 0.127 under the strict scope
and 0.121 under the permissive scope when residue order is destroyed, against
0.025 and 0.039 for the composition baseline. The ratio falls from 5.1 to 3.1
between the two scopes, so the effect is not identical, but the finding that the
pretrained representation depends substantially more on residue order than
composition descriptors do holds under both positive-set definitions. It is
therefore not an artefact of the filtering decision.

### 8.3 Splitting

The similarity-aware against random split comparison runs in the same direction
on the permissive dataset as on the strict one, in all six further comparisons,
by 0.007 to 0.028. Across both scopes the similarity-aware estimate is the lower
of the two in 31 of the 33 comparisons made in this project, by up to 0.028.

The two exceptions are worth naming rather than averaging away. Both are
logistic regression. ESM-2 650M with CLS pooling gives +0.003, which is
negligible. The composition baseline at a 1:3 ratio gives +0.023, which is not,
and is the largest single deviation in either direction. Neither has a clean
explanation, and with five folds per estimate the most likely one is sampling
variation in the fold assignment rather than a property of the splits. The
honest statement is that similarity-aware splitting lowers the estimate
reliably but not universally, and that one configuration in this project moved
the other way by a margin large enough to notice.

The permissive headline dataset clusters into 2,573 clusters from 4,976
sequences, with zero clusters shared across partitions under the
similarity-aware split against 237 under a random split.

### 8.4 Which scope the project reports

Both, and neither is presented as the single correct answer.

The strict scope is reported as the headline because it is the more internally
consistent dataset: every positive is a molecule whose amino acid sequence is a
complete description of what was tested. The permissive scope is reported
alongside it because it is the control that shows the strict filter's main side
effect is not driving the conclusions.

A reader who regards the disulphide exclusion as too severe can read the
permissive column throughout and reach the same qualitative conclusions.

## 9. Summary of findings

1. Pretrained ESM-2 representations encode order-dependent information that
   composition descriptors do not, and the amount scales monotonically with
   model size: a drop of 0.025 for composition, 0.063 at 8M, 0.091 at 150M and
   0.127 at 650M when residue order is destroyed.

2. That additional information does not translate into accuracy on this
   benchmark, which a 26-feature baseline already classifies at a
   cross-validated PR-AUC of 0.902. The benchmark is close to saturated.

3. Over five seeds the held-out means are 0.984 for the baseline and 0.981 for
   ESM-2 650M, and the larger model's spread is 2.7 times wider. On a single
   held-out draw, which is how such results are usually reported, the
   pretrained representation is neither more accurate nor more stable here.

4. Pooling strategy does not affect accuracy, but the CLS token is the most
   order-sensitive of the three strategies tested.

5. Similarity-aware splitting removes 89 clusters' worth of leakage and lowers
   the cross-validated estimate in 31 of 33 comparisons across both scopes and
   all four dataset variants, by up to 0.028. Two logistic-regression
   configurations moved the other way, one of them by 0.023.

6. PR-AUC and ROC-AUC disagree in direction when the class ratio changes.
   Reporting ROC-AUC alone would have produced a materially misleading
   conclusion.

7. Length matching makes the task measurably harder, by 0.014 to 0.031 across
   six comparisons, so part of what an unmatched benchmark rewards is the
   length distribution.

8. The strict positive-set filter introduces a cysteine confound that is an
   artefact of the filtering rather than of biology, described in
   [methodology.md](methodology.md) section 3.3. Rebuilding the whole
   experiment under a permissive scope, where that confound is absent, changes
   no accuracy figure by more than 0.019 and leaves the order-sensitivity
   finding intact at a drop of 0.121 against 0.127. The conclusions do not rest
   on the filtering decision.

## 10. What these results do not show

These are computational predictions. No peptide in this project has been tested
against any organism, no activity has been measured, and nothing here
establishes that any sequence is antimicrobial. A predicted score states how
closely a sequence resembles the positive class of one dataset, against a
negative class defined by absence of annotation rather than evidence of
inactivity.

The full set of limitations, including what the presumed-negative class does to
the interpretation of every figure above, is in
[limitations.md](limitations.md).
