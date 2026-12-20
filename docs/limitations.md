# Limitations

This document states what the project does not establish and where its results
should not be relied on. It is placed alongside the results rather than at the
end of them, because several of these limitations bear directly on how the
numbers should be read.

## 1. The negative class is presumed, not confirmed

Negatives are UniProtKB/Swiss-Prot entries carrying no antimicrobial
annotation. A sequence with no annotation has not been shown to lack
antimicrobial activity; it has not been tested, or the test was not recorded.

This matters more than it first appears. Antimicrobial activity is
under-annotated across the proteome, so an unknown fraction of the negative
class is mislabelled, and that fraction cannot be estimated from the data. Every
figure in this project is conditional on a negative class defined by absence of
evidence rather than evidence of absence.

The practical consequence is that a classifier which separates the classes well
may be separating *annotated as antimicrobial* from *not annotated as
antimicrobial*. That is partly a statement about the literature and about which
peptides researchers have chosen to assay, not only about the peptides
themselves.

It also means the two directions of prediction are not symmetric. A high score
is weak evidence; a low score is weaker still, because the training signal for
the negative class is itself uncertain.

## 2. The class balance is artificial

The headline dataset is balanced one to one, and the sensitivity dataset is one
to three. Antimicrobial peptides are a small minority of all short peptide
sequences, so both ratios overstate the prevalence by a wide margin.

Every metric reported here is conditional on that choice. Precision in
particular would fall substantially at a realistic prevalence, because the
number of true negatives available to generate false positives would be orders
of magnitude larger. PR-AUC is reported as the primary metric precisely because
it responds to prevalence while ROC-AUC does not, which makes the dependence
visible rather than hidden, but reporting it does not remove the dependence.

No figure in this project should be read as an estimate of how a classifier
would perform when screening an unselected sequence database.

## 3. The strict positive-set scope introduces a cysteine confound

The strict scope excludes every peptide carrying an internal bond, which removes
1,257 peptides, overwhelmingly the disulphide-stabilised ones. Nothing
comparable removes cysteine-rich sequences from the negative pool. The result is
a cysteine imbalance created by the filtering rather than by biology: 11% of
strict positives contain cysteine against 38% of negatives.

Cysteine frequency alone reaches a held-out PR-AUC of 0.745 under the strict
scope. Removing that one feature lowers the full composition model only from
0.977 to 0.972, because other features carry overlapping information, so
cysteine is not the sole driver. But part of the separability of the strict
dataset is an artefact of a decision made upstream.

The permissive scope, which keeps disulphide bonds and C-terminal amidation,
brings the two classes to 45% and 37% cysteine-containing, measured directly
from the built datasets, and is close to balanced in this respect.

The whole experiment has been rebuilt under that scope, and the outcome bounds
how much this confound can matter. No cross-validated accuracy figure moves by
more than 0.019, the differences do not share a sign, and the order-sensitivity
drop for ESM-2 650M is 0.121 against 0.127 under the strict scope. The
conclusions in [results.md](results.md) therefore do not depend on the
filtering decision, and section 8 of that document reports both scopes side by
side.

Two caveats on that comparison. The permissive dataset is almost three times
larger, so any loss of separability from removing the confound is confounded in
turn with the gain from more training data, and the two cannot be separated
here. And the ratio of ESM-2's order sensitivity to the baseline's falls from
5.1 to 3.1 between the scopes, so the effect is reproduced in direction and
rough magnitude but is not identical.

## 4. The positive class is narrow under either scope

Both scopes exclude peptides containing non-standard or D-amino acids,
N-terminal modifications, and thioether bonds. The strict scope additionally
excludes disulphide bonds and C-terminal amidation, reducing 3,270 ribosomal
monomer records to 861 peptides.

Conclusions therefore apply to a restricted population. Under the strict scope
they apply to unmodified linear peptides only, which excludes most of the
cysteine-rich natural families. Under the permissive scope they extend to
disulphide-stabilised and amidated peptides, but still exclude the lantibiotics
and every chemically modified synthetic analogue.

The sequence-only model cannot observe bond topology under either scope. A
disulphide-stabilised peptide and its reduced linear form have the same
sequence and receive the same prediction, despite differing substantially in
structure and often in activity.

## 5. The benchmark is close to saturated

A 26-feature composition baseline reaches a cross-validated PR-AUC of 0.902 on
the headline dataset. This leaves very little headroom, and differences between
representations fall within or close to the spread across folds and seeds.

The consequence is that this benchmark cannot rank representations by accuracy
with any confidence. The shuffled-sequence control is informative where the
headline metric is not, because it measures a property of the representation
rather than a difference in score. Any claim in this project that one
representation is better than another on accuracy alone should be treated as
unsupported.

## 6. Similarity-aware splitting reduces leakage but does not eliminate it

Clustering at 70% identity places whole clusters in one partition, and the
headline dataset has zero clusters spanning both partitions against 89 under a
random split. That removes leakage from close homology.

It does not remove leakage from remote homology, convergent physicochemical
similarity, or shared provenance. Two peptides from related organisms, or
discovered in the same study, may sit below 70% identity and still share more
than two unrelated sequences would. The clustering threshold was chosen from a
measured sweep, but it remains a threshold, and a different defensible value
would produce different partitions.

The identity measure itself is a local alignment with a simple scoring scheme
rather than a substitution matrix, which is adequate for grouping near relatives
and less sensitive to remote ones.

## 7. The protein language models are frozen

No fine-tuning is performed. With 861 positives under the strict scope,
fine-tuning a 650M-parameter model would overfit, and the question being asked
is what the pretrained representation already contains.

This limits what can be concluded. The results describe frozen ESM-2
representations with linear and simple non-linear probes on top. They do not
establish what ESM-2 could achieve if adapted to this task with enough data, and
they should not be read as an upper bound on protein language models for
antimicrobial peptide classification.

Only mean, CLS and mean-max pooling are compared. Attention-weighted pooling,
per-layer representations other than the last, and ensembles across checkpoints
are not examined.

## 8. Computational prediction is not experimental validation

This is the limitation that governs all the others.

No peptide considered in this project has been tested against any organism as
part of this work. No minimum inhibitory concentration has been measured, no
haemolysis or cytotoxicity assay has been performed, and no synthesis has been
attempted.

A predicted score states how closely a sequence resembles the positive class of
one dataset, assembled by one set of filtering decisions, against a negative
class defined by absence of annotation. It is not evidence of antimicrobial
activity. A sequence ranked highly here is a candidate for further reading, not
a candidate antibiotic.

The project does not discover antimicrobial peptides, and it does not design or
optimise them. The prioritisation module ranks sequences that already exist in
public databases and contains no routine for proposing modifications that would
raise a predicted score. Predicted activity and confirmed activity are different
claims, and nothing in this repository supports the second.
