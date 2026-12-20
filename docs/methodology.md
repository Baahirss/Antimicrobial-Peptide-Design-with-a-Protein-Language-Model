# Methodology

This document describes how the datasets were assembled, how the sequences were
represented, how the models were trained and how they were evaluated. It is
written so that a reader can reproduce the pipeline from the raw databases, and
so that every decision that could plausibly have gone the other way is stated
along with the reason it did not.

Figures quoted here were produced by running the code in this repository. Where
a result is not yet available, this document says so rather than anticipating
it. The reports under `outputs/reports/` record the configuration that produced
each number.

## 1. Research question

To what extent can pretrained protein language model representations support the
computational classification and prioritisation of antimicrobial peptide
sequences?

The question is deliberately comparative. It is not whether a classifier can
separate antimicrobial peptides from other sequences, which is already known to
be achievable, but whether a pretrained representation contributes anything that
simpler sequence descriptors do not. That framing determines the design: every
experiment with a protein language model is run alongside a composition baseline
and a control in which residue order is destroyed.

## 2. Data sources

### 2.1 Positive class

Positives come from **DBAASP**, the Database of Antimicrobial Activity and
Structure of Peptides, retrieved through its REST API at `https://dbaasp.org/`.
DBAASP was selected over the alternatives for one decisive reason: its terms
permit redistribution with attribution, whereas APD6 reserves all rights and
permits only citation. DRAMP 4.0 was not reachable during this work, from the
development machine or from an independent network, so it was ruled out as a
primary source rather than cited as though it had been consulted.

The listing was restricted to monomeric peptides with `synthesisType` of
`Ribosomal`, which yielded 3,270 records. Ribosomal synthesis was required
because the project reasons about sequences as gene products; a synthetic
peptide with no ribosomal origin is a different kind of object, and mixing the
two would make the positive class harder to characterise rather than larger in
any useful sense.

Two filters available in the DBAASP listing interface, `unusualAminoAcid` and
`intraChainBond`, return no records when applied and were therefore not used.
Those properties are instead read from each peptide's detail record, which also
meant downloading all 3,270 detail records individually. The web export
interface caps at 2,000 records, so the API was the only viable route.

### 2.2 Negative class

Negatives come from **UniProtKB/Swiss-Prot** reviewed entries of length 10 to
60, retrieved through the UniProt REST API, with entries carrying any of the
keywords `Antimicrobial`, `Antibiotic`, `Antiviral protein`, `Fungicide`,
`Defensin` or `Bacteriocin` excluded. This yielded 16,098 records.

**These are presumed negatives, not confirmed negatives.** A Swiss-Prot entry
without an antimicrobial annotation has not been shown to lack antimicrobial
activity; it has not been tested, or the test was not recorded. The distinction
is not a formality. Antimicrobial activity is under-annotated, so an unknown
fraction of the negative class is mislabelled, and that fraction is not
estimable from the data. Every figure reported in this project is conditional on
a negative class defined by absence of annotation, and the label basis is
recorded per row in the dataset files as
`presumed_negative_no_antimicrobial_annotation`.

This is the limitation that most constrains what the project can claim. A
classifier that appears to separate the classes well may be separating
"annotated as antimicrobial" from "not annotated as antimicrobial", which is a
statement about the literature as much as about the peptides.

## 3. Filtering

### 3.1 Positive-set scope

The governing principle is that a peptide is kept only when its amino acid
sequence is a complete description of the molecule that was tested. A
sequence-only model sees nothing but the string, so training it against a label
determined partly by information the string does not carry would be training it
on something it cannot explain.

That principle does not fall the same way for every modification, and the
project therefore defines two scopes rather than one.

Some modifications make the string an incomplete description. A non-standard or
D-amino acid is not the residue the string names. An N-terminal acetyl, formyl
or fatty acyl group is a chemical group the string does not mention. A thioether
bond, as in the lantibiotics, involves post-translationally altered residues.
These are excluded under **both** scopes.

Other modifications leave the string complete. A disulphide bond forms between
two cysteines that are already present in the sequence, and in a natural peptide
it forms because those cysteines are there; it changes the fold, not the
sequence. C-terminal amidation is a standard post-translational modification of
a ribosomally synthesised sequence. The **strict** scope excludes these; the
**permissive** scope keeps them.

The strict scope was the one originally specified, on the argument that a
narrower but internally consistent dataset is preferable. Running it revealed a
cost that was not anticipated, described in section 3.3.

Filter counts, strict scope:

| Filter | Remaining | Removed |
|---|---|---|
| raw DBAASP records (ribosomal monomers) | 3,270 | — |
| requires measured activity against a named species | 3,224 | 46 |
| excludes N-terminal modifications | 3,132 | 92 |
| excludes disallowed C-terminal modifications | 2,283 | 849 |
| excludes unusual amino acids | 2,170 | 113 |
| excludes disallowed bond types | 913 | 1,257 |
| requires standard amino acids only | 913 | 0 |
| requires length 10 to 60 | 861 | 52 |
| removes exact duplicate sequences | 861 | 0 |

Filter counts, permissive scope:

| Filter | Remaining | Removed |
|---|---|---|
| raw DBAASP records (ribosomal monomers) | 3,270 | — |
| requires measured activity against a named species | 3,224 | 46 |
| excludes N-terminal modifications | 3,132 | 92 |
| excludes disallowed C-terminal modifications | 3,128 | 4 |
| excludes unusual amino acids | 2,987 | 141 |
| excludes disallowed bond types | 2,750 | 237 |
| requires standard amino acids only | 2,750 | 0 |
| requires length 10 to 60 | 2,602 | 148 |
| removes exact duplicate sequences | 2,488 | 114 |

A peptide is treated as a positive only when DBAASP records an activity
measurement against a named target species. DBAASP also holds peptides
characterised only for cytotoxicity, which are not antimicrobial positives.

### 3.2 Negative-pool filtering

| Filter | Remaining | Removed |
|---|---|---|
| raw UniProt records | 16,098 | — |
| requires standard amino acids only | 15,513 | 585 |
| requires length 10 to 60 | 15,513 | 0 |
| removes exact duplicate sequences | 11,452 | 4,061 |
| removes sequences also present among the positives | 11,427 | 25 |

The 25 sequences present in both sets are removed from the negative pool rather
than from the positives, because a measured activity is stronger evidence than
an absent annotation.

### 3.3 A confound introduced by the strict scope

The strict scope removes 1,257 bonded peptides from the positive set,
overwhelmingly the disulphide-rich ones, while nothing removes cysteine-rich
sequences from the negative pool. The result is a cysteine imbalance that is an
artefact of the filtering rather than a property of antimicrobial peptides:

| | strict | permissive |
|---|---|---|
| positives containing cysteine | 99 of 861 (11%) | 1,108 of 2,488 (45%) |
| negatives containing cysteine | 328 of 861 (38%) | 38% |

Under the strict scope, cysteine frequency alone reaches a held-out PR-AUC of
0.745. Removing that single feature lowers the full composition model from 0.977
to 0.972, so cysteine is not the sole driver of performance, but the confound is
real and it is self-inflicted.

This is reported rather than silently corrected, and both scopes are carried
through the experiments, so that the effect of the decision on the conclusions is
measured rather than assumed.

## 4. Negative sampling and class ratio

Negatives are sampled from the filtered pool at two ratios and by two
strategies, giving four dataset variants per scope.

The **ratios** are 1:1, used as the headline, and 1:3 as a sensitivity
experiment. Both are artificial. Antimicrobial peptides are a small minority of
all short peptide sequences, so a balanced dataset overstates the prevalence by
a wide margin, and every metric computed on it is conditional on that choice.
PR-AUC is reported alongside ROC-AUC precisely because PR-AUC falls as the
positive class becomes rarer while ROC-AUC does not, which makes the dependence
visible rather than hidden.

The **strategies** are length-matched and unmatched random sampling.
Length-matched sampling draws negatives to match the positive length
distribution in 5-residue bins, so that a classifier cannot succeed by learning
the length distribution. In the headline dataset the matching works: positives
average 27.67 residues, negatives 27.71. The unmatched comparison is kept
because the difference between the two measures how much of a reported result
rests on length.

Any shortfall in a length bin is recorded in the preprocessing report rather
than absorbed silently.

## 5. Train and test splitting

### 5.1 Why a random split is insufficient

Antimicrobial peptides occur in families of close variants. A random split
places members of the same family on both sides of the partition, and a model
then succeeds in part by recognising sequences it has effectively already seen.
The resulting estimate is optimistic, and the degree of optimism is not
knowable from the estimate itself.

### 5.2 Clustering

Sequences are clustered by pairwise identity and whole clusters are assigned to
one partition. Identity is defined as the number of identical residues in the
best local alignment divided by the length of the shorter sequence. Alignment is
Smith-Waterman with match +2, mismatch −1 and gap −2, preceded by a shared
3-mer prefilter using the CD-HIT counting bound. Clusters are formed by
union-find over pairs above the threshold.

Where MMseqs2 is available on the system it is used instead, which is faster;
the internal implementation exists so that the pipeline has no hard external
dependency and runs on Windows without additional installation.

### 5.3 Choice of identity threshold

The threshold was chosen from a measured sweep rather than taken from
convention. Thresholds commonly used for full-length proteins are far too
permissive for peptides of 10 to 60 residues. Measured on the 861 strict
positives:

| Threshold | Clusters | Largest cluster | Sequences in multi-member clusters |
|---|---|---|---|
| 0.4 | 111 | 728 | 768 (89%) |
| 0.5 | 255 | 536 | 648 (75%) |
| 0.6 | 434 | 67 | 526 (61%) |
| **0.7** | **543** | **31** | **434 (50%)** |
| 0.8 | 630 | 14 | 334 (39%) |
| 0.9 | 711 | 12 | 233 (27%) |

At 40% identity, transitive chaining merges 728 of the 861 positives into a
single cluster. A cluster holding 85% of the data cannot be assigned to one
partition, so a cluster-based split becomes impossible rather than merely
conservative. 0.7 is the point at which no runaway cluster remains while half
the positives are still recognised as family members, which is the leakage worth
preventing. `scripts/clustering_threshold_sweep.py` reproduces the table.

### 5.4 Both splits are retained

Each prepared dataset file carries both a `similarity_aware_split` and a
`random_split` column. The similarity-aware split is used for every reported
result; the random split is retained because the difference between them is one
of the project's findings. On the headline dataset:

| Split | Train | Test | Clusters present in both partitions |
|---|---|---|---|
| similarity-aware | 1,378 | 344 | **0** |
| random | 1,378 | 344 | **89** |

Cross-validation folds inside the training partition are grouped by cluster for
the same reason. A similarity-aware split with randomly drawn folds would still
leak at every fold boundary, and the cross-validated estimate would be
optimistic for exactly the reason the split was designed to avoid.

## 6. Sequence representations

### 6.1 Composition baseline

Twenty amino acid frequencies, sequence length, net charge, charge density, mean
Kyte-Doolittle hydropathy, hydrophobic moment on the Eisenberg consensus scale
at an assumed 100° helical periodicity, and aromaticity: 26 features. A variant
adds all 400 dipeptide frequencies.

Net charge counts lysine and arginine as +1, aspartate and glutamate as −1, and
histidine as +0.1, the last reflecting its partial protonation near neutral pH.

### 6.2 Protein language model embeddings

ESM-2 checkpoints at 8M, 150M and 650M parameters
(`facebook/esm2_t6_8M_UR50D`, `facebook/esm2_t30_150M_UR50D`,
`facebook/esm2_t33_650M_UR50D`). The 650M checkpoint is the largest that fits
the available 8 GB of VRAM comfortably in half precision alongside a batch of
peptide-length sequences.

**The models are frozen.** No fine-tuning is performed. With 861 positives in
the strict scope, fine-tuning a 650M-parameter model would be an exercise in
overfitting, and the question being asked is what the pretrained representation
already contains, not what it can be adapted to.

Per-residue outputs are pooled to a fixed-length vector by one of three
strategies: mean, the CLS token, or mean concatenated with max. Beginning- and
end-of-sequence tokens are masked out before mean pooling, as is padding.
Padding invariance was verified numerically: in single precision, the largest
difference between a sequence embedded alone and the same sequence embedded in a
padded batch is 3.6 × 10⁻⁷.

The pooling layer of the checkpoint is not loaded, because it is not part of the
pretrained weights and loading it would introduce randomly initialised
parameters.

Embeddings are cached on disk under a SHA-256 key over the sequences, the model
and the pooling strategy. Because the model is never fine-tuned, a sequence's
embedding never changes between experiments, so the cache is exact rather than
an approximation.

## 7. Classifiers

Three classifiers are compared: logistic regression, random forest, and a
support vector machine with an RBF kernel.

Logistic regression is included as the simplest thing that could work. If a
pretrained representation carries the signal, a linear probe on top of it should
already find most of it, and a large gap between the linear and non-linear
models is itself informative about the representation.

Every classifier is wrapped in a pipeline whose first step is standardisation.
Scaling the whole dataset before splitting would leak the test partition's mean
and variance into training; keeping the scaler inside the pipeline makes that
impossible rather than merely unlikely.

Class weighting is applied rather than resampling, which matters mainly at the
1:3 ratio. The support vector machine is wrapped in a calibrator, because a
decision function cannot be used for PR-AUC.

## 8. Evaluation

### 8.1 Metrics

Accuracy, precision, recall, F1, ROC-AUC and PR-AUC. **PR-AUC is the primary
metric.** The class balance in these datasets is an artefact of the sampling
rather than a property of the world, and under a realistic prevalence ROC-AUC
flatters a classifier because the large true-negative count inflates
specificity. PR-AUC responds to the positive class directly. ROC-AUC is reported
alongside it because that is what the published comparisons quote.

Thresholded metrics are reported at an explicitly stated decision threshold
rather than silently at 0.5, because 0.5 is meaningful only when the training
prevalence matches the deployment prevalence, which here it does not.

### 8.2 Uncertainty

Every point estimate is reported with a 95% bootstrap percentile interval over
1,000 resamples of the test set. A single accuracy figure on a test set of a few
hundred sequences carries a sampling error wide enough to swallow most of the
differences this project is trying to measure, so a difference reported without
an interval would not be evidence of anything.

Experiments are repeated across five seeds (42 to 46), which changes the
negative sample, the split and the model initialisation. The spread across seeds
measures something the bootstrap cannot: how much of a result depends on choices
that were arbitrary.

### 8.3 The shuffled-sequence control

Every representation is also trained on composition-preserving shuffles of the
same sequences. Shuffling keeps the amino acid composition exactly and destroys
residue order, so a representation that scores as well on shuffled sequences as
on real ones is reading composition and nothing more, whatever model produced
it.

This control is the one that makes the research question answerable. Composition
features are largely order-invariant by construction, so their score is expected
to be nearly unchanged; a protein language model embedding has no such guarantee,
and the size of its drop is a direct measure of the order-dependent information
it contributes.

## 9. Reproducibility

- All random seeds are fixed in `config.py`: `RANDOM_SEED = 42`, repetition
  seeds 42 to 46.
- Every filtering decision, sampling report, clustering report and split summary
  is written to `outputs/reports/` as JSON, including the scope, the clustering
  threshold and the seed that produced it.
- Dataset files are named after the scope, ratio and sampling strategy, and
  carry both split columns, so a dataset file is self-contained.
- No sequence data is committed. `scripts/download_data.py` retrieves it and
  writes a manifest recording what was retrieved and when.
- The pipeline is modular by design: the positive-set scope, negative sampling,
  splitting and model training are selected independently on the command line,
  so any one can be changed without touching the others.

## 10. What this methodology cannot establish

The project makes computational predictions. It performs no experiments, and no
peptide considered here has been tested against any organism as part of this
work.

A predicted score states how closely a sequence resembles the positive class of
one dataset, built by one set of filtering decisions, against a negative class
defined by absence of annotation. It is not evidence of antimicrobial activity.
A high-scoring sequence is a candidate for reading about, not a candidate
antibiotic, and the project does not discover, design or optimise antimicrobial
peptides.

The ranking module reflects this: it scores sequences that already exist in
public databases and contains no routine that proposes modifications to raise a
predicted score. That absence is a scope decision, and a test in the suite
records it so that adding one would be a deliberate act rather than drift.
