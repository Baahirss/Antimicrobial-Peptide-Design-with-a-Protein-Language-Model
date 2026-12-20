# Antimicrobial Peptide Design with a Protein Language Model

An investigation into how far pretrained protein language model representations
support the computational classification and prioritisation of antimicrobial
peptide sequences.

**This project makes computational predictions. It performs no experiments.** No
peptide considered here has been tested against any organism, and a predicted
score is not evidence of antimicrobial activity. See
[docs/limitations.md](docs/limitations.md).

## The question

Antimicrobial peptides are short, often cationic and amphipathic sequences that
act largely by disrupting microbial membranes. They are of interest as a class
of antibiotics with a mechanism that differs from most small-molecule drugs.
Databases now hold tens of thousands of them, which makes computational triage
worthwhile: deciding which published peptides are worth reading about first is
cheap, and the laboratory work it precedes is not.

Protein language models such as ESM-2 are trained on large unlabelled sequence
databases and produce representations that have proved useful across many
protein prediction tasks. The question this project asks is narrower than
"can a classifier identify antimicrobial peptides", which is already known to be
achievable:

> To what extent can pretrained protein language model representations support
> the computational classification and prioritisation of antimicrobial peptide
> sequences?

That framing is comparative, and it determines the design. Every experiment with
a protein language model is run alongside a composition baseline and a control
in which residue order is destroyed while composition is preserved.

## What I found

**The headline metric cannot distinguish the representations.** On the headline
dataset, cross-validated PR-AUC under a similarity-aware split, random forest:

| Representation | Features | Cross-validated PR-AUC |
|---|---|---|
| amino acid composition + physicochemical | 26 | 0.902 (sd 0.030) |
| frozen ESM-2 8M | 320 | 0.919 (sd 0.014) |
| frozen ESM-2 150M | 640 | 0.918 (sd 0.009) |
| frozen ESM-2 650M | 1,280 | 0.927 (sd 0.012) |

Twenty-six hand-built features reach 0.902; an 80-times larger model reaches
0.927. The benchmark is close to saturated, and differences of this size are not
a sound basis for ranking representations.

Repeating the experiment across five seeds makes that concrete. On the held-out
test set the composition baseline averages PR-AUC 0.984 and ESM-2 650M averages
0.981, with the larger model's spread 2.7 times wider (range 0.034 against
0.016). On the single held-out draw that is usually quoted as a headline figure,
the pretrained representation is neither more accurate nor more stable here.

**The shuffled-sequence control is informative where the headline metric is
not.** Retraining each representation on composition-preserving shuffles of the
same sequences, cross-validated PR-AUC, logistic regression:

| Representation | Real sequences | Shuffled | Drop |
|---|---|---|---|
| amino acid composition + physicochemical | 0.863 | 0.837 | 0.025 |
| frozen ESM-2 8M | 0.904 | 0.842 | 0.063 |
| frozen ESM-2 150M | 0.901 | 0.809 | 0.091 |
| frozen ESM-2 650M | 0.912 | 0.785 | 0.127 |

The drop grows monotonically with model size. Composition features barely move,
as they must, since they are nearly order-invariant by construction. ESM-2's
dependence on residue order rises steadily with scale and at 650M is five times
the baseline's.

So pretrained representations do encode substantially more order-dependent
information than composition descriptors, and the amount scales with model size
— but on a benchmark this separable, that extra information buys almost no
measurable accuracy. The representation is richer; the task is not hard enough
to reward it.

**The finding survives the dataset definition it was built on.** The strict
positive-set filter excludes disulphide-bonded peptides, which leaves 11%
cysteine among the positives against 38% among the negatives — an artefact of
the filtering, not a property of antimicrobial peptides. Rebuilding the whole
experiment under a permissive scope that keeps those peptides, where the figures
are 45% and 37% and the confound is gone, changes no accuracy figure by more
than 0.019 and leaves the order-sensitivity drop at 0.121 against 0.127. Both
scopes are reported throughout.

**Similarity-aware splitting matters, and the dataset construction matters
more.** Clustering at 70% identity leaves zero clusters spanning the train and
test partitions, against 89 under a random split, and the cross-validated
estimate falls by 0.006 to 0.022 as a result. Separately, the strict
positive-set filter turned out to introduce a cysteine confound that is an
artefact of the filtering rather than of biology; this is quantified in
[docs/methodology.md](docs/methodology.md) section 3.3.

## Repository layout

```
src/antimicrobial_peptide_design/
    config.py                   all paths, thresholds, seeds and scope presets
    data_sources.py             DBAASP and UniProt retrieval
    data_loader.py              parsing raw downloads into a shared schema
    preprocessing.py            filtering, deduplication, negative sampling
    sequence_features.py        composition and physicochemical descriptors
    similarity_split.py         clustering and homology-aware partitioning
    embedding_extractor.py      frozen ESM-2 embeddings with disk caching
    experiments.py              dataset loading and feature assembly
    model_training.py           classifiers and cluster-grouped cross-validation
    evaluation.py               metrics, bootstrap intervals, comparison tables
    candidate_prioritisation.py ranking existing sequences for further study
    visualisation.py            figures

scripts/
    download_data.py               retrieve the raw data
    prepare_data.py                build the labelled datasets and splits
    clustering_threshold_sweep.py  evidence for the identity threshold
    explore_data.py                exploratory figures and summary
    train_models.py                train and evaluate one representation
    evaluate_models.py             assemble the comparison tables
    repeat_experiments.py          repeat across seeds to measure the spread

docs/
    research_background.md      literature and database review
    methodology.md              how everything was done, and why
    results.md                  every table, with what each one means
    limitations.md              what this project does not establish
    references.md               sources, and how each one was used

notebooks/
    01_data_exploration.ipynb
    02_baseline_models.ipynb
    03_protein_language_model.ipynb
    04_controls_and_sensitivity.ipynb
    05_candidate_prioritisation.ipynb

tests/                          186 tests
outputs/
    figures/                    generated figures
    reports/                    JSON reports and results tables
```

## Reproducing the results

Requires Python 3.11 or later. A CUDA GPU is used when available and the code
falls back to CPU otherwise; the embedding step is much slower on CPU.

```
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The CUDA build of PyTorch must be installed from the PyTorch index first,
otherwise the default wheel is CPU-only.

```
python scripts/download_data.py
python scripts/prepare_data.py --scope strict
python scripts/explore_data.py
python scripts/train_models.py --representation composition
python scripts/train_models.py --representation esm2_650m
python scripts/evaluate_models.py
python scripts/repeat_experiments.py --representation esm2_650m
```

`prepare_data.py` builds all four dataset variants: both class ratios crossed
with both negative sampling strategies. Because clustering is slow, it also
takes `--ratio` and `--sampling` to build one variant at a time, and
`--skip-existing` to resume an interrupted run without repeating the clustering
already done.

The full set of results in
[docs/results.md](docs/results.md) also needs the other two ESM-2 sizes, the two
alternative pooling strategies, and the 1:3 ratio:

```
python scripts/train_models.py --representation esm2_8m
python scripts/train_models.py --representation esm2_150m
python scripts/train_models.py --representation esm2_650m --pooling cls
python scripts/train_models.py --representation esm2_650m --pooling mean_max
python scripts/train_models.py --representation composition --ratio 3
```

**On runtime.** Clustering is by far the slowest step, and on the larger
datasets it dominates everything else combined. The internal implementation is
pure Python: it aligns every sequence pair that survives a shared 3-mer
prefilter, and at a 70% identity threshold on peptides this short that prefilter
removes roughly 85% of pairs, not more. Cost grows close to quadratically in the
number of sequences, and with the product of the two lengths per alignment.

Measured on the hardware below:

| Dataset | Sequences | Clustering time |
|---|---|---|
| strict 1:1 length-matched | 1,722 | 3.5 min |
| strict 1:1 unmatched | 1,722 | 5.6 min |
| strict 1:3 length-matched | 3,444 | 12 min |
| strict 1:3 unmatched | 3,444 | 23 min |
| permissive 1:1 length-matched | 4,976 | 81 min |

Everything else is minutes. Extracting ESM-2 650M embeddings for the headline
dataset takes under two minutes on the GPU, and training all three classifiers
with five-fold cross-validation takes a similar time.

**Install MMseqs2 and put it on `PATH` if you intend to build the larger
variants.** The pipeline detects it and uses it in place of the internal
clusterer, which turns the slowest runs above into seconds. The internal
implementation exists so that the project has no hard external dependency and
runs on Windows unmodified, not because it is the better clustering tool, and
its cost is the main practical limitation of this repository as it stands.

Embeddings are cached on disk under a hash of the sequences, the model and the
pooling strategy, so a representation is only extracted once. Because the models
are never fine-tuned, that cache is exact rather than an approximation.

The pipeline is modular: the positive-set scope, the class ratio, the negative
sampling strategy, the representation and the pooling strategy are each selected
on the command line and can be changed independently.

Tests:

```
python -m pytest tests/ -q
python -m pytest tests/ -q -m "not requires_model"   # skips tests that download a checkpoint
```

## Data

No sequence data is committed. DBAASP permits redistribution with attribution
and UniProt is CC BY 4.0, but keeping the repository free of data means the
provenance of every dataset is the download script and its manifest rather than
a file of uncertain vintage. See [data/README.md](data/README.md) for the
required DBAASP acknowledgement and the directory layout.

## Hardware used

NVIDIA RTX 4070 Laptop GPU (8 GB), Intel Core i7-14650HX, Windows 11. PyTorch
2.11.0+cu128. The 650M checkpoint is the largest ESM-2 model that fits this GPU
comfortably in half precision alongside a batch of peptide-length sequences.

## Licence

MIT, covering the source code only. Sequence data retrieved by the scripts
remains subject to the terms of its original sources.
