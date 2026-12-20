# Research Background

This document records the literature and technical review I carried out before implementing
anything. Its purpose is to establish what is already known about computational antimicrobial
peptide (AMP) classification, which public data sources can legitimately be used in a public
repository, which pretrained protein language models are practical on my hardware, and what
methodological problems the project has to avoid. The proposed research question and methodology
at the end follow from this review.

All factual claims below were checked against the cited sources or against the live resources on
19 December 2026. Where a resource could not be reached, this is stated rather than assumed.

---

## 1. Scientific background

### 1.1 What antimicrobial peptides are

Antimicrobial peptides are short amino acid sequences, typically between about 10 and 50 residues,
that are produced by essentially all classes of organisms as part of innate immune defence. They
are described by the same alphabet as any other protein: a sequence over the twenty standard amino
acids, read from the N-terminus to the C-terminus. A peptide such as

```
GIGKFLHSAKKFGKAFVGEIMNS
```

is therefore both a biological object and a string, and this dual nature is what makes
sequence-based machine learning applicable.

Many well-characterised AMPs share recurring physicochemical features: a net positive charge at
physiological pH, a high proportion of cationic residues (lysine, arginine), and a substantial
hydrophobic fraction that allows the peptide to partition into a membrane. The dominant proposed
mechanism for a large fraction of known AMPs is disruption of the microbial membrane rather than
inhibition of a specific intracellular target. Santos-Júnior et al. report that the peptides they
validated experimentally killed bacteria by disrupting their membranes [8].

These are tendencies, not rules. There are known AMPs that are neutral or anionic, and there are
many cationic, amphipathic peptides with no antimicrobial activity. This is the reason the
classification problem is non-trivial: the obvious composition-based signal exists, but it is not
sufficient.

### 1.2 Why the problem is of interest

Interest in AMPs is driven by antimicrobial resistance. Because membrane disruption is a physical
mechanism rather than a single molecular target, resistance is thought to be harder to acquire than
for conventional antibiotics, although this claim should be treated carefully and is not something
this project can test.

The practical bottleneck is throughput. Experimental determination of antimicrobial activity
requires synthesising a peptide and measuring, for example, a minimum inhibitory concentration
against a defined organism. The sequence space of even a 20-residue peptide is 20^20, so exhaustive
testing is impossible. Computational prioritisation is therefore used to reduce an intractably large
candidate space to a list short enough to be tested in a laboratory.

Two recent studies illustrate the scale at which this is now done. Ma et al. screened human gut
microbiome data with an ensemble of natural language processing architectures and reported
experimental validation of a substantial fraction of their synthesised candidates [7].
Santos-Júnior et al. scanned 63,410 metagenomes and 87,920 prokaryotic genomes to build AMPSphere,
a catalogue of 863,498 non-redundant candidate peptides, and validated a sample of these
experimentally [8].

It is important to state plainly what this project is and is not. It is a computational
classification and prioritisation study. A model output is a prediction, not evidence of
antimicrobial activity. No claim of antimicrobial activity can be made for any sequence without
experimental measurement, and no such claim will be made anywhere in this repository.

---

## 2. Related work

### 2.1 Feature-based machine learning

The earliest and still widely used approach represents a peptide by hand-designed descriptors —
amino acid composition, dipeptide composition, net charge, hydrophobicity scales, amphipathicity
measures such as the hydrophobic moment — and trains a classical classifier on those features.

Xu et al. carried out a systematic assessment of machine learning methods for AMP prediction and
re-trained a range of algorithms on a common dataset under five-fold cross-validation, because the
published tools had each been trained on different data and were therefore not directly comparable
[6]. They found random forest, support vector machines and XGBoost to perform comparatively well,
and noted that these are the algorithms most frequently chosen by published AMP prediction tools.

This result matters for the present project in two ways. First, it means a composition-based
classical classifier is a serious baseline, not a straw man. Second, it establishes that comparing
methods trained on different datasets is not meaningful, which is why the comparison in this project
must be run on a single dataset and a single split.

### 2.2 Deep learning on raw sequence

AMPlify [9] is a representative deep learning approach: a bidirectional LSTM with two attention
mechanisms, trained on known AMPs and a selected non-AMP set, combined in an ensemble. The authors
applied it to the bullfrog genome and reported that four of sixteen novel candidates showed
antimicrobial potency against at least one tested organism, including a multidrug-resistant
*Escherichia coli* isolate. This is a useful reference point for what a realistic hit rate looks
like when computational prioritisation is followed by experiment.

### 2.3 Protein language models

Protein language models are transformer models trained by self-supervision on large unlabelled
protein sequence corpora. ESM-2 is trained with a masked token objective: residues are randomly
masked and the model is trained to predict their identity from context [1]. ProtT5 is trained on
UniRef50 with a comparable masked objective within an encoder–decoder architecture [2]. In both
cases, the pretrained model is not a classifier. Its usefulness here is that its internal
representations, extracted as per-residue vectors, encode information learned from the whole
corpus — information that is not available to a classifier that only sees the training peptides.

Two ways of using such a model exist. The representations can be extracted once from a frozen model
and used as input features to a separate classifier, or the whole model can be fine-tuned end to end
for the classification task. AMP-BERT [10] takes the second route, fine-tuning ProtBERT-BFD for AMP
classification and using the attention weights for residue-level interpretation.

Medina-Ortiz et al. [11] is the most directly relevant peer-reviewed comparison I found. They
evaluated embeddings from seven pretrained models (including ProtT5 variants and ESM-1b) against
non-language-model encodings — one-hot encoding, physicochemical property encodings and
FFT-transformed physicochemical encodings — across twenty-one peptide activity tasks drawn from
Peptipedia, reporting average precision above 83% and an average Matthews correlation coefficient
of about 0.7. They report that the ProtT5 and ESM-1b embeddings achieved the highest performance
across the evaluated metrics, and that random forest and extra trees were the strongest downstream
classifiers. Their deep learning comparison (CNN, Bi-LSTM, Bi-GRU, CNN+LSTM on the same embeddings)
performed better in validation but generally worse on the independent test set, which they attribute
to overfitting.

Two points from that paper shape this project's design. The downstream classifier on frozen
embeddings was competitive with, and on held-out data often better than, a deep network on the same
embeddings. And the model that produced the embeddings mattered more than the classifier placed on
top of them.

I should also record where the evidence is weaker. Searching for direct ESM-2-versus-composition
comparisons on AMP data returns a large number of preprints and unreviewed public repositories.
Those report AUC gains of a few points for embeddings over amino acid composition, but I have not
treated them as established results, and this project will measure the comparison on its own data
rather than cite them.

### 2.4 The negative data problem

The single most important methodological finding in this review is Sidorczuk et al. [5]. Their
argument is that there is almost no such thing as a sequence experimentally annotated as a
*non*-AMP. Negative sets are therefore constructed by rules — usually filtering some larger
database and then sampling from it. The authors generated 660 models from twelve architectures, one
positive set and eleven negative sampling methods, and showed that when the training set and the
benchmark set are built with the same or a similar negative sampling procedure, measured performance
is inflated. Their conclusion is that published AMP benchmarks are biased and that it is not
currently known which published model is most accurate.

This has a direct consequence. Any headline number this project produces is conditional on how the
negative set was built, and a high AUROC is partly a statement about the negatives. The negative
construction must therefore be stated explicitly, the same negatives must be used for every model
compared, and the result must not be presented as a general statement about AMP prediction.

---

## 3. Dataset comparison

I checked each candidate source directly rather than relying on the papers alone. Reachability was
tested from the machine this project will run on.

| Source | Content | Programmatic access | Reachable (19 Dec 2026) | Redistribution |
|---|---|---|---|---|
| DBAASP [3] | 24,867 monomer peptide records with sequences, activity measurements, target organisms, haemolytic and cytotoxic data, terminal modifications | REST API at `https://dbaasp.org/peptides?offset=&limit=`, OpenAPI at `/v3/api-docs` | Yes, verified | Explicitly unrestricted with attribution |
| DRAMP 4.0 [4] | General, patent, clinical and specific AMP subsets | Website download page; data also deposited under CC BY | **No** — connection timed out from this machine and from an independent network | CC BY per the paper |
| APD6 [12] | 6,309 peptides as of Jan 2026, including 3,379 natural AMPs; FASTA files by source organism | Static FASTA files under `aps.unmc.edu/assets/sequences/` | Yes, verified | "All Rights Reserved"; use permitted with citation, no redistribution licence |
| AMPSphere [8] | 863,498 non-redundant candidate peptides from metagenomes | Public download site | Yes, verified | CC BY (paper) |
| UniProtKB / Swiss-Prot [13] | Reviewed protein and peptide sequences with functional annotation | REST API at `https://rest.uniprot.org/uniprotkb/search` | Yes, verified | CC BY 4.0 |

### 3.1 What each source is actually for

**DBAASP** is the strongest candidate for the positive set. Its data access policy states that the
data "may be accessed, downloaded, copied, used, adapted, and redistributed without restriction"
provided DBAASP is acknowledged. I verified the API returns structured JSON including sequence,
sequence length, complexity (monomer or multimer), synthesis type, N- and C-terminal modifications,
target activities and haemolytic or cytotoxic measurements. The listing endpoint supports filters
including `complexity.value`, `synthesisType.value`, `sequenceLength.value` and
`unusualAminoAcid.value`, which is enough to select a clean set of unmodified, ribosomally
synthesised monomers. The web export is capped at 2,000 records, so the API is the correct route.

**DRAMP 4.0** is well documented and CC BY licensed, but its host did not respond from either
network I tested. A pipeline that depends on it would not currently be reproducible, so it cannot be
the primary source. It is worth revisiting as a secondary source if the host becomes reachable.

**APD6** is reachable and provides clean, curated FASTA files directly. Its terms state copyright is
reserved and ask only for citation. That is enough to download and use it locally, but not clearly
enough to redistribute the sequences inside a public GitHub repository. The practical consequence is
that no raw AMP data should be committed to the repository from any source; the repository ships the
download code, not the data.

**AMPSphere** is a catalogue of *computational candidates*, not of experimentally confirmed AMPs,
with only a sampled subset validated. It must not be used as positive training labels. It is,
however, an appropriate source of genuinely unseen sequences for the prioritisation demonstration in
Section 6.

**UniProtKB/Swiss-Prot** is the only realistic source of negatives. It is reviewed, annotated, CC BY
4.0 licensed and queryable by length and by keyword, which allows antimicrobial-annotated entries to
be excluded explicitly rather than by hoping they are absent.

### 3.2 Labels are not directly comparable across sources

The databases do not use a common label. DBAASP records quantitative activity against named target
organisms under named assay conditions. APD records curated peptides "with known activity". DRAMP
separates subsets by provenance rather than by measured activity. A peptide may therefore be present
in two databases with different supporting evidence, and merging them naively would produce a label
whose meaning is undefined. The project will treat one source as definitional for the positive label
and will not silently union several.

---

## 4. Model comparison

The relevant constraint is the hardware. The target machine has an NVIDIA RTX 4070 Laptop GPU with
8,188 MiB of VRAM, an Intel Core i7-14650HX and Windows 11. I confirmed the GPU is visible through
`nvidia-smi` (driver 621.01). I also confirmed that the currently installed PyTorch in the system
Python is `2.11.0+cpu`, so `torch.cuda.is_available()` returns `False`; a CUDA build must be
installed into a project virtual environment before any GPU work.

| Model | Params | Embedding dim | Approx. weight size | Fits in 8 GB for inference | Notes |
|---|---|---|---|---|---|
| ESM-2 `t6_8M_UR50D` | 8M | 320 | ~30 MB | Easily | Useful for fast iteration and as an ablation |
| ESM-2 `t12_35M_UR50D` | 35M | 480 | ~140 MB | Easily | |
| ESM-2 `t30_150M_UR50D` | 150M | 640 | ~600 MB | Easily | |
| ESM-2 `t33_650M_UR50D` | 650M | 1280 | ~2.6 GB (fp32) | Yes, inference only | Largest sensible choice here |
| ESM-2 `t36_3B_UR50D` | 3B | 2560 | ~11 GB (fp32) | No | Would require heavy quantisation |
| ProtT5-XL-UniRef50 | ~3B (T5-XL) | 1024 | ~11 GB fp32, ~5.5 GB fp16 encoder-only | Marginal | Encoder-only half-precision variant is the only viable form |

Notes on the table: ESM-2 layer counts and the 1280-dimensional hidden size of the 650M checkpoint
are stated in the model documentation, and the Hugging Face repository for
`facebook/esm2_t33_650M_UR50D` is labelled MIT. ESM-2 also has a position limit of 1,024 tokens,
which is far above any peptide length in this project and therefore not a constraint. Approximate
weight sizes above are derived from parameter counts and precision, except for the 650M checkpoint
where the published file size is about 2.61 GB.

### 4.1 Model choice

The intended choice is **ESM-2 650M (`facebook/esm2_t33_650M_UR50D`), used frozen, with embeddings
extracted once and cached**, with the 8M and 150M checkpoints retained as an explicit ablation over
model scale.

The reasoning:

1. **It fits with room to spare.** At inference only, in half precision, the 650M model occupies
   roughly 1.3 GB of VRAM for weights. Peptides are short, so activations are small and batches can
   be large. There is no optimiser state because the model is frozen.
2. **Freezing is the defensible scientific choice, not just the cheap one.** The research question
   asks whether pretrained representations are useful. Freezing isolates the contribution of the
   representation from the contribution of task-specific training. It also removes a large source of
   variance: fine-tuning a 650M model on a few thousand short peptides would overfit readily, and
   Medina-Ortiz et al. observed exactly that pattern — stronger validation performance, weaker
   held-out performance — for deeper models on the same embeddings [11].
3. **Caching makes the experiments cheap.** Embeddings are extracted once. Every downstream
   experiment, cross-validation fold, seed repetition and ablation then runs on cached arrays in
   seconds on CPU. This is what makes a proper uncertainty analysis affordable on a laptop.
4. **ProtT5-XL is not worth the cost here.** Only the half-precision encoder-only variant would fit,
   it is roughly four times the download, and the published comparison [11] does not show a decisive
   advantage over ESM-family embeddings on peptide activity tasks. It is recorded as a possible
   extension, not a plan.
5. **Scale is treated as a question, not an assumption.** Including the 8M and 150M checkpoints
   costs little and turns "bigger is better" into a measured result. It is entirely possible that
   the small model is sufficient for peptides this short, and that would be a finding worth
   reporting.

### 4.2 Pooling

A protein language model returns one vector per residue. A fixed-length peptide representation
requires pooling. Mean pooling over residues (excluding the special start and end tokens, and any
padding) is the standard choice and will be the default. Two alternatives will be compared as a
small ablation: the final-layer start-of-sequence token, and the concatenation of mean and maximum
pooling.

There is a specific caveat worth stating in advance. Mean pooling is permutation-invariant with
respect to residue order in a way that makes it structurally similar to amino acid composition. If
mean-pooled ESM-2 embeddings beat an amino acid composition baseline, part of that gain may be
richer per-residue chemistry rather than genuine use of sequence order. A shuffled-sequence control
— scoring peptides whose residues have been randomly permuted, preserving composition exactly — is
included in the experimental design to measure how much of the signal survives when order is
destroyed.

---

## 5. Research question and objectives

**Research question.** To what extent can frozen pretrained protein language model representations
support the computational classification and prioritisation of antimicrobial peptide sequences,
relative to classical sequence-derived features, when evaluated under a homology-aware split?

Three sub-questions follow:

1. Do ESM-2 embeddings improve classification over amino acid composition and physicochemical
   features, and by how much, with what uncertainty?
2. Does any observed advantage survive a homology-aware split, where test peptides are not close
   relatives of training peptides?
3. How much of any advantage depends on residue order rather than composition alone?

**Objectives.**

- Build a reproducible pipeline that downloads, cleans and documents AMP and non-AMP sequence data
  from sources that permit this use.
- Produce a homology-aware train/test split and quantify what random splitting would have
  overstated.
- Implement and evaluate classical baselines and frozen ESM-2 embedding models under one identical
  protocol.
- Report results with confidence intervals and across random seeds, not as single point estimates.
- Demonstrate a prioritisation workflow on unseen sequences, with explicit separation between
  prediction and experimental validation.

---

## 6. Proposed methodology

### 6.1 Data

- **Positives:** DBAASP monomer peptides, ribosomally synthesised, with no unusual amino acids and
  no terminal modifications, length 5–60, sequence composed only of the twenty standard amino acids,
  and at least one reported antimicrobial activity measurement. DBAASP is chosen because it is the
  only source whose terms explicitly permit redistribution and whose API is reachable and
  structured.
- **Negatives:** Swiss-Prot reviewed entries in the same length range, excluding anything annotated
  with antimicrobial, defensin, bacteriocin or related keywords, and excluding any sequence matching
  a positive.
- **Unseen candidate set:** a sample of AMPSphere peptides, used only for the prioritisation
  demonstration and never for training or evaluation.
- **Length matching.** Following Sidorczuk et al. [5], the negative sampling procedure will be
  stated explicitly and a length-matched negative set will be produced alongside the unmatched one,
  so that the sensitivity of the result to negative construction is measured rather than assumed.

Raw and processed data stay in separate directories, raw files are never modified in place, and no
downloaded sequence data is committed to the repository.

### 6.2 Splitting

Random splitting is inadequate because AMP databases contain large families of near-identical
peptides (for example, the magainin and cecropin families), so a random split will place close
homologues on both sides and inflate the measured performance.

The plan is to cluster all sequences with MMseqs2 [14] at a modest identity threshold with coverage
applied to the longer sequence, and to assign whole clusters to a single partition. Both the
homology-aware split and a plain random split will be evaluated, and the difference between them
will be reported as a result in its own right. If MMseqs2 proves awkward to install on Windows, the
fallback is CD-HIT or an explicit pairwise-identity clustering implemented directly; the choice will
be recorded.

### 6.3 Models

Baselines, all on the same split:

- Amino acid composition (20 features) with logistic regression.
- Composition plus dipeptide composition, length, net charge, hydrophobicity and hydrophobic moment,
  with random forest and with a support vector machine.

Protein language model arm:

- Frozen ESM-2 embeddings, mean pooled, cached to disk, with logistic regression and with a small
  gradient boosting model on top.
- Ablations over model scale (8M, 150M, 650M) and pooling strategy.

Both random forest and SVM are included because Xu et al. [6] identified these as the strongest
classical performers in a controlled comparison, so they constitute a fair baseline rather than a
convenient one.

### 6.4 Evaluation

Accuracy alone is inadequate under class imbalance. The protocol reports accuracy, precision,
recall, F1, ROC-AUC, PR-AUC and the confusion matrix, with PR-AUC treated as primary because it is
sensitive to performance on the minority positive class.

Uncertainty is handled in three ways: stratified cross-validation on the development set, bootstrap
percentile confidence intervals on the test metrics, and repetition across several random seeds so
that seed-to-seed variation is visible. Threshold selection is performed on validation data only.

The shuffled-sequence control described in Section 4.2 is run as a planned experiment, not as an
afterthought.

### 6.5 Candidate prioritisation

The prioritisation step scores held-out and previously unseen sequences and ranks them by predicted
probability. The output distinguishes four categories explicitly: known AMPs, known non-AMPs,
unseen sequences, and model-prioritised candidates. A prioritised candidate is a sequence a model
ranked highly. It is not a confirmed antimicrobial peptide, no biological property will be asserted
for it, and the documentation will say so at the point where the ranking is presented, not only in a
limitations section.

---

## 7. Anticipated challenges

1. **Negative set bias.** Addressed by stating the sampling rule, using one negative set across all
   models, and reporting a length-matched sensitivity analysis. It cannot be eliminated.
2. **Homology between splits.** Addressed by cluster-based splitting; residual leakage from remote
   homology below the clustering threshold will remain.
3. **DRAMP being unreachable.** Addressed by not depending on it. If it returns, it becomes a
   cross-check on the positive set rather than a dependency.
4. **Redistribution limits.** Addressed by committing code, not data. This makes reproduction depend
   on external hosts remaining available, which is a genuine reproducibility weakness and will be
   recorded as such, with dataset checksums and record counts stored so a later run can be compared
   to this one.
5. **CUDA setup on Windows.** The installed PyTorch is CPU-only. A project virtual environment with
   a CUDA build is required. The pipeline must detect CUDA at runtime and fall back to CPU cleanly,
   because embedding extraction on CPU is slow but not infeasible for a dataset of this size.
6. **Class imbalance.** The negative pool is far larger than the positive set. The sampling ratio is
   a design decision that affects every metric and will be fixed, documented and varied in a
   sensitivity check.
7. **Modified and non-standard peptides.** Many database AMPs carry C-terminal amidation, D-amino
   acids or cyclisation. A sequence-only model cannot represent these. Filtering them out keeps the
   label meaningful but narrows the scope of the conclusion, and that narrowing must be stated.

---

## 8. What this project cannot establish

- It cannot establish that any sequence has antimicrobial activity. Only experimental measurement
  can.
- It cannot establish which published AMP predictor is most accurate; Sidorczuk et al. [5] show that
  question is not currently answerable from published benchmarks.
- It cannot establish that its own numbers transfer to a different negative set or a different
  database.
- It does not address synthesis, formulation, stability, toxicity or any aspect of therapeutic
  development, and it contains no laboratory guidance of any kind.

---

## References

1. Lin Z, Akin H, Rao R, Hie B, Zhu Z, Lu W, Smetanin N, Verkuil R, Kabeli O, Shmueli Y, dos Santos
   Costa A, Fazel-Zarandi M, Sercu T, Candido S, Rives A. Evolutionary-scale prediction of
   atomic-level protein structure with a language model. *Science*. 2023;379(6637):1123–1130.
   https://doi.org/10.1126/science.ade2574
2. Elnaggar A, Heinzinger M, Dallago C, Rehawi G, Wang Y, Jones L, Gibbs T, Feher T, Angerer C,
   Steinegger M, Bhowmik D, Rost B. ProtTrans: Toward Understanding the Language of Life Through
   Self-Supervised Learning. *IEEE Transactions on Pattern Analysis and Machine Intelligence*.
   2022;44(10):7112–7127. https://doi.org/10.1109/TPAMI.2021.3095381
3. Pirtskhalava M, Amstrong AA, Grigolava M, Chubinidze M, Alimbarashvili E, Vishnepolsky B,
   Gabrielian A, Rosenthal A, Hurt DE, Tartakovsky M. DBAASP v3: database of
   antimicrobial/cytotoxic activity and structure of peptides as a resource for development of new
   therapeutics. *Nucleic Acids Research*. 2021;49(D1):D288–D297.
   https://doi.org/10.1093/nar/gkaa991
4. Ma T, Liu Y, Yu B, Sun X, Yao H, Hao C, Li J, Nawaz M, Jiang X, Lao X, Zheng H. DRAMP 4.0: an
   open-access data repository dedicated to the clinical translation of antimicrobial peptides.
   *Nucleic Acids Research*. 2025;53(D1):D403–D410. https://doi.org/10.1093/nar/gkae1046
5. Sidorczuk K, Gagat P, Pietluch F, Kała J, Rafacz D, Bąkała L, Słowik J, Kolenda R, Rödiger S,
   Fingerhut LCHW, Cooke IR, Mackiewicz P, Burdukiewicz M. Benchmarks in antimicrobial peptide
   prediction are biased due to the selection of negative data. *Briefings in Bioinformatics*.
   2022;23(5):bbac343. https://doi.org/10.1093/bib/bbac343
6. Xu J, Li F, Leier A, Xiang D, Shen HH, Marquez Lago TT, Li J, Yu DJ, Song J. Comprehensive
   assessment of machine learning-based methods for predicting antimicrobial peptides. *Briefings in
   Bioinformatics*. 2021;22(5):bbab083. https://doi.org/10.1093/bib/bbab083
7. Ma Y, Guo Z, Xia B, Zhang Y, Liu X, Yu Y, Tang N, Tong X, Wang M, Ye X, Feng J, Chen Y, Wang J.
   Identification of antimicrobial peptides from the human gut microbiome using deep learning.
   *Nature Biotechnology*. 2022;40(6):921–931. https://doi.org/10.1038/s41587-022-01226-0
8. Santos-Júnior CD, Torres MDT, Duan Y, Rodríguez del Río Á, Schmidt TSB, Chong H, Fullam A, Kuhn
   M, Zhu C, Houseman A, Somborski J, Vines A, Zhao XM, Bork P, Huerta-Cepas J, de la Fuente-Nunez
   C, Coelho LP. Discovery of antimicrobial peptides in the global microbiome with machine learning.
   *Cell*. 2024;187(14):3761–3778.e16. https://doi.org/10.1016/j.cell.2024.05.013
9. Li C, Sutherland D, Hammond SA, Yang C, Taho F, Bergman L, Houston S, Warren RL, Wong T, Hoang
   LMN, Cameron CE, Helbing CC, Birol I. AMPlify: attentive deep learning model for discovery of
   novel antimicrobial peptides effective against WHO priority pathogens. *BMC Genomics*.
   2022;23(1):77. https://doi.org/10.1186/s12864-022-08310-4
10. Lee H, Lee S, Lee I, Nam H. AMP-BERT: Prediction of antimicrobial peptide function based on a
    BERT model. *Protein Science*. 2023;32(1):e4529. https://doi.org/10.1002/pro.4529
11. Medina-Ortiz D, Contreras S, Fernández D, Soto-García N, Moya I, Cabas-Mora G, Olivera-Nappa Á.
    Protein Language Models and Machine Learning Facilitate the Identification of Antimicrobial
    Peptides. *International Journal of Molecular Sciences*. 2024;25(16):8851.
    https://doi.org/10.3390/ijms25168851
12. Wang G, Schmidt C, Li X, Wang Z. APD6: the Antimicrobial Peptide Database. *Nucleic Acids
    Research*. 2026;54:D363–D374. Citation as given by the database at https://aps.unmc.edu/
13. The UniProt Consortium. UniProt: the Universal Protein Knowledgebase in 2025. *Nucleic Acids
    Research*. 2025;53(D1):D609–D617. https://doi.org/10.1093/nar/gkae1010
14. Steinegger M, Söding J. MMseqs2 enables sensitive protein sequence searching for the analysis of
    massive data sets. *Nature Biotechnology*. 2017;35(11):1026–1028.
    https://doi.org/10.1038/nbt.3988

### Resources consulted directly

- DBAASP data usage policy: https://dbaasp.org/terms-and-conditions
- DBAASP REST API: `https://dbaasp.org/peptides`, specification at `https://dbaasp.org/v3/api-docs`
- APD download page and terms of use: https://aps.unmc.edu/downloads
- AMPSphere: https://ampsphere.big-data-biology.org/
- UniProt REST API: https://rest.uniprot.org/
- ESM-2 model card: https://huggingface.co/facebook/esm2_t33_650M_UR50D
