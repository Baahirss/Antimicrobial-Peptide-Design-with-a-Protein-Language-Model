# References

Each entry below states how the source was used in this project. The
bibliographic details of every entry were checked against the publisher record
or an indexing service during this work; where an identifier could not be
confirmed, that is said rather than guessed at.

`research_background.md` contains the wider literature review carried out before
implementation, with its own reference list. This document lists the sources
that the methodology and the results actually rest on.

## Databases used

**DBAASP** — Pirtskhalava M, Amstrong AA, Grigolava M, Chubinidze M,
Alimbarashvili E, Vishnepolsky B, Gabrielian A, Rosenthal A, Hurt DE,
Tartakovsky M. DBAASP v3: database of antimicrobial/cytotoxic activity and
structure of peptides as a resource for development of new therapeutics.
*Nucleic Acids Research* 2021;49(D1):D288–D297.
https://doi.org/10.1093/nar/gkaa991

The source of the positive class. Accessed through the REST API at
`https://dbaasp.org/peptides`, with the OpenAPI specification at
`https://dbaasp.org/v3/api-docs`. Chosen over the alternatives because its terms
permit redistribution with acknowledgement, which allows the data provenance to
rest on a reproducible download. The required acknowledgement is reproduced in
`data/README.md`.

**UniProtKB/Swiss-Prot** — The UniProt Consortium. UniProt: the Universal
Protein Knowledgebase in 2025. *Nucleic Acids Research* 2025;53(D1):D609–D617.
https://doi.org/10.1093/nar/gkae1010

The source of the presumed-negative class, through the REST API at
`https://rest.uniprot.org/`. Licensed CC BY 4.0.

## Databases reviewed and not used

**APD6** — Wang G, Schmidt C, Li X, Wang Z. APD6: the Antimicrobial Peptide
Database. *Nucleic Acids Research* 2026;54:D363–D374. Citation as given by the
database itself at https://aps.unmc.edu/

Reachable, with FASTA files served directly. Not used: its terms reserve all
rights and permit only citation, which would have prevented this project from
documenting data provenance through a reproducible download.

**DRAMP 4.0** — Ma T, Liu Y, Yu B, Sun X, Yao H, Hao C, Li J, Nawaz M, Jiang X,
Lao X, Zheng H. DRAMP 4.0: an open-access data repository dedicated to the
clinical translation of antimicrobial peptides. *Nucleic Acids Research*
2025;53(D1):D403–D410. https://doi.org/10.1093/nar/gkae1046

Considered as a source. The site did not respond during this work, from the
development machine or from an independent network, so it was ruled out rather
than cited as consulted. The paper was read; the database was not reached.

**AMPSphere** — Santos-Júnior CD, Torres MDT, Duan Y, Rodríguez del Río Á,
Schmidt TSB, Chong H, Fullam A, Kuhn M, Zhu C, Houseman A, Somborski J, Vines A,
Zhao XM, Bork P, Huerta-Cepas J, de la Fuente-Nunez C, Coelho LP. Discovery of
antimicrobial peptides in the global microbiome with machine learning. *Cell*
2024;187(14):3761–3778.e16. https://doi.org/10.1016/j.cell.2024.05.013

Reachable and reviewed. Not used as a data source, but relevant as an example of
large-scale computational prediction and of how such predictions are presented
and qualified.

## Protein language models

**ESM-2** — Lin Z, Akin H, Rao R, Hie B, Zhu Z, Lu W, Smetanin N, Verkuil R,
Kabeli O, Shmueli Y, dos Santos Costa A, Fazel-Zarandi M, Sercu T, Candido S,
Rives A. Evolutionary-scale prediction of atomic-level protein structure with a
language model. *Science* 2023;379(6637):1123–1130.
https://doi.org/10.1126/science.ade2574

The model used here. Checkpoints `facebook/esm2_t6_8M_UR50D`,
`facebook/esm2_t30_150M_UR50D` and `facebook/esm2_t33_650M_UR50D`, used frozen
through the `transformers` library. Model card consulted at
https://huggingface.co/facebook/esm2_t33_650M_UR50D

**ESM-1b** — Rives A, Meier J, Sercu T, Goyal S, Lin Z, Liu J, Guo D, Ott M,
Zitnick CL, Ma J, Fergus R. Biological structure and function emerge from
scaling unsupervised learning to 250 million protein sequences. *Proceedings of
the National Academy of Sciences* 2021;118(15):e2016239118.
https://doi.org/10.1073/pnas.2016239118

The predecessor work establishing that masked-language-model pretraining on
protein sequences produces representations that transfer to structural and
functional prediction. Cited as the origin of the approach this project tests,
not used directly.

**ProtTrans** — Elnaggar A, Heinzinger M, Dallago C, Rehawi G, Wang Y, Jones L,
Gibbs T, Feher T, Angerer C, Steinegger M, Bhowmik D, Rost B. ProtTrans: toward
understanding the language of life through self-supervised learning. *IEEE
Transactions on Pattern Analysis and Machine Intelligence*
2022;44(10):7112–7127. https://doi.org/10.1109/TPAMI.2021.3095381

Source of ProtT5 and ProtBERT, reviewed as an alternative to ESM-2 and not used.
ProtT5-XL is larger than the available 8 GB of VRAM allows comfortably, and the
project's question does not require a second model family.

## Negative data and benchmark construction

**Sidorczuk K, Gagat P, Pietluch F, Kała J, Rafacz D, Bąkała L, Słowik J,
Kolenda R, Rödiger S, Fingerhut LCHW, Cooke IR, Mackiewicz P, Burdukiewicz M.**
Benchmarks in antimicrobial peptide prediction are biased due to the selection
of negative data. *Briefings in Bioinformatics* 2022;23(5):bbac343.
https://doi.org/10.1093/bib/bbac343

The most directly relevant methodological source for this project. It shows that
reported performance depends heavily on how the negative set was constructed,
and that benchmarks differing only in negative sampling support different
conclusions. It is the reason this project samples negatives by two strategies
at two ratios, treats the negative class as presumed rather than confirmed, and
reports the comparison rather than a single headline figure.

**Xu J, Li F, Leier A, Xiang D, Shen HH, Marquez Lago TT, Li J, Yu DJ, Song J.**
Comprehensive assessment of machine learning-based methods for predicting
antimicrobial peptides. *Briefings in Bioinformatics* 2021;22(5):bbab083.
https://doi.org/10.1093/bib/bbab083

A survey of published predictors and their evaluation practice. Used to check
that the metrics reported here are comparable to published ones, and as evidence
that ROC-AUC is the figure most commonly quoted, which is why it is reported
alongside PR-AUC despite PR-AUC being the more appropriate primary metric under
an artificial class balance.

## Related applications of machine learning to this task

**Ma Y, Guo Z, Xia B, Zhang Y, Liu X, Yu Y, Tang N, Tong X, Wang M, Ye X, Feng
J, Chen Y, Wang J.** Identification of antimicrobial peptides from the human gut
microbiome using deep learning. *Nature Biotechnology* 2022;40(6):921–931.
https://doi.org/10.1038/s41587-022-01226-0

**Li C, Sutherland D, Hammond SA, Yang C, Taho F, Bergman L, Houston S, Warren
RL, Wong T, Hoang LMN, Cameron CE, Helbing CC, Birol I.** AMPlify: attentive
deep learning model for discovery of novel antimicrobial peptides effective
against WHO priority pathogens. *BMC Genomics* 2022;23(1):77.
https://doi.org/10.1186/s12864-022-08310-4

**Lee H, Lee S, Lee I, Nam H.** AMP-BERT: prediction of antimicrobial peptide
function based on a BERT model. *Protein Science* 2023;32(1):e4529.
https://doi.org/10.1002/pro.4529

**Medina-Ortiz D, Contreras S, Fernández D, Soto-García N, Moya I, Cabas-Mora
G, Olivera-Nappa Á.** Protein language models and machine learning facilitate
the identification of antimicrobial peptides. *International Journal of
Molecular Sciences* 2024;25(16):8851. https://doi.org/10.3390/ijms25168851

These four establish that the task is well studied and that reported performance
is high. The last is the closest in approach to this project, in that it applies
protein language model representations to antimicrobial peptide identification.
None of them is used as a baseline here, because their datasets were built by
different filtering and negative-sampling decisions, and comparing a number
across two differently constructed benchmarks would not be meaningful. That is
the point the Sidorczuk reference makes.

## Clustering and sequence alignment

**Steinegger M, Söding J.** MMseqs2 enables sensitive protein sequence searching
for the analysis of massive data sets. *Nature Biotechnology*
2017;35(11):1026–1028. https://doi.org/10.1038/nbt.3988

Used for clustering where it is available on the system. The project also
contains an internal implementation, so that the pipeline has no hard external
dependency and runs on Windows without additional installation.

**Fu L, Niu B, Zhu Z, Wu S, Li W.** CD-HIT: accelerated for clustering the
next-generation sequencing data. *Bioinformatics* 2012;28(23):3150–3152.
https://doi.org/10.1093/bioinformatics/bts565

Source of the shared *k*-mer counting bound used as an alignment prefilter in
`similarity_split.py`. As recorded in `methodology.md` section 5.3, that bound
becomes non-binding at low identity thresholds for sequences as short as these,
which is part of why the threshold was chosen empirically.

**Smith TF, Waterman MS.** Identification of common molecular subsequences.
*Journal of Molecular Biology* 1981;147(1):195–197.
https://doi.org/10.1016/0022-2836(81)90087-5

The local alignment algorithm used to compute pairwise sequence identity.

## Peptide physicochemical properties

**Kyte J, Doolittle RF.** A simple method for displaying the hydropathic
character of a protein. *Journal of Molecular Biology* 1982;157(1):105–132.
PMID 7108955.

Source of the hydropathy scale used for the mean hydropathy feature. A DOI for
this article could not be confirmed from the publisher record during this work,
so the PubMed identifier is given instead.

**Eisenberg D, Weiss RM, Terwilliger TC.** The helical hydrophobic moment: a
measure of the amphiphilicity of a helix. *Nature* 1982;299(5881):371–374.
https://doi.org/10.1038/299371a0

Source of the consensus hydrophobicity scale and of the hydrophobic moment. The
hydrophobic moment is the only order-dependent feature in the composition
baseline, and therefore the only part of that baseline that the
shuffled-sequence control can affect, which is why the baseline's near-zero drop
in `results.md` section 4 is the expected result.

## Peptide biology

**Zasloff M.** Antimicrobial peptides of multicellular organisms. *Nature*
2002;415(6870):389–395. https://doi.org/10.1038/415389a

Background on the distribution, structure and membrane-disruption mechanism of
antimicrobial peptides, and on why their cationic and amphipathic character is
the property most often used to characterise them computationally. It is the
reason net charge and hydrophobic moment are among the baseline features, and
the reason the composition differences reported in `results.md` section 1 are
recognisable rather than surprising.

## Software

The analysis uses NumPy, pandas, SciPy, scikit-learn, Matplotlib, seaborn,
PyTorch and Hugging Face `transformers`. Versions are recorded in
`requirements.txt`; the versions actually used are stated in the README.

## Resources consulted directly

- DBAASP data usage policy: https://dbaasp.org/terms-and-conditions
- DBAASP REST API: `https://dbaasp.org/peptides`, specification at `https://dbaasp.org/v3/api-docs`
- APD download page and terms of use: https://aps.unmc.edu/downloads
- AMPSphere: https://ampsphere.big-data-biology.org/
- UniProt REST API: https://rest.uniprot.org/
- ESM-2 model card: https://huggingface.co/facebook/esm2_t33_650M_UR50D
