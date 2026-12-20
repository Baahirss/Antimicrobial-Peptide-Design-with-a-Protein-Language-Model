# Data

No sequence data is stored in this repository. Everything under `data/` is
produced locally by the download and preparation scripts, and is excluded by
`.gitignore`.

That is a deliberate licensing decision rather than a convenience. Of the
antimicrobial peptide databases reviewed for this project, only DBAASP states
terms that clearly permit redistribution. Shipping the code that retrieves the
data, rather than the data itself, keeps the licensing position unambiguous for
every source.

## Directory layout

| Directory | Contents | Produced by |
|---|---|---|
| `data/raw/` | Unmodified API responses and a download manifest | `scripts/download_data.py` |
| `data/processed/` | Filtered, labelled datasets with cluster and split assignments | `scripts/prepare_data.py` |
| `data/embeddings/` | Cached protein language model representations | `scripts/extract_embeddings.py` |

Raw files are never modified in place. Every derived file is written to a
separate directory, so the raw download can always be re-processed with
different settings.

## Reproducing the data

```powershell
python scripts/download_data.py
python scripts/prepare_data.py --scope strict
```

`download_data.py` writes `data/raw/download_manifest.json`, which records the
source, endpoint, record count and retrieval time for each download. Because
the source databases are updated over time, a later run may not return exactly
the same records. The manifest is what makes a difference between two runs
visible rather than silent.

## Sources

### Positive class: DBAASP

Antimicrobial sequences come from the Database of Antimicrobial Activity and
Structure of Peptides (DBAASP), retrieved through its public REST API.

The following acknowledgement is required by the DBAASP data access policy and
is reproduced here in full:

> Data were obtained from the DBAASP (https://dbaasp.org) which is an
> open-access AMP data resource supported by I. Beritashvili Center of
> Experimental Biomedicine (IBCEB), Tbilisi, Georgia and the National Institute
> of Allergy and Infectious Diseases (NIAID) Office of Cyber Infrastructure and
> Computational Biology (OCICB) in Bethesda, MD. These data were collected and
> submitted by members of the DBAASP team.

Citation: Pirtskhalava M, Amstrong AA, Grigolava M, Chubinidze M, Alimbarashvili
E, Vishnepolsky B, Gabrielian A, Rosenthal A, Hurt DE, Tartakovsky M. DBAASP v3:
database of antimicrobial/cytotoxic activity and structure of peptides as a
resource for development of new therapeutics. *Nucleic Acids Research*.
2021;49(D1):D288–D297. https://doi.org/10.1093/nar/gkaa991

The DBAASP data access policy states that the data may be accessed, downloaded,
copied, used, adapted and redistributed without restriction, provided DBAASP is
acknowledged as the source.

### Negative class: UniProtKB / Swiss-Prot

Presumed non-antimicrobial sequences come from reviewed UniProtKB entries,
retrieved through the UniProt REST API, excluding entries carrying antimicrobial
or related annotations.

Citation: The UniProt Consortium. UniProt: the Universal Protein Knowledgebase in
2025. *Nucleic Acids Research*. 2025;53(D1):D609–D617.
https://doi.org/10.1093/nar/gkae1010

UniProt data is distributed under CC BY 4.0.

## An important note on the negative class

These sequences are **presumed negatives**, not experimentally confirmed
non-antimicrobial sequences. No database records peptides as having been tested
for antimicrobial activity and found inactive, at any useful scale. The negative
class is therefore defined by a sampling rule: reviewed protein entries in the
same length range that carry no antimicrobial annotation.

Some of them will be antimicrobial peptides that have not yet been characterised
as such. Every performance figure this project reports is conditional on that
sampling rule, which is why two sampling strategies are produced and compared
rather than one being chosen silently.

## Scope of the positive class

Positives are ribosomally synthesised monomeric peptides composed of the twenty
standard amino acids. Which post-translational modifications disqualify a
peptide is a configurable decision, selected with `--scope`, because the
modifications are not equivalent.

Some make the amino acid sequence an incomplete description of the molecule that
was tested, and a sequence-only model would then be trained against a label
partly determined by information it is never given. Non-standard and D-amino
acids, N-terminal modifications and thioether bonds are in this group and are
excluded under **both** scopes.

Others leave the sequence complete. A disulphide bond forms between two
cysteines already present in the string; C-terminal amidation is a standard
modification of a ribosomally synthesised sequence. The **strict** scope
excludes these as well; the **permissive** scope keeps them.

```powershell
python scripts/prepare_data.py --scope strict       # 861 positives
python scripts/prepare_data.py --scope permissive   # 2,488 positives
```

Dataset files are named after the scope, so the two can be built side by side.

The strict scope produces a narrower but more uniform dataset, and conclusions
drawn from it apply to unmodified linear peptides only. It also introduces a
cysteine imbalance, because it removes the disulphide-bonded positives while
nothing removes cysteine-rich sequences from the negative pool: 11% of strict
positives contain cysteine against 38% of negatives, where under the permissive
scope the figures are 45% and 38%. That imbalance is an artefact of the
filtering rather than a property of antimicrobial peptides, and it is quantified
in `docs/limitations.md` section 3.

Under either scope the sequence-only model cannot observe bond topology. A
disulphide-stabilised peptide and its reduced linear form have the same sequence
and receive the same prediction.

The exact number of sequences removed by each filter, and the scope that was in
force, are recorded in `outputs/reports/preprocessing_*.json`.
