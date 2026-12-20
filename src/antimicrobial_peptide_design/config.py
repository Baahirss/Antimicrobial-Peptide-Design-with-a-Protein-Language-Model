"""Central configuration for the antimicrobial peptide classification project.

Every filtering decision, data source, random seed and experimental setting used
anywhere in the project is defined here rather than being written into
individual scripts. Keeping them in one place means a reader can see the whole
experimental configuration without reading the pipeline, and means an experiment
can be changed in one location instead of several.
"""

from pathlib import Path


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

# The package lives at src/antimicrobial_peptide_design/config.py, so the
# project root is three levels above this file.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
REPORTS_DIR = OUTPUTS_DIR / "reports"

DOCS_DIR = PROJECT_ROOT / "docs"


def ensure_project_directories():
    # Creates every directory the pipeline writes to, if it does not already exist.
    directories = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        EMBEDDINGS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        REPORTS_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    return directories


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------

# DBAASP supplies the positive (antimicrobial) sequences. Its data access policy
# permits redistribution with attribution, which is why it was chosen over APD
# and DRAMP. The listing endpoint below was identified from the network requests
# made by the DBAASP search page; the published specification is at
# https://dbaasp.org/v3/api-docs
DBAASP_BASE_URL = "https://dbaasp.org"
DBAASP_PEPTIDES_ENDPOINT = "https://dbaasp.org/peptides"
DBAASP_PAGE_SIZE = 500
DBAASP_REQUEST_TIMEOUT_SECONDS = 60

# A short pause between requests. The DBAASP terms do not state a rate limit, so
# this is a deliberate courtesy to a public academic service rather than a
# documented requirement.
DBAASP_REQUEST_DELAY_SECONDS = 0.1

# One detail request is needed per peptide, and request latency rather than
# bandwidth dominates the download time. A small number of concurrent requests
# reduces a multi-hour download to a few minutes while keeping the load on a
# public academic service modest.
DBAASP_MAX_CONCURRENT_REQUESTS = 6

# UniProtKB reviewed entries (Swiss-Prot) supply the negative sequences.
UNIPROT_SEARCH_ENDPOINT = "https://rest.uniprot.org/uniprotkb/search"
UNIPROT_PAGE_SIZE = 500
UNIPROT_REQUEST_TIMEOUT_SECONDS = 60

# Swiss-Prot entries carrying any of these annotations are excluded from the
# negative pool. This cannot make the negatives experimentally confirmed
# non-antimicrobial sequences; it only removes the entries that are known to be
# antimicrobial. The negatives remain presumed negatives throughout.
UNIPROT_EXCLUDED_KEYWORDS = [
    "Antimicrobial",
    "Antibiotic",
    "Antiviral protein",
    "Fungicide",
    "Defensin",
    "Bacteriocin",
]

# Raw file names written by scripts/download_data.py.
DBAASP_RAW_FILENAME = "dbaasp_peptides.json"
UNIPROT_RAW_FILENAME = "uniprot_reviewed_short.tsv"
DOWNLOAD_MANIFEST_FILENAME = "download_manifest.json"


# ---------------------------------------------------------------------------
# Sequence filtering
# ---------------------------------------------------------------------------

# The twenty standard amino acids. Any sequence containing a character outside
# this set is discarded, because the protein language model tokeniser and the
# composition features are both defined over this alphabet.
STANDARD_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# Length bounds applied to both classes. The lower bound removes fragments too
# short to carry a meaningful composition signal. The upper bound keeps the
# negatives within the length range that AMPs actually occupy, so that the
# classifier cannot separate the classes on length alone.
MINIMUM_SEQUENCE_LENGTH = 10
MAXIMUM_SEQUENCE_LENGTH = 60

# Positive-set scope.
#
# The governing principle is that a peptide is kept only when its amino acid
# sequence is a complete description of the molecule that was actually tested.
# A sequence-only model sees nothing but the string, so training it against a
# label determined partly by information the string does not carry would be
# training it on something it cannot explain.
#
# That principle does not fall the same way for every modification, which is why
# the filters below are separate rather than one switch:
#
#   A non-standard or D-amino acid, or an N-terminal lipid or acetyl group,
#   makes the string an incomplete description. The molecule tested is not the
#   molecule the string denotes.
#
#   A disulphide bond changes nothing in the string. It forms between two
#   cysteines already present in the sequence. The same holds for C-terminal
#   amidation, a standard post-translational modification of a ribosomally
#   synthesised sequence.
#
# The strict setting excludes both groups. The permissive setting keeps the
# second group, which restores the cysteine-rich families (defensins,
# protegrins and most cysteine-rich plant and invertebrate peptides) that the
# strict setting removes entirely. The limitation that a sequence-only model
# cannot observe bond topology remains real under either setting and is stated
# in the methodology.
REQUIRE_RIBOSOMAL_SYNTHESIS = True
EXCLUDE_MULTIMERS = True

# Always excluded: the string is not a complete description of the molecule.
EXCLUDE_UNUSUAL_AMINO_ACIDS = True
EXCLUDE_N_TERMINAL_MODIFICATIONS = True

# Configurable: the string is complete, but the folded molecule carries a
# modification the model cannot see.
EXCLUDE_C_TERMINAL_AMIDATION = True

# Bond types that do not disqualify a peptide. Disulphide bonds ("DSB") are the
# candidate for inclusion. Thioether bonds ("TIE", the lantibiotics) involve
# post-translationally altered residues, so they stay excluded regardless, as do
# amide, ether, carbon and metal-coordination bonds.
ALLOWED_INTRACHAIN_BOND_TYPES = []

# The two settings used in the project. The strict scope is the headline; the
# permissive scope is reported as a sensitivity analysis, so that the effect of
# this decision on the conclusions is measured rather than assumed.
POSITIVE_SCOPE_PRESETS = {
    "strict": {
        "EXCLUDE_C_TERMINAL_AMIDATION": True,
        "ALLOWED_INTRACHAIN_BOND_TYPES": [],
    },
    "permissive": {
        "EXCLUDE_C_TERMINAL_AMIDATION": False,
        "ALLOWED_INTRACHAIN_BOND_TYPES": ["DSB"],
    },
}

DEFAULT_POSITIVE_SCOPE = "strict"


def apply_positive_scope(scope_name):
    # Switches the configurable positive-set filters to a named scope preset.
    if scope_name not in POSITIVE_SCOPE_PRESETS:
        raise ValueError(
            "Unknown positive-set scope: " + str(scope_name) + ". Known "
            "scopes are: " + ", ".join(sorted(POSITIVE_SCOPE_PRESETS.keys()))
        )

    preset = POSITIVE_SCOPE_PRESETS[scope_name]

    global EXCLUDE_C_TERMINAL_AMIDATION
    global ALLOWED_INTRACHAIN_BOND_TYPES

    EXCLUDE_C_TERMINAL_AMIDATION = preset["EXCLUDE_C_TERMINAL_AMIDATION"]
    ALLOWED_INTRACHAIN_BOND_TYPES = list(preset["ALLOWED_INTRACHAIN_BOND_TYPES"])

    return scope_name


# ---------------------------------------------------------------------------
# Negative sampling
# ---------------------------------------------------------------------------

# The headline dataset is balanced one-to-one. The sensitivity experiment uses
# three negatives per positive. A balanced dataset is a modelling convenience
# and does not reflect the real prevalence of antimicrobial activity among
# peptides, which is far lower; both the methodology and the discussion state
# this, and PR-AUC is reported alongside ROC-AUC because it is the metric that
# responds to that difference.
HEADLINE_NEGATIVE_RATIO = 1
SENSITIVITY_NEGATIVE_RATIO = 3

# Negatives are sampled in two ways so that the effect of the sampling rule can
# be measured rather than assumed. "length_matched" draws negatives whose length
# distribution follows the positives; "random" draws uniformly from the filtered
# pool. Sidorczuk et al. (2022) show that the negative sampling rule materially
# changes measured performance, so both are reported.
NEGATIVE_SAMPLING_STRATEGIES = ["length_matched", "random"]
DEFAULT_NEGATIVE_SAMPLING_STRATEGY = "length_matched"

# Width of the length bins used by the length-matched sampler, in residues.
LENGTH_MATCHING_BIN_WIDTH = 5


# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------

# Clusters of similar sequences are assigned whole to a single partition, so
# that close homologues cannot appear on both sides of the split. A random split
# is also produced, and the difference between the two is reported as a result.
SPLIT_STRATEGIES = ["similarity_aware", "random"]
DEFAULT_SPLIT_STRATEGY = "similarity_aware"

# Fraction of sequences held out for final testing. The remainder forms the
# development set used for cross-validation and threshold selection.
TEST_SET_FRACTION = 0.2

# Sequences sharing at least this identity are placed in the same cluster.
#
# The value was chosen from a measured sweep over the positive set rather than
# taken from protein-scale convention, and scripts/clustering_threshold_sweep.py
# reproduces it. Thresholds commonly used for full-length proteins are far too
# permissive for peptides of 10 to 60 residues: at 40% identity, transitive
# chaining merged 728 of the 861 positives into a single cluster, which makes a
# cluster-based split impossible rather than merely conservative.
#
#   threshold   clusters   largest cluster   sequences in multi-member clusters
#   0.4             111               728                            768 (89%)
#   0.5             255               536                            648 (75%)
#   0.6             434                67                            526 (61%)
#   0.7             543                31                            434 (50%)
#   0.8             630                14                            334 (39%)
#   0.9             711                12                            233 (27%)
#
# 0.7 is the point at which no runaway cluster remains while half of the
# positives are still recognised as members of a family. That is the leakage a
# random split would hide, so it is the leakage worth preventing.
CLUSTERING_IDENTITY_THRESHOLD = 0.7

# Coverage requirement, used only by the MMseqs2 path.
CLUSTERING_COVERAGE_THRESHOLD = 0.8


# ---------------------------------------------------------------------------
# Protein language model
# ---------------------------------------------------------------------------

# ESM-2 checkpoints. The 650M model is the primary choice; the smaller
# checkpoints are used for the model-scale ablation. Sizes are the published
# parameter counts, and the embedding dimension is the hidden size of the final
# layer.
ESM_MODEL_CHECKPOINTS = {
    "esm2_8m": "facebook/esm2_t6_8M_UR50D",
    "esm2_150m": "facebook/esm2_t30_150M_UR50D",
    "esm2_650m": "facebook/esm2_t33_650M_UR50D",
}

PRIMARY_ESM_MODEL = "esm2_650m"

# Pooling strategies compared in the ablation. Mean pooling over the residue
# positions is the default. It is close to permutation-invariant, which is why
# the shuffled-sequence control described in the methodology is run alongside
# the main experiments.
POOLING_STRATEGIES = ["mean", "cls", "mean_max"]
DEFAULT_POOLING_STRATEGY = "mean"

# Batch size for embedding extraction. Peptides are short, so the limiting
# factor is the model weights rather than the activations. This value is
# conservative enough for an 8 GB card running the 650M checkpoint.
EMBEDDING_BATCH_SIZE = 32

# Half precision is used on GPU to halve the weight footprint. On CPU the model
# runs in single precision, because half precision is slow there.
USE_HALF_PRECISION_ON_GPU = True


# ---------------------------------------------------------------------------
# Experimental configuration
# ---------------------------------------------------------------------------

# A single base seed controls dataset sampling and splitting. Model training is
# repeated over the seeds below so that seed-to-seed variation is visible in the
# reported results rather than hidden by a single run.
RANDOM_SEED = 42
REPETITION_SEEDS = [42, 43, 44, 45, 46]

# Stratified cross-validation on the development set.
CROSS_VALIDATION_FOLDS = 5

# Bootstrap resampling of the test set for percentile confidence intervals.
BOOTSTRAP_ITERATIONS = 1000
CONFIDENCE_INTERVAL_LEVEL = 0.95

# Metrics reported for every model. PR-AUC is treated as the primary metric
# because it responds to performance on the positive class, which is the class
# of interest and the rarer one outside the balanced experimental dataset.
EVALUATION_METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
]

PRIMARY_METRIC = "pr_auc"
