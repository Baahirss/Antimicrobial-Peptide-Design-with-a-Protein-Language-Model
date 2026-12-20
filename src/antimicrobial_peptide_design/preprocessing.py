"""Filtering, deduplication and negative sampling.

Three ideas govern this module.

First, every filter is applied as a separate, named step and the number of
sequences removed by each is recorded. A filtering report is written alongside
the processed dataset so that the composition of the final dataset can be traced
back to the raw downloads without re-reading the code.

Second, the positive and negative classes are not symmetric. Positives come from
DBAASP and are peptides with at least one measured activity against a named
target species. Negatives are reviewed UniProt entries that carry no
antimicrobial annotation. That is a sampling rule, not experimental evidence:
these are presumed negatives, and some of them will be undiscovered
antimicrobial peptides. Every function and output in this module uses that
terminology, because the distinction changes how the results must be read.

Third, the negative sampling rule is treated as an experimental variable rather
than an implementation detail. Sidorczuk et al. (2022) demonstrated that the way
negatives are drawn materially changes measured performance in antimicrobial
peptide benchmarks, so both a length-matched and an unmatched sampler are
provided and both are reported.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import data_loader


class PreprocessingError(RuntimeError):
    """Raised when filtering or sampling cannot produce a usable dataset."""


def sequence_contains_only_standard_amino_acids(sequence):
    # Reports whether a sequence is composed entirely of the twenty standard amino acids.
    if sequence is None:
        return False

    if len(sequence) == 0:
        return False

    for residue in sequence:
        if residue not in config.STANDARD_AMINO_ACIDS:
            return False

    return True


def parse_bond_types(bond_types_value):
    # Returns the list of bond type codes recorded for one peptide.
    if bond_types_value is None:
        return []

    if isinstance(bond_types_value, float):
        # An empty cell read back from CSV arrives as a missing float value.
        return []

    text = str(bond_types_value).strip()

    if len(text) == 0:
        return []

    codes = []

    for code in text.split(data_loader.BOND_TYPE_SEPARATOR):
        stripped = code.strip()

        if len(stripped) > 0:
            codes.append(stripped)

    return codes


def has_only_allowed_bonds(bond_types_value):
    # Reports whether every bond recorded for a peptide is of an allowed type.
    codes = parse_bond_types(bond_types_value)

    for code in codes:
        if code not in config.ALLOWED_INTRACHAIN_BOND_TYPES:
            return False

    return True


def has_disallowed_c_terminal_modification(c_terminal_value):
    # Reports whether a C-terminal modification disqualifies a peptide under the current scope.
    if c_terminal_value is None:
        return False

    if isinstance(c_terminal_value, float):
        return False

    code = str(c_terminal_value).strip()

    if len(code) == 0:
        return False

    if code == "AMD":
        # Amidation is the one C-terminal modification the permissive scope
        # keeps, because it does not change the sequence string.
        return config.EXCLUDE_C_TERMINAL_AMIDATION

    return True


def has_n_terminal_modification(n_terminal_value):
    # Reports whether a peptide carries any N-terminal modification.
    if n_terminal_value is None:
        return False

    if isinstance(n_terminal_value, float):
        return False

    if len(str(n_terminal_value).strip()) == 0:
        return False

    return True


def apply_filter(frame, keep_mask, filter_name, filter_log):
    # Applies one named filter, records how many sequences it removed, and returns the result.
    count_before = len(frame)
    filtered_frame = frame.loc[keep_mask].copy()
    count_after = len(filtered_frame)

    filter_log.append(
        {
            "filter": filter_name,
            "sequences_before": count_before,
            "sequences_after": count_after,
            "sequences_removed": count_before - count_after,
        }
    )

    return filtered_frame


def filter_positive_sequences(positive_frame):
    # Applies the positive-set scope rules to DBAASP records and returns the survivors and a log.
    filter_log = []
    frame = positive_frame.copy()

    filter_log.append(
        {
            "filter": "raw_dbaasp_records",
            "sequences_before": len(frame),
            "sequences_after": len(frame),
            "sequences_removed": 0,
        }
    )

    # A peptide is only treated as a positive when DBAASP records an activity
    # measurement against a named target species. DBAASP also holds peptides
    # characterised only for cytotoxicity, which are not antimicrobial
    # positives.
    frame = apply_filter(
        frame,
        frame["has_antimicrobial_measurement"],
        "requires_measured_activity_against_named_species",
        filter_log,
    )

    if config.EXCLUDE_N_TERMINAL_MODIFICATIONS:
        # An N-terminal acetyl, formyl or fatty acyl group makes the sequence an
        # incomplete description of the molecule that was tested.
        frame = apply_filter(
            frame,
            ~frame["n_terminal_modification"].apply(has_n_terminal_modification),
            "excludes_n_terminal_modifications",
            filter_log,
        )

    frame = apply_filter(
        frame,
        ~frame["c_terminal_modification"].apply(has_disallowed_c_terminal_modification),
        "excludes_disallowed_c_terminal_modifications",
        filter_log,
    )

    if config.EXCLUDE_UNUSUAL_AMINO_ACIDS:
        frame = apply_filter(
            frame,
            ~frame["has_unusual_amino_acid"],
            "excludes_unusual_amino_acids",
            filter_log,
        )

    # Which bond types are tolerated depends on the positive-set scope. Bonds
    # involving post-translationally altered residues, such as the thioether
    # bonds of the lantibiotics, are never allowed, because those residues are
    # not the ones the sequence names.
    frame = apply_filter(
        frame,
        frame["bond_types"].apply(has_only_allowed_bonds),
        "excludes_disallowed_bond_types",
        filter_log,
    )

    frame = apply_filter(
        frame,
        frame["sequence"].apply(sequence_contains_only_standard_amino_acids),
        "requires_standard_amino_acids_only",
        filter_log,
    )

    length_within_range = (
        (frame["sequence_length"] >= config.MINIMUM_SEQUENCE_LENGTH)
        & (frame["sequence_length"] <= config.MAXIMUM_SEQUENCE_LENGTH)
    )

    frame = apply_filter(
        frame,
        length_within_range,
        "requires_length_within_range",
        filter_log,
    )

    frame = apply_filter(
        frame,
        ~frame["sequence"].duplicated(keep="first"),
        "removes_exact_duplicate_sequences",
        filter_log,
    )

    if len(frame) == 0:
        raise PreprocessingError(
            "No positive sequences survived filtering. Either the raw DBAASP "
            "download is empty, or the filters in config.py are mutually "
            "exclusive. Inspect the filtering log to see which step removed "
            "everything."
        )

    return frame, filter_log


def filter_negative_pool(negative_pool_frame, positive_sequences):
    # Applies the shared sequence rules to the presumed-negative pool and removes any positives.
    filter_log = []
    frame = negative_pool_frame.copy()

    filter_log.append(
        {
            "filter": "raw_uniprot_records",
            "sequences_before": len(frame),
            "sequences_after": len(frame),
            "sequences_removed": 0,
        }
    )

    frame = apply_filter(
        frame,
        frame["sequence"].apply(sequence_contains_only_standard_amino_acids),
        "requires_standard_amino_acids_only",
        filter_log,
    )

    length_within_range = (
        (frame["sequence_length"] >= config.MINIMUM_SEQUENCE_LENGTH)
        & (frame["sequence_length"] <= config.MAXIMUM_SEQUENCE_LENGTH)
    )

    frame = apply_filter(
        frame,
        length_within_range,
        "requires_length_within_range",
        filter_log,
    )

    frame = apply_filter(
        frame,
        ~frame["sequence"].duplicated(keep="first"),
        "removes_exact_duplicate_sequences",
        filter_log,
    )

    # A sequence present in the positive set cannot also serve as a presumed
    # negative. This resolves the only label conflict the two sources can
    # produce.
    positive_sequence_set = set(positive_sequences)

    frame = apply_filter(
        frame,
        ~frame["sequence"].isin(positive_sequence_set),
        "removes_sequences_also_present_among_positives",
        filter_log,
    )

    if len(frame) == 0:
        raise PreprocessingError(
            "No presumed-negative sequences survived filtering. Check that "
            "the UniProt download covers the length range set in config.py."
        )

    return frame, filter_log


def assign_length_bin(sequence_length, bin_width):
    # Returns the index of the length bin a sequence falls into.
    bin_index = int(sequence_length // bin_width)

    return bin_index


def sample_length_matched_negatives(negative_pool, positive_frame, negatives_per_positive, random_seed):
    # Draws negatives so that their length distribution follows that of the positives.
    generator = np.random.default_rng(random_seed)
    bin_width = config.LENGTH_MATCHING_BIN_WIDTH

    pool = negative_pool.copy()
    pool["length_bin"] = pool["sequence_length"].apply(
        lambda value: assign_length_bin(value, bin_width)
    )

    positive_bins = positive_frame["sequence_length"].apply(
        lambda value: assign_length_bin(value, bin_width)
    )

    bin_counts = positive_bins.value_counts().to_dict()

    selected_indices = []
    shortfall_by_bin = {}

    for bin_index, positive_count in bin_counts.items():
        requested_count = positive_count * negatives_per_positive
        candidates = pool.loc[pool["length_bin"] == bin_index]

        if len(candidates) >= requested_count:
            chosen = generator.choice(
                candidates.index.to_numpy(),
                size=requested_count,
                replace=False,
            )
            selected_indices.extend(chosen.tolist())
        else:
            # The pool can run out in a given length bin. Everything available
            # is taken and the shortfall is recorded, then made up from the
            # rest of the pool below. The shortfall is reported rather than
            # hidden, because it means the matching is approximate.
            selected_indices.extend(candidates.index.tolist())
            shortfall_by_bin[int(bin_index)] = int(requested_count - len(candidates))

    total_shortfall = sum(shortfall_by_bin.values())

    if total_shortfall > 0:
        remaining = pool.drop(index=selected_indices)

        if len(remaining) < total_shortfall:
            raise PreprocessingError(
                "The presumed-negative pool is too small to supply "
                + str(negatives_per_positive) + " negatives per positive. "
                "Pool size: " + str(len(pool)) + ". Required: "
                + str(len(positive_frame) * negatives_per_positive) + ". "
                "Widen the UniProt query in data_sources.py or lower the "
                "negative ratio in config.py."
            )

        filler = generator.choice(
            remaining.index.to_numpy(),
            size=total_shortfall,
            replace=False,
        )
        selected_indices.extend(filler.tolist())

    sampled = pool.loc[selected_indices].drop(columns=["length_bin"]).copy()

    sampling_report = {
        "strategy": "length_matched",
        "bin_width": bin_width,
        "negatives_requested": len(positive_frame) * negatives_per_positive,
        "negatives_sampled": len(sampled),
        "bins_with_shortfall": shortfall_by_bin,
        "total_shortfall_filled_from_wider_pool": total_shortfall,
    }

    return sampled, sampling_report


def sample_random_negatives(negative_pool, positive_frame, negatives_per_positive, random_seed):
    # Draws negatives uniformly at random from the pool, ignoring sequence length.
    generator = np.random.default_rng(random_seed)
    requested_count = len(positive_frame) * negatives_per_positive

    if len(negative_pool) < requested_count:
        raise PreprocessingError(
            "The presumed-negative pool holds " + str(len(negative_pool))
            + " sequences but " + str(requested_count) + " are required at a "
            "ratio of " + str(negatives_per_positive) + " negatives per "
            "positive. Widen the UniProt query or lower the ratio in "
            "config.py."
        )

    chosen = generator.choice(
        negative_pool.index.to_numpy(),
        size=requested_count,
        replace=False,
    )

    sampled = negative_pool.loc[chosen].copy()

    sampling_report = {
        "strategy": "random",
        "negatives_requested": requested_count,
        "negatives_sampled": len(sampled),
    }

    return sampled, sampling_report


def build_labelled_dataset(positive_frame, negative_pool, negatives_per_positive, sampling_strategy, random_seed):
    # Combines filtered positives with sampled presumed negatives into one labelled dataset.
    if sampling_strategy == "length_matched":
        negatives, sampling_report = sample_length_matched_negatives(
            negative_pool,
            positive_frame,
            negatives_per_positive,
            random_seed,
        )
    elif sampling_strategy == "random":
        negatives, sampling_report = sample_random_negatives(
            negative_pool,
            positive_frame,
            negatives_per_positive,
            random_seed,
        )
    else:
        raise PreprocessingError(
            "Unknown negative sampling strategy: " + str(sampling_strategy)
            + ". Supported strategies are: "
            + ", ".join(config.NEGATIVE_SAMPLING_STRATEGIES)
        )

    positives = positive_frame.copy()
    positives["label"] = 1
    positives["label_basis"] = "measured_activity_against_named_species"

    negatives = negatives.copy()
    negatives["label"] = 0
    # The wording here is deliberate and is carried through to every output.
    # These sequences were not tested and found inactive; they are reviewed
    # entries that carry no antimicrobial annotation.
    negatives["label_basis"] = "presumed_negative_no_antimicrobial_annotation"

    dataset = pd.concat([positives, negatives], ignore_index=True)
    dataset = dataset.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    return dataset, sampling_report


def write_preprocessing_report(report_path, positive_log, negative_log, sampling_report, dataset):
    # Writes a record of every filtering and sampling decision that produced the dataset.
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    positive_count = int((dataset["label"] == 1).sum())
    negative_count = int((dataset["label"] == 0).sum())

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": config.RANDOM_SEED,
        "length_range": [
            config.MINIMUM_SEQUENCE_LENGTH,
            config.MAXIMUM_SEQUENCE_LENGTH,
        ],
        "positive_scope": {
            "c_terminal_amidation_excluded": config.EXCLUDE_C_TERMINAL_AMIDATION,
            "n_terminal_modifications_excluded": config.EXCLUDE_N_TERMINAL_MODIFICATIONS,
            "unusual_amino_acids_excluded": config.EXCLUDE_UNUSUAL_AMINO_ACIDS,
            "allowed_intrachain_bond_types": list(config.ALLOWED_INTRACHAIN_BOND_TYPES),
        },
        "clustering_identity_threshold": config.CLUSTERING_IDENTITY_THRESHOLD,
        "positive_source": "DBAASP, ribosomally synthesised monomers",
        "negative_source": "UniProtKB/Swiss-Prot reviewed entries, presumed negatives",
        "positive_filtering": positive_log,
        "negative_filtering": negative_log,
        "negative_sampling": sampling_report,
        "final_positive_count": positive_count,
        "final_negative_count": negative_count,
        "final_total_count": len(dataset),
    }

    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return report
