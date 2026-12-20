"""Parsing of raw database downloads into a common tabular form.

The two sources have entirely different record structures. DBAASP returns
nested JSON with modification and activity sub-records, while UniProt returns a
flat TSV. This module converts both into data frames with the same column names,
so that every later stage can treat them identically.

Nothing is filtered here. The loaders extract fields and record what they found,
including the properties that preprocessing will later filter on. Separating
extraction from filtering means the effect of each filter can be counted and
reported rather than disappearing silently during parsing.
"""

import json
from pathlib import Path

import pandas as pd

from . import config


class DataLoadingError(RuntimeError):
    """Raised when a raw download file is missing, unreadable or in an unexpected format."""


# Column names shared by both sources after loading.
#
# The modification columns record what the source says rather than whether the
# peptide passes a filter. Which modifications disqualify a peptide is a
# configurable decision made in preprocessing.py, so recording the raw property
# here keeps extraction and filtering separate and lets the effect of each
# filter be counted.
STANDARD_COLUMNS = [
    "sequence_id",
    "sequence",
    "sequence_length",
    "source_database",
    "name",
    "n_terminal_modification",
    "c_terminal_modification",
    "has_unusual_amino_acid",
    "bond_types",
    "has_antimicrobial_measurement",
]

# Separator used to store several bond type codes in one column.
BOND_TYPE_SEPARATOR = ";"


def read_json_file(file_path):
    # Reads a JSON file and raises an explanatory error when it is missing or malformed.
    file_path = Path(file_path)

    if not file_path.exists():
        raise DataLoadingError(
            "The file " + str(file_path) + " does not exist. Raw data is not "
            "committed to this repository, so it must be downloaded first by "
            "running: python scripts/download_data.py"
        )

    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as error:
        raise DataLoadingError(
            "The file " + str(file_path) + " is not valid JSON. It may have "
            "been truncated by an interrupted download. Delete it and run "
            "scripts/download_data.py again. Underlying error: " + str(error)
        )

    return payload


def extract_terminus_code(terminus_value):
    # Returns the modification code recorded at one terminus, or None when there is none.
    if terminus_value is None:
        return None

    if isinstance(terminus_value, dict):
        name = terminus_value.get("name")

        if name is None:
            return None

        return str(name)

    return str(terminus_value)


def record_has_unusual_amino_acid(record):
    # Reports whether a DBAASP record contains any non-standard amino acid entry.
    unusual_amino_acids = record.get("unusualAminoAcids")

    if unusual_amino_acids is None:
        return False

    if len(unusual_amino_acids) > 0:
        return True

    return False


def extract_bond_type_code(bond):
    # Returns the short type code of one bond record, such as DSB for a disulphide bond.
    #
    # DBAASP nests the bond type: the "type" field holds an object whose own
    # "name" field carries the code, alongside a human-readable description.
    # A plain string under either key is also accepted, so that a simplified
    # record in a test fixture does not need the nesting.
    for key in ["type", "name"]:
        value = bond.get(key)

        if value is None:
            continue

        if isinstance(value, dict):
            nested_code = value.get("name")

            if nested_code is not None:
                return str(nested_code)

            continue

        return str(value)

    return None


def extract_bond_types(record):
    # Returns the distinct bond type codes recorded for a peptide, as a sorted list.
    bond_types = set()

    for group_name in ["intrachainBonds", "interchainBonds"]:
        bond_group = record.get(group_name)

        if bond_group is None:
            continue

        for bond in bond_group:
            code = extract_bond_type_code(bond)

            if code is None:
                # A bond with no type code is still a bond, and the peptide
                # should not pass a filter simply because the code is missing.
                bond_types.add("UNSPECIFIED")
            else:
                bond_types.add(code)

    # Metal coordination bonds are recorded without a type code in DBAASP, so
    # they are given one here rather than being lost.
    coordination_bonds = record.get("coordinationBonds")

    if coordination_bonds is not None:
        if len(coordination_bonds) > 0:
            bond_types.add("COORDINATION")

    return sorted(bond_types)


def record_has_antimicrobial_measurement(record):
    # Reports whether a DBAASP record has at least one measured activity against a target species.
    target_activities = record.get("targetActivities")

    if target_activities is None:
        return False

    for activity in target_activities:
        target_species = activity.get("targetSpecies")

        if target_species is None:
            continue

        species_name = target_species.get("name")

        if species_name is None:
            continue

        if len(species_name.strip()) > 0:
            return True

    return False


def load_dbaasp_records(file_path):
    # Loads the raw DBAASP download into a data frame with the standard columns.
    payload = read_json_file(file_path)

    if "records" not in payload:
        raise DataLoadingError(
            "The DBAASP file " + str(file_path) + " has no 'records' key. It "
            "was probably written by an older version of data_sources.py. "
            "Delete it and run scripts/download_data.py again."
        )

    rows = []

    for record in payload["records"]:
        sequence = record.get("sequence")

        if sequence is None:
            continue

        sequence = sequence.strip().upper()

        bond_types = extract_bond_types(record)

        row = {
            "sequence_id": record.get("dbaaspId"),
            "sequence": sequence,
            "sequence_length": len(sequence),
            "source_database": "DBAASP",
            "name": record.get("name"),
            "n_terminal_modification": extract_terminus_code(record.get("nTerminus")),
            "c_terminal_modification": extract_terminus_code(record.get("cTerminus")),
            "has_unusual_amino_acid": record_has_unusual_amino_acid(record),
            "bond_types": BOND_TYPE_SEPARATOR.join(bond_types),
            "has_antimicrobial_measurement": record_has_antimicrobial_measurement(record),
        }

        rows.append(row)

    frame = pd.DataFrame(rows, columns=STANDARD_COLUMNS)

    return frame


def load_uniprot_records(file_path):
    # Loads the raw UniProt TSV download into a data frame with the standard columns.
    file_path = Path(file_path)

    if not file_path.exists():
        raise DataLoadingError(
            "The file " + str(file_path) + " does not exist. Raw data is not "
            "committed to this repository, so it must be downloaded first by "
            "running: python scripts/download_data.py"
        )

    try:
        raw_frame = pd.read_csv(file_path, sep="\t", dtype=str)
    except pd.errors.ParserError as error:
        raise DataLoadingError(
            "The file " + str(file_path) + " could not be parsed as TSV. It "
            "may have been truncated by an interrupted download. Delete it "
            "and run scripts/download_data.py again. Underlying error: "
            + str(error)
        )

    if "Sequence" not in raw_frame.columns:
        raise DataLoadingError(
            "The UniProt file " + str(file_path) + " has no 'Sequence' "
            "column. The requested field list in data_sources.py may no "
            "longer match what UniProt returns. Columns found: "
            + ", ".join(raw_frame.columns)
        )

    rows = []

    for _, raw_row in raw_frame.iterrows():
        sequence = raw_row["Sequence"]

        if pd.isna(sequence):
            continue

        sequence = str(sequence).strip().upper()

        row = {
            "sequence_id": raw_row.get("Entry"),
            "sequence": sequence,
            "sequence_length": len(sequence),
            "source_database": "UniProtKB/Swiss-Prot",
            "name": raw_row.get("Protein names"),
            # UniProt does not record these properties in the form the
            # positive-set filters need. They are left empty so that the two
            # sources share a schema; the modification filters that use them
            # are only applied to DBAASP records.
            "n_terminal_modification": None,
            "c_terminal_modification": None,
            "has_unusual_amino_acid": False,
            "bond_types": "",
            "has_antimicrobial_measurement": False,
        }

        rows.append(row)

    frame = pd.DataFrame(rows, columns=STANDARD_COLUMNS)

    return frame


def load_raw_datasets(raw_directory=None):
    # Loads both raw downloads and returns them as a positive frame and a negative pool frame.
    if raw_directory is None:
        raw_directory = config.RAW_DATA_DIR

    raw_directory = Path(raw_directory)

    positive_frame = load_dbaasp_records(raw_directory / config.DBAASP_RAW_FILENAME)
    negative_pool_frame = load_uniprot_records(raw_directory / config.UNIPROT_RAW_FILENAME)

    return positive_frame, negative_pool_frame
