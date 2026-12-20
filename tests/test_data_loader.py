"""Tests for parsing raw database downloads.

The fixtures below are small files written into a temporary directory, shaped
like the real responses, so the tests run without network access and without
depending on anything already downloaded.
"""

import json

import pandas as pd
import pytest

from antimicrobial_peptide_design import data_loader


def build_dbaasp_record(dbaasp_id, sequence, n_terminus=None, c_terminus=None, unusual=None, intrachain=None, activities=None):
    # Builds one DBAASP-shaped detail record for use in the test fixtures.
    if unusual is None:
        unusual = []

    if intrachain is None:
        intrachain = []

    if activities is None:
        activities = [{"targetSpecies": {"name": "Escherichia coli ATCC 25922"}}]

    record = {
        "dbaaspId": dbaasp_id,
        "id": 1,
        "name": "test peptide",
        "sequence": sequence,
        "sequenceLength": len(sequence),
        "nTerminus": n_terminus,
        "cTerminus": c_terminus,
        "unusualAminoAcids": unusual,
        "intrachainBonds": intrachain,
        "interchainBonds": [],
        "coordinationBonds": [],
        "targetActivities": activities,
    }

    return record


@pytest.fixture
def dbaasp_file(tmp_path):
    # Writes a small DBAASP-shaped JSON file and returns its path.
    records = [
        build_dbaasp_record("DBAASPR_1", "GIGKFLHSAKKFGKAFVGEIMNS"),
        build_dbaasp_record("DBAASPR_2", "KWKLFKKIEKVGQNIRDGIIKAG", c_terminus="AMD"),
        build_dbaasp_record("DBAASPR_3", "RRWWRRWWRRWW", unusual=[{"name": "Orn"}]),
        build_dbaasp_record("DBAASPR_4", "LLGDFFRKSKEKIGKEF", intrachain=[{"name": "DSB"}]),
        build_dbaasp_record("DBAASPR_5", "AAAAKKKKLLLLGGGG", activities=[]),
        build_dbaasp_record(
            "DBAASPR_6",
            "GLFDIVKKVVGALGSL",
            intrachain=[{"name": "DSB"}, {"name": "TIE"}],
        ),
    ]

    payload = {
        "source": "DBAASP",
        "record_count": len(records),
        "retrieved_at": "2026-12-19T00:00:00+00:00",
        "records": records,
    }

    file_path = tmp_path / "dbaasp_peptides.json"

    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    return file_path


@pytest.fixture
def uniprot_file(tmp_path):
    # Writes a small UniProt-shaped TSV file and returns its path.
    lines = [
        "Entry\tEntry Name\tProtein names\tOrganism\tLength\tSequence\tKeywords",
        "P00001\tTEST1_HUMAN\tTest protein 1\tHomo sapiens\t20\tACDEFGHIKLMNPQRSTVWY\tCytoplasm",
        "P00002\tTEST2_HUMAN\tTest protein 2\tHomo sapiens\t16\tMLQFLLGFTLGNVVG\tMembrane",
    ]

    file_path = tmp_path / "uniprot_reviewed_short.tsv"

    with open(file_path, "w", encoding="utf-8", newline="\n") as handle:
        for line in lines:
            handle.write(line + "\n")

    return file_path


def test_dbaasp_loader_returns_one_row_per_record(dbaasp_file):
    # Checks that every record in the download becomes a row.
    frame = data_loader.load_dbaasp_records(dbaasp_file)

    assert len(frame) == 6


def test_dbaasp_loader_uses_the_standard_columns(dbaasp_file):
    # Checks that the loader output matches the shared schema.
    frame = data_loader.load_dbaasp_records(dbaasp_file)

    assert list(frame.columns) == data_loader.STANDARD_COLUMNS


def test_dbaasp_loader_records_the_terminal_modification_code(dbaasp_file):
    # Checks that the modification is recorded by its code, not reduced to a yes or no.
    #
    # Which modifications disqualify a peptide is a configurable decision, so
    # the loader must preserve enough detail for preprocessing to make it.
    frame = data_loader.load_dbaasp_records(dbaasp_file)
    row = frame.loc[frame["sequence_id"] == "DBAASPR_2"].iloc[0]

    assert row["c_terminal_modification"] == "AMD"


def test_dbaasp_loader_records_no_modification_as_missing(dbaasp_file):
    # Checks that an unmodified peptide records no terminal modification.
    frame = data_loader.load_dbaasp_records(dbaasp_file)
    row = frame.loc[frame["sequence_id"] == "DBAASPR_1"].iloc[0]

    assert pd.isna(row["n_terminal_modification"])
    assert pd.isna(row["c_terminal_modification"])


def test_dbaasp_loader_detects_unusual_amino_acids(dbaasp_file):
    # Checks that a record listing a non-standard residue is flagged.
    frame = data_loader.load_dbaasp_records(dbaasp_file)
    row = frame.loc[frame["sequence_id"] == "DBAASPR_3"].iloc[0]

    assert bool(row["has_unusual_amino_acid"])


def test_bond_type_is_read_from_the_nested_type_object():
    # Checks that the bond type code is read from the shape DBAASP actually returns.
    #
    # DBAASP records the type under "type" as an object carrying both a code and
    # a description. Reading the wrong key silently labels every bond as
    # unspecified, which would make every bonded peptide fail the scope filter
    # regardless of what the scope allows.
    bond = {
        "chainParticipating": {"description": "Sidechain-Sidechain Bond", "id": 2, "name": "SSB"},
        "cycleType": {"description": "Cystine", "id": 4, "name": "CST"},
        "id": 12,
        "position1": 3,
        "position2": 34,
        "type": {"description": "Disulfide Bond", "id": 58, "name": "DSB"},
    }

    assert data_loader.extract_bond_type_code(bond) == "DSB"


def test_bond_with_no_recognisable_type_returns_none():
    # Checks that a bond with no type code is reported as unknown rather than guessed at.
    assert data_loader.extract_bond_type_code({"id": 1, "position1": 2}) is None


def test_a_typeless_bond_is_recorded_as_unspecified():
    # Checks that a bond with no type code is still recorded, so it can disqualify the peptide.
    record = {"intrachainBonds": [{"id": 1, "position1": 2, "position2": 9}]}

    assert data_loader.extract_bond_types(record) == ["UNSPECIFIED"]


def test_a_peptide_with_no_bonds_records_an_empty_list():
    # Checks that a linear peptide produces no bond codes at all.
    assert data_loader.extract_bond_types({"intrachainBonds": []}) == []
    assert data_loader.extract_bond_types({}) == []


def test_coordination_bonds_are_given_a_code():
    # Checks that metal coordination bonds are recorded rather than lost.
    record = {"coordinationBonds": [{"id": 3}]}

    assert data_loader.extract_bond_types(record) == ["COORDINATION"]


def test_dbaasp_loader_records_bond_types_by_code(dbaasp_file):
    # Checks that bonds are recorded by type, so the scope can allow some and not others.
    frame = data_loader.load_dbaasp_records(dbaasp_file)
    row = frame.loc[frame["sequence_id"] == "DBAASPR_4"].iloc[0]

    assert row["bond_types"] == "DSB"


def test_dbaasp_loader_records_several_bond_types_together(dbaasp_file):
    # Checks that a peptide with more than one bond type records all of them.
    frame = data_loader.load_dbaasp_records(dbaasp_file)
    row = frame.loc[frame["sequence_id"] == "DBAASPR_6"].iloc[0]
    recorded = row["bond_types"].split(data_loader.BOND_TYPE_SEPARATOR)

    assert sorted(recorded) == ["DSB", "TIE"]


def test_dbaasp_loader_records_an_unmodified_peptide_with_no_bonds(dbaasp_file):
    # Checks that a linear peptide records an empty bond list.
    frame = data_loader.load_dbaasp_records(dbaasp_file)
    row = frame.loc[frame["sequence_id"] == "DBAASPR_1"].iloc[0]

    assert row["bond_types"] == ""


def test_dbaasp_loader_detects_measured_activity(dbaasp_file):
    # Checks that the presence and absence of an activity measurement are distinguished.
    frame = data_loader.load_dbaasp_records(dbaasp_file)

    with_activity = frame.loc[frame["sequence_id"] == "DBAASPR_1"].iloc[0]
    without_activity = frame.loc[frame["sequence_id"] == "DBAASPR_5"].iloc[0]

    assert bool(with_activity["has_antimicrobial_measurement"])
    assert not bool(without_activity["has_antimicrobial_measurement"])


def test_dbaasp_loader_records_sequence_length_from_the_sequence(dbaasp_file):
    # Checks that length is recomputed from the sequence rather than trusted from the source.
    frame = data_loader.load_dbaasp_records(dbaasp_file)

    for _, row in frame.iterrows():
        assert row["sequence_length"] == len(row["sequence"])


def test_uniprot_loader_returns_one_row_per_entry(uniprot_file):
    # Checks that every TSV data line becomes a row.
    frame = data_loader.load_uniprot_records(uniprot_file)

    assert len(frame) == 2


def test_uniprot_loader_uses_the_standard_columns(uniprot_file):
    # Checks that both sources produce the same schema.
    frame = data_loader.load_uniprot_records(uniprot_file)

    assert list(frame.columns) == data_loader.STANDARD_COLUMNS


def test_uniprot_loader_records_the_source_database(uniprot_file):
    # Checks that the origin of each sequence is retained for the dataset documentation.
    frame = data_loader.load_uniprot_records(uniprot_file)

    for source in frame["source_database"]:
        assert source == "UniProtKB/Swiss-Prot"


def test_missing_file_raises_an_explanatory_error(tmp_path):
    # Checks that an absent download points the reader at the download script.
    with pytest.raises(data_loader.DataLoadingError) as error:
        data_loader.load_dbaasp_records(tmp_path / "absent.json")

    assert "scripts/download_data.py" in str(error.value)


def test_malformed_json_raises_an_explanatory_error(tmp_path):
    # Checks that a truncated download is reported as such rather than as a parser traceback.
    file_path = tmp_path / "broken.json"

    with open(file_path, "w", encoding="utf-8") as handle:
        handle.write('{"records": [')

    with pytest.raises(data_loader.DataLoadingError) as error:
        data_loader.load_dbaasp_records(file_path)

    assert "not valid JSON" in str(error.value)


def test_unexpected_json_structure_raises_an_explanatory_error(tmp_path):
    # Checks that a file missing the records key names the problem.
    file_path = tmp_path / "wrong_shape.json"

    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump({"data": []}, handle)

    with pytest.raises(data_loader.DataLoadingError) as error:
        data_loader.load_dbaasp_records(file_path)

    assert "no 'records' key" in str(error.value)


def test_uniprot_file_without_a_sequence_column_raises_an_explanatory_error(tmp_path):
    # Checks that a changed UniProt field list is reported with the columns actually found.
    file_path = tmp_path / "no_sequence.tsv"

    with open(file_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("Entry\tLength\n")
        handle.write("P00001\t20\n")

    with pytest.raises(data_loader.DataLoadingError) as error:
        data_loader.load_uniprot_records(file_path)

    assert "no 'Sequence' column" in str(error.value)


