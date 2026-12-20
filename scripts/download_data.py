"""Downloads the raw peptide sequence data this project depends on.

This script is separate from the rest of the pipeline because downloading is
slow, depends on external services staying available, and should not repeat on
every run. It writes the raw responses to data/raw/ unchanged, together with a
manifest recording what was retrieved and when, so that a later run can be
compared against this one.

No sequence data is committed to this repository. DBAASP permits redistribution
with attribution, but the other databases consulted during the review do not,
and shipping code rather than data keeps the licensing position unambiguous.

Run from the project root:

    python scripts/download_data.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from antimicrobial_peptide_design import config
from antimicrobial_peptide_design import data_sources


def report_dbaasp_progress(completed, total):
    # Prints a single-line progress indicator for the DBAASP detail downloads.
    if completed % 100 != 0:
        if completed != total:
            return None

    message = "  DBAASP detail records: " + str(completed) + " of " + str(total)
    print(message, flush=True)

    return completed


def report_uniprot_progress(completed, total):
    # Prints a single-line progress indicator for the UniProt paged download.
    if completed % 5000 != 0:
        return None

    message = "  UniProt records: " + str(completed)
    print(message, flush=True)

    return completed


def download_positives(raw_directory):
    # Downloads the DBAASP positive-set source data and returns a manifest entry.
    output_path = raw_directory / config.DBAASP_RAW_FILENAME

    print("Downloading DBAASP peptides.", flush=True)
    print("  Source: " + config.DBAASP_PEPTIDES_ENDPOINT, flush=True)
    print("  Filters: monomer, ribosomally synthesised", flush=True)
    print(
        "  The listing is fetched first, then one detail record per peptide, "
        "because modifications and activity measurements appear only in the "
        "detail records. This takes a while.",
        flush=True,
    )

    payload = data_sources.download_dbaasp_peptides(
        output_path,
        progress_callback=report_dbaasp_progress,
    )

    print("  Wrote " + str(payload["record_count"]) + " records to " + str(output_path), flush=True)

    entry = {
        "name": "dbaasp_peptides",
        "role": "positive_set_source",
        "source": "DBAASP",
        "source_url": config.DBAASP_BASE_URL,
        "file": config.DBAASP_RAW_FILENAME,
        "record_count": payload["record_count"],
        "retrieved_at": payload["retrieved_at"],
        "attribution_required": True,
        "attribution_note": (
            "Data obtained from DBAASP (https://dbaasp.org), an open-access "
            "AMP data resource. See docs/references.md for the full "
            "acknowledgement and citation."
        ),
    }

    return entry


def download_negatives(raw_directory):
    # Downloads the UniProt presumed-negative pool and returns a manifest entry.
    output_path = raw_directory / config.UNIPROT_RAW_FILENAME

    print("Downloading UniProtKB reviewed entries.", flush=True)
    print("  Source: " + config.UNIPROT_SEARCH_ENDPOINT, flush=True)
    print("  Query: " + data_sources.build_uniprot_query(), flush=True)
    print(
        "  These are presumed negatives. UniProt does not record sequences "
        "as having been tested and found inactive, so the negative class is "
        "defined by the absence of an antimicrobial annotation.",
        flush=True,
    )

    record_count = data_sources.download_uniprot_negatives(
        output_path,
        progress_callback=report_uniprot_progress,
    )

    print("  Wrote " + str(record_count) + " records to " + str(output_path), flush=True)

    entry = {
        "name": "uniprot_reviewed_short",
        "role": "presumed_negative_pool_source",
        "source": "UniProtKB/Swiss-Prot",
        "source_url": "https://www.uniprot.org/",
        "file": config.UNIPROT_RAW_FILENAME,
        "record_count": record_count,
        "query": data_sources.build_uniprot_query(),
        "licence": "CC BY 4.0",
    }

    return entry


def main():
    # Downloads both raw datasets and writes the download manifest.
    config.ensure_project_directories()
    raw_directory = config.RAW_DATA_DIR

    manifest_entries = []

    try:
        manifest_entries.append(download_positives(raw_directory))
        manifest_entries.append(download_negatives(raw_directory))
    except data_sources.DataDownloadError as error:
        print("", flush=True)
        print("Download failed.", flush=True)
        print(str(error), flush=True)

        return 1

    manifest_path = raw_directory / config.DOWNLOAD_MANIFEST_FILENAME
    data_sources.write_download_manifest(manifest_path, manifest_entries)

    print("", flush=True)
    print("Download complete. Manifest written to " + str(manifest_path), flush=True)
    print("Next step: python scripts/prepare_data.py", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
