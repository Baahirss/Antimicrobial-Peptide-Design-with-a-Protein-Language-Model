"""Retrieval of peptide sequence data from public databases.

This module is responsible only for fetching data over the network and writing
it to disk unchanged. Parsing, filtering and cleaning happen in data_loader.py
and preprocessing.py. Keeping the two separate means the download runs once and
the rest of the pipeline can be re-run and tested against local files without
network access.

Two sources are used.

DBAASP (https://dbaasp.org) supplies the positive antimicrobial sequences. Its
data access policy permits redistribution with attribution, which is why it was
chosen over APD and DRAMP. The REST endpoint used here is the one the DBAASP
search page itself calls; the published specification is at
https://dbaasp.org/v3/api-docs

UniProtKB reviewed entries (Swiss-Prot) supply the negative pool. These are
presumed negatives, not experimentally confirmed non-antimicrobial sequences.
No database records a peptide as having been tested and found inactive at any
useful scale, so the negative class is defined by a sampling rule rather than by
evidence. This is stated wherever the negatives are used.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

from . import config


class DataDownloadError(RuntimeError):
    """Raised when a public database cannot be reached or returns unusable data."""


def build_dbaasp_listing_url(offset, limit):
    # Builds the DBAASP listing URL for one page of ribosomally synthesised monomers.
    parameters = [
        "offset=" + str(offset),
        "limit=" + str(limit),
        "complexity.value=monomer",
    ]

    if config.REQUIRE_RIBOSOMAL_SYNTHESIS:
        parameters.append("synthesisType.value=Ribosomal")

    query = "&".join(parameters)
    url = config.DBAASP_PEPTIDES_ENDPOINT + "?" + query

    return url


def request_json(url, timeout_seconds):
    # Performs one GET request and returns the decoded JSON body.
    headers = {"Accept": "application/json"}

    try:
        response = requests.get(url, headers=headers, timeout=timeout_seconds)
    except requests.exceptions.Timeout:
        raise DataDownloadError(
            "The request to " + url + " timed out after "
            + str(timeout_seconds) + " seconds. The database host may be "
            "temporarily unavailable. Try again later, or check whether the "
            "host is reachable from this network."
        )
    except requests.exceptions.ConnectionError as error:
        raise DataDownloadError(
            "Could not connect to " + url + ". Check the network connection "
            "and whether the host is reachable. Underlying error: " + str(error)
        )

    if response.status_code != 200:
        raise DataDownloadError(
            "The request to " + url + " returned HTTP status "
            + str(response.status_code) + ". The endpoint may have changed. "
            "Check the current specification at https://dbaasp.org/v3/api-docs"
        )

    try:
        payload = response.json()
    except ValueError:
        raise DataDownloadError(
            "The response from " + url + " was not valid JSON. The endpoint "
            "may now return an HTML page instead of data, which usually means "
            "the API path has changed."
        )

    return payload


def fetch_dbaasp_listing(progress_callback=None):
    # Downloads every DBAASP listing record matching the positive-set source filters.
    first_page_url = build_dbaasp_listing_url(0, config.DBAASP_PAGE_SIZE)
    first_page = request_json(first_page_url, config.DBAASP_REQUEST_TIMEOUT_SECONDS)

    if "totalCount" not in first_page:
        raise DataDownloadError(
            "The DBAASP listing response did not contain a totalCount field. "
            "The response format has changed and build_dbaasp_listing_url "
            "needs updating."
        )

    total_count = first_page["totalCount"]
    records = list(first_page.get("data", []))

    offset = config.DBAASP_PAGE_SIZE

    while offset < total_count:
        time.sleep(config.DBAASP_REQUEST_DELAY_SECONDS)

        page_url = build_dbaasp_listing_url(offset, config.DBAASP_PAGE_SIZE)
        page = request_json(page_url, config.DBAASP_REQUEST_TIMEOUT_SECONDS)
        page_records = page.get("data", [])

        if len(page_records) == 0:
            break

        records.extend(page_records)
        offset = offset + config.DBAASP_PAGE_SIZE

        if progress_callback is not None:
            progress_callback(len(records), total_count)

    return records, total_count


def fetch_dbaasp_detail(peptide_id):
    # Downloads the full DBAASP record for one peptide, including modifications and activities.
    url = config.DBAASP_PEPTIDES_ENDPOINT + "/" + str(peptide_id)
    record = request_json(url, config.DBAASP_REQUEST_TIMEOUT_SECONDS)

    return record


def fetch_dbaasp_details_concurrently(peptide_ids, progress_callback=None):
    # Downloads the detail record for each peptide using a small pool of workers.
    detail_by_id = {}
    completed_count = 0

    with ThreadPoolExecutor(max_workers=config.DBAASP_MAX_CONCURRENT_REQUESTS) as executor:
        futures = {}

        for peptide_id in peptide_ids:
            future = executor.submit(fetch_dbaasp_detail, peptide_id)
            futures[future] = peptide_id

        for future in as_completed(futures):
            peptide_id = futures[future]

            try:
                detail_by_id[peptide_id] = future.result()
            except DataDownloadError as error:
                raise DataDownloadError(
                    "Failed while downloading DBAASP peptide "
                    + str(peptide_id) + ". Underlying error: " + str(error)
                )

            completed_count = completed_count + 1

            if progress_callback is not None:
                progress_callback(completed_count, len(peptide_ids))

    # The results are reassembled in the original listing order so that the
    # saved file does not depend on the order in which requests happened to
    # complete.
    detail_records = []

    for peptide_id in peptide_ids:
        detail_records.append(detail_by_id[peptide_id])

    return detail_records


def download_dbaasp_peptides(output_path, progress_callback=None):
    # Downloads DBAASP listings and the matching detail records, then writes them to one JSON file.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    listing_records, total_count = fetch_dbaasp_listing()

    peptide_ids = []

    for record in listing_records:
        peptide_id = record.get("id")

        if peptide_id is not None:
            peptide_ids.append(peptide_id)

    # The listing response does not report unusual amino acids, intrachain
    # bonds or measured activities, all of which the positive-set filters need.
    # Those fields only appear in the per-peptide detail records, so each
    # surviving identifier is fetched individually. Request latency dominates,
    # so a small number of workers run concurrently.
    detail_records = fetch_dbaasp_details_concurrently(
        peptide_ids,
        progress_callback=progress_callback,
    )

    if config.REQUIRE_RIBOSOMAL_SYNTHESIS:
        synthesis_type_filter = "Ribosomal"
    else:
        synthesis_type_filter = None

    payload = {
        "source": "DBAASP",
        "source_url": config.DBAASP_BASE_URL,
        "endpoint": config.DBAASP_PEPTIDES_ENDPOINT,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "listing_filters": {
            "complexity": "monomer",
            "synthesis_type": synthesis_type_filter,
        },
        "listing_total_count": total_count,
        "record_count": len(detail_records),
        "records": detail_records,
    }

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    return payload


def build_uniprot_query():
    # Builds the UniProt query string selecting reviewed entries in the project length range.
    length_clause = (
        "length:["
        + str(config.MINIMUM_SEQUENCE_LENGTH)
        + " TO "
        + str(config.MAXIMUM_SEQUENCE_LENGTH)
        + "]"
    )

    clauses = ["reviewed:true", length_clause]

    for keyword in config.UNIPROT_EXCLUDED_KEYWORDS:
        clauses.append('NOT keyword:"' + keyword + '"')

    query = " AND ".join(clauses)

    return query


def download_uniprot_negatives(output_path, progress_callback=None):
    # Downloads reviewed UniProt entries in the project length range and writes them as TSV.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    parameters = {
        "query": build_uniprot_query(),
        "format": "tsv",
        "fields": "accession,id,protein_name,organism_name,length,sequence,keyword",
        "size": config.UNIPROT_PAGE_SIZE,
    }

    url = config.UNIPROT_SEARCH_ENDPOINT
    collected_lines = []
    header_line = None
    page_number = 0

    while url is not None:
        try:
            if page_number == 0:
                response = requests.get(
                    url,
                    params=parameters,
                    timeout=config.UNIPROT_REQUEST_TIMEOUT_SECONDS,
                )
            else:
                response = requests.get(
                    url,
                    timeout=config.UNIPROT_REQUEST_TIMEOUT_SECONDS,
                )
        except requests.exceptions.Timeout:
            raise DataDownloadError(
                "The UniProt request timed out after "
                + str(config.UNIPROT_REQUEST_TIMEOUT_SECONDS)
                + " seconds. UniProt paginates large result sets, so a slow "
                "connection can exceed this. Try again, or reduce "
                "UNIPROT_PAGE_SIZE in config.py."
            )
        except requests.exceptions.ConnectionError as error:
            raise DataDownloadError(
                "Could not connect to UniProt at " + url + ". Check the "
                "network connection. Underlying error: " + str(error)
            )

        if response.status_code != 200:
            raise DataDownloadError(
                "UniProt returned HTTP status " + str(response.status_code)
                + " for the negative-set query. The query syntax may be "
                "invalid; check build_uniprot_query against the current "
                "UniProt REST documentation at https://rest.uniprot.org/"
            )

        page_lines = response.text.splitlines()

        if len(page_lines) == 0:
            break

        if header_line is None:
            header_line = page_lines[0]

        collected_lines.extend(page_lines[1:])
        page_number = page_number + 1

        if progress_callback is not None:
            progress_callback(len(collected_lines), None)

        url = extract_uniprot_next_url(response)

    if header_line is None:
        raise DataDownloadError(
            "UniProt returned no data for the negative-set query. The query "
            "may be too restrictive, or a keyword in "
            "UNIPROT_EXCLUDED_KEYWORDS may no longer exist."
        )

    with open(output_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(header_line + "\n")

        for line in collected_lines:
            handle.write(line + "\n")

    return len(collected_lines)


def extract_uniprot_next_url(response):
    # Returns the next-page URL from a UniProt response Link header, or None when finished.
    link_header = response.headers.get("Link")

    if link_header is None:
        return None

    if 'rel="next"' not in link_header:
        return None

    start = link_header.find("<")
    end = link_header.find(">")

    if start == -1:
        return None

    if end == -1:
        return None

    next_url = link_header[start + 1:end]

    return next_url


def write_download_manifest(manifest_path, entries):
    # Records what was downloaded, from where and when, so a later run can be compared to this one.
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "entries": entries,
    }

    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    return manifest
