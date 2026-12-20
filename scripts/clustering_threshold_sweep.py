"""Measures how the clustering identity threshold changes the cluster structure.

The identity threshold controls how aggressively related peptides are grouped,
and therefore how strict the similarity-aware split is. Thresholds commonly used
for full-length proteins are not appropriate for peptides of 10 to 60 residues,
where a low-identity local alignment carries little evidence of relatedness and
transitive chaining can merge most of the dataset into one cluster.

This script runs the clustering over a range of thresholds on the positive set
and reports the resulting structure, so the value in config.py rests on measured
evidence rather than convention. It is not part of the main pipeline and does
not need to be re-run to reproduce the results.

Run from the project root, after scripts/download_data.py:

    python scripts/clustering_threshold_sweep.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from antimicrobial_peptide_design import config
from antimicrobial_peptide_design import data_loader
from antimicrobial_peptide_design import preprocessing
from antimicrobial_peptide_design import similarity_split


THRESHOLDS_TO_TEST = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def summarise_clustering(cluster_ids, sequence_count):
    # Summarises the cluster structure produced at one identity threshold.
    cluster_sizes = np.bincount(cluster_ids)
    sequences_in_families = int(cluster_sizes[cluster_sizes > 1].sum())

    summary = {
        "clusters": int(len(cluster_sizes)),
        "largest_cluster_size": int(cluster_sizes.max()),
        "singleton_clusters": int((cluster_sizes == 1).sum()),
        "sequences_in_multi_member_clusters": sequences_in_families,
        "proportion_in_multi_member_clusters": round(sequences_in_families / sequence_count, 4),
    }

    return summary


def main():
    # Runs the clustering at each threshold and writes the comparison.
    config.ensure_project_directories()

    try:
        raw_positive_frame = data_loader.load_dbaasp_records(
            config.RAW_DATA_DIR / config.DBAASP_RAW_FILENAME
        )
    except data_loader.DataLoadingError as error:
        print(str(error), flush=True)

        return 1

    positive_frame, _ = preprocessing.filter_positive_sequences(raw_positive_frame)
    sequences = positive_frame["sequence"].tolist()

    print("Clustering threshold sweep over " + str(len(sequences)) + " positive sequences.", flush=True)
    print("", flush=True)
    print("  threshold   clusters   largest   in families   seconds", flush=True)

    results = []

    for threshold in THRESHOLDS_TO_TEST:
        start_time = time.time()

        cluster_ids, _ = similarity_split.cluster_sequences_internally(
            sequences,
            identity_threshold=threshold,
        )

        elapsed_seconds = time.time() - start_time
        summary = summarise_clustering(cluster_ids, len(sequences))
        summary["identity_threshold"] = threshold
        summary["elapsed_seconds"] = round(elapsed_seconds, 1)

        results.append(summary)

        print(
            "  " + ("%.1f" % threshold).rjust(9)
            + str(summary["clusters"]).rjust(11)
            + str(summary["largest_cluster_size"]).rjust(10)
            + (str(summary["sequences_in_multi_member_clusters"])
               + " (" + str(int(round(summary["proportion_in_multi_member_clusters"] * 100))) + "%)").rjust(14)
            + ("%.0f" % elapsed_seconds).rjust(10),
            flush=True,
        )

    report = {
        "sequences": len(sequences),
        "source": "DBAASP positives after filtering",
        "identity_definition": "identical residues in the best local alignment, divided by the length of the shorter sequence",
        "threshold_in_use": config.CLUSTERING_IDENTITY_THRESHOLD,
        "results": results,
    }

    report_path = config.REPORTS_DIR / "clustering_threshold_sweep.json"

    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("", flush=True)
    print("Threshold in use: " + str(config.CLUSTERING_IDENTITY_THRESHOLD), flush=True)
    print("Report written to " + str(report_path), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
