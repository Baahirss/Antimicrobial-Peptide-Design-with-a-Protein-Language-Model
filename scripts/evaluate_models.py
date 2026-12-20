"""Assembles the comparison tables from the training reports already produced.

This script computes nothing. It reads the JSON reports written by
scripts/train_models.py and arranges them into the tables the write-up uses, so
that a table can never contain a figure that was not produced by a run.

Three comparisons are produced, each answering a separate question.

The representation comparison asks whether a protein language model embedding
carries information that hand-built composition features do not. It is read from
the cross-validated figures, because those consult the test partition once and
are therefore the fair basis for choosing between representations.

The shuffled-sequence comparison asks how much of each representation's score
survives when residue order is destroyed and composition is preserved. A
representation whose score barely falls is reading composition, whatever model
produced it.

The split comparison asks how much a score depends on related sequences
appearing in both partitions, by placing the similarity-aware and random splits
side by side.

Run from the project root, after scripts/train_models.py:

    python scripts/evaluate_models.py
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from antimicrobial_peptide_design import config
from antimicrobial_peptide_design import evaluation
from antimicrobial_peptide_design import model_training


def parse_arguments():
    # Reads the command-line options selecting which training reports to assemble.
    parser = argparse.ArgumentParser(
        description="Assembles comparison tables from the training reports.",
    )
    parser.add_argument(
        "--scope",
        default=config.DEFAULT_POSITIVE_SCOPE,
        choices=sorted(config.POSITIVE_SCOPE_PRESETS.keys()),
        help="Positive-set scope of the reports to assemble.",
    )
    parser.add_argument(
        "--ratio",
        type=int,
        default=config.HEADLINE_NEGATIVE_RATIO,
        help="Presumed negatives per positive in the reports to assemble.",
    )
    parser.add_argument(
        "--sampling",
        default="length_matched",
        choices=config.NEGATIVE_SAMPLING_STRATEGIES,
        help="Negative sampling strategy of the reports to assemble.",
    )

    arguments = parser.parse_args()

    return arguments


def find_training_reports(scope_name, negatives_per_positive, sampling_strategy):
    # Finds every training report matching one dataset configuration.
    prefix = (
        "training_" + scope_name + "_ratio_1to" + str(negatives_per_positive)
        + "_" + sampling_strategy + "_"
    )

    report_paths = []

    for path in sorted(config.REPORTS_DIR.glob(prefix + "*.json")):
        report_paths.append(path)

    return report_paths


def read_report(report_path):
    # Reads one training report and returns its contents.
    try:
        with open(report_path, encoding="utf-8") as handle:
            report = json.load(handle)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "The training report at " + str(report_path) + " is not valid JSON. "
            "It was probably written by a run that was interrupted, so delete "
            "it and rerun scripts/train_models.py for that representation. "
            "Underlying error: " + str(error)
        )

    return report


def format_cross_validated(fold_summary, metric_name):
    # Formats one cross-validated metric as a mean with its standard deviation across folds.
    entry = fold_summary[metric_name]

    if entry["folds"] == 0:
        return "not defined"

    formatted = (
        ("%.3f" % entry["mean"]) + " (sd "
        + ("%.3f" % entry["standard_deviation"]) + ")"
    )

    return formatted


def build_representation_table(reports):
    # Builds the table comparing feature representations on the similarity-aware split.
    lines = []
    lines.append("| Representation | Classifier | Features | Cross-validated PR-AUC | Held-out PR-AUC |")
    lines.append("|---|---|---|---|---|")

    for report in reports:
        results = report["results"].get("similarity_aware")

        if results is None:
            continue

        for classifier_name in model_training.CLASSIFIER_NAMES:
            entry = results.get(classifier_name)

            if entry is None:
                continue

            held_out = entry["held_out"]

            lines.append(
                "| " + report["features"]
                + " | " + classifier_name.replace("_", " ")
                + " | " + str(entry["feature_count"])
                + " | " + format_cross_validated(entry["cross_validation"]["fold_summary"], "pr_auc")
                + " | " + evaluation.format_metric_with_interval(
                    held_out["point_estimates"]["pr_auc"],
                    held_out["confidence_intervals"].get("pr_auc"),
                )
                + " |"
            )

    table = "\n".join(lines)

    return table


def build_shuffled_control_table(reports):
    # Builds the table comparing each representation against its shuffled-sequence control.
    lines = []
    lines.append("| Representation | Classifier | Real sequences | Shuffled sequences | Difference |")
    lines.append("|---|---|---|---|---|")

    for report in reports:
        real_results = report["results"].get("similarity_aware")
        control_results = report["results"].get("shuffled_control")

        if real_results is None:
            continue

        if control_results is None:
            continue

        for classifier_name in model_training.CLASSIFIER_NAMES:
            real_entry = real_results.get(classifier_name)
            control_entry = control_results.get(classifier_name)

            if real_entry is None:
                continue

            if control_entry is None:
                continue

            real_value = real_entry["cross_validation"]["fold_summary"]["pr_auc"]["mean"]
            control_value = control_entry["cross_validation"]["fold_summary"]["pr_auc"]["mean"]

            lines.append(
                "| " + report["features"]
                + " | " + classifier_name.replace("_", " ")
                + " | " + ("%.3f" % real_value)
                + " | " + ("%.3f" % control_value)
                + " | " + ("%+.3f" % (real_value - control_value))
                + " |"
            )

    table = "\n".join(lines)

    return table


def build_split_comparison_table(reports):
    # Builds the table comparing the similarity-aware split against the random split.
    lines = []
    lines.append("| Representation | Classifier | Similarity-aware | Random split | Difference |")
    lines.append("|---|---|---|---|---|")

    for report in reports:
        similarity_results = report["results"].get("similarity_aware")
        random_results = report["results"].get("random")

        if similarity_results is None:
            continue

        if random_results is None:
            continue

        for classifier_name in model_training.CLASSIFIER_NAMES:
            similarity_entry = similarity_results.get(classifier_name)
            random_entry = random_results.get(classifier_name)

            if similarity_entry is None:
                continue

            if random_entry is None:
                continue

            similarity_value = similarity_entry["cross_validation"]["fold_summary"]["pr_auc"]["mean"]
            random_value = random_entry["cross_validation"]["fold_summary"]["pr_auc"]["mean"]

            lines.append(
                "| " + report["features"]
                + " | " + classifier_name.replace("_", " ")
                + " | " + ("%.3f" % similarity_value)
                + " | " + ("%.3f" % random_value)
                + " | " + ("%+.3f" % (similarity_value - random_value))
                + " |"
            )

    table = "\n".join(lines)

    return table


def main():
    # Reads every matching training report and writes the comparison tables.
    arguments = parse_arguments()
    config.ensure_project_directories()

    report_paths = find_training_reports(
        arguments.scope,
        arguments.ratio,
        arguments.sampling,
    )

    if len(report_paths) == 0:
        print(
            "No training reports found for scope '" + arguments.scope + "' at a "
            "ratio of 1 to " + str(arguments.ratio) + " with "
            + arguments.sampling + " negatives. Run scripts/train_models.py "
            "for at least one representation first.",
            flush=True,
        )

        return 1

    reports = []

    for report_path in report_paths:
        try:
            reports.append(read_report(report_path))
        except RuntimeError as error:
            print(str(error), flush=True)

            return 1

    print("Assembled from " + str(len(reports)) + " training reports.", flush=True)
    print("", flush=True)

    sections = [
        (
            "Feature representations, similarity-aware split",
            build_representation_table(reports),
            "Cross-validated figures are the basis for comparison. The held-out "
            "column is a single draw and is reported for completeness.",
        ),
        (
            "Shuffled-sequence control, cross-validated PR-AUC",
            build_shuffled_control_table(reports),
            "Shuffling preserves amino acid composition exactly and destroys "
            "residue order. A representation whose score barely falls is "
            "reading composition alone.",
        ),
        (
            "Similarity-aware against random split, cross-validated PR-AUC",
            build_split_comparison_table(reports),
            "A positive difference means the similarity-aware estimate is the "
            "higher of the two, which would be unexpected and should be read "
            "against the multi-seed results before being interpreted.",
        ),
    ]

    document_lines = []
    document_lines.append("# Results tables")
    document_lines.append("")
    document_lines.append(
        "Assembled by scripts/evaluate_models.py from the training reports in "
        "outputs/reports/. Every figure below was produced by running the code."
    )
    document_lines.append("")
    document_lines.append(
        "Dataset: " + arguments.scope + " scope, 1 to " + str(arguments.ratio)
        + " positive to presumed-negative ratio, " + arguments.sampling
        + " negatives."
    )
    document_lines.append("")

    for title, table, note in sections:
        print(title, flush=True)
        print(table, flush=True)
        print("", flush=True)

        document_lines.append("## " + title)
        document_lines.append("")
        document_lines.append(note)
        document_lines.append("")
        document_lines.append(table)
        document_lines.append("")

    output_name = (
        "results_tables_" + arguments.scope + "_ratio_1to" + str(arguments.ratio)
        + "_" + arguments.sampling + ".md"
    )
    output_path = config.REPORTS_DIR / output_name

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(document_lines))

    print("Tables written to " + str(output_path), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
