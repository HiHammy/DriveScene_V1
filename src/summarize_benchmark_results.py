import csv
from collections import defaultdict
from pathlib import Path

MODEL_NAME = "yolov8m"

SELECTION_CSV = Path(
    "results/benchmark/benchmark_selection.csv"
)

EVALUATION_ROOT = Path(
    f"results/benchmark/evaluations/{MODEL_NAME}"
)

SEQUENCE_OUTPUT = Path(
    f"results/benchmark/{MODEL_NAME}_benchmark_summary.csv"
)

CATEGORY_OUTPUT = Path(
    f"results/benchmark/{MODEL_NAME}_category_summary.csv"
)

OVERALL_OUTPUT = Path(
    f"results/benchmark/{MODEL_NAME}_overall_summary.csv"
)


def read_csv_rows(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def as_int(row, key):
    return int(float(row[key]))


def as_float(row, key):
    return float(row[key])


def safe_divide(numerator, denominator):
    if denominator == 0:
        return 0.0
    return numerator / denominator


def aggregate(rows, label):
    true_positives = sum(
        row["true_positives"] for row in rows
    )
    false_positives = sum(
        row["false_positives"] for row in rows
    )
    false_negatives = sum(
        row["false_negatives"] for row in rows
    )

    frames = sum(
        row["frames_evaluated"] for row in rows
    )
    gt_tracks = sum(
        row["ground_truth_tracks"] for row in rows
    )
    matched_tracks = sum(
        row["matched_ground_truth_tracks"]
        for row in rows
    )
    id_switches = sum(
        row["total_id_switches"] for row in rows
    )
    gt_boxes = sum(
        row["ground_truth_boxes_evaluated"]
        for row in rows
    )

    precision = safe_divide(
        true_positives,
        true_positives + false_positives,
    )
    recall = safe_divide(
        true_positives,
        true_positives + false_negatives,
    )
    f1 = safe_divide(
        2 * precision * recall,
        precision + recall,
    )

    weighted_iou = safe_divide(
        sum(
            row["mean_matched_iou"]
            * row["true_positives"]
            for row in rows
        ),
        true_positives,
    )

    macro_track_coverage = safe_divide(
        sum(row["mean_track_coverage"] for row in rows),
        len(rows),
    )

    macro_track_consistency = safe_divide(
        sum(
            row["mean_track_consistency"]
            for row in rows
        ),
        len(rows),
    )

    return {
        "group": label,
        "sequence_count": len(rows),
        "frames_evaluated": frames,
        "ground_truth_boxes_evaluated": gt_boxes,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou_weighted": weighted_iou,
        "ground_truth_tracks": gt_tracks,
        "matched_ground_truth_tracks": matched_tracks,
        "total_id_switches": id_switches,
        "id_switches_per_matched_track": safe_divide(
            id_switches,
            matched_tracks,
        ),
        "id_switches_per_1000_gt_boxes": (
            safe_divide(id_switches, gt_boxes) * 1000
        ),
        "mean_track_coverage_macro": (
            macro_track_coverage
        ),
        "mean_track_consistency_macro": (
            macro_track_consistency
        ),
    }


def write_rows(path, rows):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    selection_rows = read_csv_rows(SELECTION_CSV)

    sequence_results = []
    missing = []

    for metadata in selection_rows:
        sequence = metadata["sequence_name"]

        summary_path = (
            EVALUATION_ROOT
            / sequence
            / "tracking_eval_summary.csv"
        )

        if not summary_path.exists():
            missing.append(sequence)
            continue

        summary_rows = read_csv_rows(summary_path)

        if len(summary_rows) != 1:
            raise RuntimeError(
                f"Expected one summary row in {summary_path}, "
                f"found {len(summary_rows)}."
            )

        summary = summary_rows[0]

        gt_rows_loaded = as_int(
            summary,
            "ground_truth_rows_loaded_before_ignore",
        )
        gt_rows_ignored = as_int(
            summary,
            "ground_truth_rows_ignored",
        )
        gt_boxes_evaluated = (
            gt_rows_loaded - gt_rows_ignored
        )

        matched_tracks = as_int(
            summary,
            "matched_ground_truth_tracks",
        )
        id_switches = as_int(
            summary,
            "total_id_switches",
        )

        sequence_results.append(
            {
                "model": MODEL_NAME,
                "benchmark_category": metadata[
                    "benchmark_category"
                ],
                "sequence_name": sequence,
                "weather": metadata["weather"],
                "scene": metadata["scene"],
                "timeofday": metadata["timeofday"],
                "frames_evaluated": as_int(
                    summary,
                    "frames_evaluated",
                ),
                "ground_truth_boxes_evaluated": (
                    gt_boxes_evaluated
                ),
                "true_positives": as_int(
                    summary,
                    "true_positives",
                ),
                "false_positives": as_int(
                    summary,
                    "false_positives",
                ),
                "false_negatives": as_int(
                    summary,
                    "false_negatives",
                ),
                "precision": as_float(
                    summary,
                    "precision",
                ),
                "recall": as_float(
                    summary,
                    "recall",
                ),
                "f1": as_float(
                    summary,
                    "f1",
                ),
                "mean_matched_iou": as_float(
                    summary,
                    "mean_matched_iou",
                ),
                "ground_truth_tracks": as_int(
                    summary,
                    "ground_truth_tracks",
                ),
                "matched_ground_truth_tracks": (
                    matched_tracks
                ),
                "total_id_switches": id_switches,
                "id_switches_per_matched_track": (
                    safe_divide(
                        id_switches,
                        matched_tracks,
                    )
                ),
                "id_switches_per_1000_gt_boxes": (
                    safe_divide(
                        id_switches,
                        gt_boxes_evaluated,
                    )
                    * 1000
                ),
                "mean_track_coverage": as_float(
                    summary,
                    "mean_track_coverage",
                ),
                "mean_track_consistency": as_float(
                    summary,
                    "mean_track_consistency",
                ),
            }
        )

    if missing:
        raise RuntimeError(
            "Missing evaluation summaries for: "
            + ", ".join(missing)
        )

    write_rows(
        SEQUENCE_OUTPUT,
        sequence_results,
    )

    grouped = defaultdict(list)

    for row in sequence_results:
        grouped[row["benchmark_category"]].append(row)

    category_results = [
        aggregate(rows, category)
        for category, rows in sorted(grouped.items())
    ]

    write_rows(
        CATEGORY_OUTPUT,
        category_results,
    )

    overall_result = aggregate(
        sequence_results,
        "all_sequences",
    )
    overall_result = {
        "model": MODEL_NAME,
        **overall_result,
    }

    write_rows(
        OVERALL_OUTPUT,
        [overall_result],
    )

    weakest = min(
        sequence_results,
        key=lambda row: row["recall"],
    )
    strongest = max(
        sequence_results,
        key=lambda row: row["recall"],
    )

    print("Benchmark summary complete")
    print("=" * 72)
    print(f"Model: {MODEL_NAME}")
    print(f"Sequences: {len(sequence_results)}")
    print(
        f"Overall precision: "
        f"{overall_result['precision']:.4f}"
    )
    print(
        f"Overall recall: "
        f"{overall_result['recall']:.4f}"
    )
    print(
        f"Overall F1: "
        f"{overall_result['f1']:.4f}"
    )
    print(
        f"Weighted mean IoU: "
        f"{overall_result['mean_matched_iou_weighted']:.4f}"
    )
    print(
        f"ID switches per matched track: "
        f"{overall_result['id_switches_per_matched_track']:.4f}"
    )
    print(
        f"ID switches per 1,000 GT boxes: "
        f"{overall_result['id_switches_per_1000_gt_boxes']:.2f}"
    )

    print("\nWeakest recall:")
    print(
        f"  {weakest['sequence_name']} "
        f"({weakest['recall']:.4f})"
    )

    print("\nStrongest recall:")
    print(
        f"  {strongest['sequence_name']} "
        f"({strongest['recall']:.4f})"
    )

    print("\nWrote:")
    print(SEQUENCE_OUTPUT)
    print(CATEGORY_OUTPUT)
    print(OVERALL_OUTPUT)


if __name__ == "__main__":
    main()
