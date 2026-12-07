import argparse
import csv
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare raw YOLO detection results with YOLO + ByteTrack results."
    )
    parser.add_argument(
        "--raw-root",
        default="results/benchmark/raw_evaluations/yolov8m",
    )
    parser.add_argument(
        "--tracked-root",
        default="results/benchmark/evaluations/yolov8m",
    )
    parser.add_argument(
        "--output-dir",
        default="results/benchmark",
    )
    return parser.parse_args()


def read_summary(path):
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 1:
        raise ValueError(f"Expected exactly one summary row in {path}")

    return rows[0]


def as_int(row, field):
    return int(float(row[field]))


def as_float(row, field):
    return float(row[field])


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def calculate_metrics(tp, fp, fn):
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(
        2 * precision * recall,
        precision + recall,
    )
    return precision, recall, f1


def write_csv(path, rows, fieldnames):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    raw_root = Path(args.raw_root)
    tracked_root = Path(args.tracked_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_summary_files = sorted(
        raw_root.glob("*/tracking_eval_summary.csv")
    )

    if not raw_summary_files:
        raise FileNotFoundError(
            f"No raw summary files found under {raw_root}"
        )

    comparison_rows = []

    aggregate = {
        "raw_yolo": {
            "frames": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "iou_sum": 0.0,
            "prediction_rows": 0,
        },
        "yolo_bytetrack": {
            "frames": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "iou_sum": 0.0,
            "prediction_rows": 0,
        },
    }

    for raw_summary_path in raw_summary_files:
        sequence_id = raw_summary_path.parent.name

        tracked_summary_path = (
            tracked_root
            / sequence_id
            / "tracking_eval_summary.csv"
        )

        if not tracked_summary_path.exists():
            print(
                f"Warning: tracked summary missing for {sequence_id}; skipping."
            )
            continue

        raw = read_summary(raw_summary_path)
        tracked = read_summary(tracked_summary_path)

        raw_tp = as_int(raw, "true_positives")
        raw_fp = as_int(raw, "false_positives")
        raw_fn = as_int(raw, "false_negatives")

        tracked_tp = as_int(tracked, "true_positives")
        tracked_fp = as_int(tracked, "false_positives")
        tracked_fn = as_int(tracked, "false_negatives")

        raw_precision = as_float(raw, "precision")
        raw_recall = as_float(raw, "recall")
        raw_f1 = as_float(raw, "f1")
        raw_iou = as_float(raw, "mean_matched_iou")

        tracked_precision = as_float(tracked, "precision")
        tracked_recall = as_float(tracked, "recall")
        tracked_f1 = as_float(tracked, "f1")
        tracked_iou = as_float(tracked, "mean_matched_iou")

        comparison_rows.append(
            {
                "sequence_id": sequence_id,
                "raw_tp": raw_tp,
                "tracked_tp": tracked_tp,
                "true_positives_removed": raw_tp - tracked_tp,
                "tp_survival_rate": safe_divide(
                    tracked_tp,
                    raw_tp,
                ),
                "raw_fp": raw_fp,
                "tracked_fp": tracked_fp,
                "false_positives_removed": raw_fp - tracked_fp,
                "raw_fn": raw_fn,
                "tracked_fn": tracked_fn,
                "raw_precision": raw_precision,
                "tracked_precision": tracked_precision,
                "precision_change": tracked_precision - raw_precision,
                "raw_recall": raw_recall,
                "tracked_recall": tracked_recall,
                "recall_change": tracked_recall - raw_recall,
                "raw_f1": raw_f1,
                "tracked_f1": tracked_f1,
                "f1_change": tracked_f1 - raw_f1,
                "raw_mean_matched_iou": raw_iou,
                "tracked_mean_matched_iou": tracked_iou,
                "mean_iou_change": tracked_iou - raw_iou,
            }
        )

        for name, row, tp, fp, fn, mean_iou in [
            (
                "raw_yolo",
                raw,
                raw_tp,
                raw_fp,
                raw_fn,
                raw_iou,
            ),
            (
                "yolo_bytetrack",
                tracked,
                tracked_tp,
                tracked_fp,
                tracked_fn,
                tracked_iou,
            ),
        ]:
            aggregate[name]["frames"] += as_int(
                row,
                "frames_evaluated",
            )
            aggregate[name]["tp"] += tp
            aggregate[name]["fp"] += fp
            aggregate[name]["fn"] += fn
            aggregate[name]["iou_sum"] += mean_iou * tp
            aggregate[name]["prediction_rows"] += as_int(
                row,
                "prediction_rows_loaded_before_mapping",
            )

    by_sequence_path = (
        output_dir / "raw_vs_tracked_by_sequence.csv"
    )

    write_csv(
        by_sequence_path,
        comparison_rows,
        [
            "sequence_id",
            "raw_tp",
            "tracked_tp",
            "true_positives_removed",
            "tp_survival_rate",
            "raw_fp",
            "tracked_fp",
            "false_positives_removed",
            "raw_fn",
            "tracked_fn",
            "raw_precision",
            "tracked_precision",
            "precision_change",
            "raw_recall",
            "tracked_recall",
            "recall_change",
            "raw_f1",
            "tracked_f1",
            "f1_change",
            "raw_mean_matched_iou",
            "tracked_mean_matched_iou",
            "mean_iou_change",
        ],
    )

    overall_rows = []

    for pipeline in ["raw_yolo", "yolo_bytetrack"]:
        values = aggregate[pipeline]

        precision, recall, f1 = calculate_metrics(
            values["tp"],
            values["fp"],
            values["fn"],
        )

        overall_rows.append(
            {
                "pipeline": pipeline,
                "sequences": len(comparison_rows),
                "frames_evaluated": values["frames"],
                "prediction_rows": values["prediction_rows"],
                "true_positives": values["tp"],
                "false_positives": values["fp"],
                "false_negatives": values["fn"],
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "mean_matched_iou": safe_divide(
                    values["iou_sum"],
                    values["tp"],
                ),
            }
        )

    overall_path = (
        output_dir / "raw_vs_tracked_overall.csv"
    )

    write_csv(
        overall_path,
        overall_rows,
        [
            "pipeline",
            "sequences",
            "frames_evaluated",
            "prediction_rows",
            "true_positives",
            "false_positives",
            "false_negatives",
            "precision",
            "recall",
            "f1",
            "mean_matched_iou",
        ],
    )

    print("Raw YOLO vs YOLO + ByteTrack comparison")
    print("=" * 72)

    for row in overall_rows:
        print(f"\nPipeline: {row['pipeline']}")
        print(f"  Sequences: {row['sequences']}")
        print(f"  Frames: {row['frames_evaluated']}")
        print(f"  Predictions: {row['prediction_rows']}")
        print(f"  TP: {row['true_positives']}")
        print(f"  FP: {row['false_positives']}")
        print(f"  FN: {row['false_negatives']}")
        print(f"  Precision: {row['precision']:.4f}")
        print(f"  Recall: {row['recall']:.4f}")
        print(f"  F1: {row['f1']:.4f}")
        print(
            f"  Mean matched IoU: "
            f"{row['mean_matched_iou']:.4f}"
        )

    raw_values = aggregate["raw_yolo"]
    tracked_values = aggregate["yolo_bytetrack"]

    print("\nByteTrack filtering effect")
    print("-" * 72)
    print(
        "  Correct detections removed: "
        f"{raw_values['tp'] - tracked_values['tp']}"
    )
    print(
        "  False detections removed: "
        f"{raw_values['fp'] - tracked_values['fp']}"
    )
    print(
        "  Overall TP survival rate: "
        f"{safe_divide(tracked_values['tp'], raw_values['tp']):.4f}"
    )

    print("\nWrote:")
    print(by_sequence_path)
    print(overall_path)


if __name__ == "__main__":
    main()
