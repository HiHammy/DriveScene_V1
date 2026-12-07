import csv
from pathlib import Path


MODELS = {
    "YOLOv8m": Path("results/benchmark/raw_evaluations/yolov8m"),
    "YOLO11m": Path("results/benchmark/raw_evaluations/yolo11m"),
    "RT-DETR-L": Path("results/benchmark/raw_evaluations/rtdetr_l"),
}

OUTPUT_DIR = Path("results/benchmark")


def read_summary(path):
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 1:
        raise ValueError(f"Expected one row in {path}")

    return rows[0]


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
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sequence_sets = []

    for root in MODELS.values():
        sequences = {
            path.parent.name
            for path in root.glob("*/tracking_eval_summary.csv")
        }
        sequence_sets.append(sequences)

    common_sequences = sorted(
        set.intersection(*sequence_sets)
    )

    if len(common_sequences) != 12:
        print(
            f"Warning: expected 12 common sequences, "
            f"found {len(common_sequences)}"
        )

    by_sequence_rows = []
    overall_rows = []

    for model_name, root in MODELS.items():
        total_frames = 0
        total_predictions = 0
        total_tp = 0
        total_fp = 0
        total_fn = 0
        weighted_iou_sum = 0.0

        for sequence_id in common_sequences:
            summary_path = (
                root
                / sequence_id
                / "tracking_eval_summary.csv"
            )

            row = read_summary(summary_path)

            frames = int(float(row["frames_evaluated"]))
            predictions = int(
                float(
                    row[
                        "prediction_rows_loaded_before_mapping"
                    ]
                )
            )
            tp = int(float(row["true_positives"]))
            fp = int(float(row["false_positives"]))
            fn = int(float(row["false_negatives"]))
            precision = float(row["precision"])
            recall = float(row["recall"])
            f1 = float(row["f1"])
            mean_iou = float(row["mean_matched_iou"])

            by_sequence_rows.append(
                {
                    "sequence_id": sequence_id,
                    "model": model_name,
                    "frames": frames,
                    "predictions": predictions,
                    "true_positives": tp,
                    "false_positives": fp,
                    "false_negatives": fn,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "mean_matched_iou": mean_iou,
                }
            )

            total_frames += frames
            total_predictions += predictions
            total_tp += tp
            total_fp += fp
            total_fn += fn
            weighted_iou_sum += mean_iou * tp

        precision, recall, f1 = calculate_metrics(
            total_tp,
            total_fp,
            total_fn,
        )

        overall_rows.append(
            {
                "model": model_name,
                "sequences": len(common_sequences),
                "frames": total_frames,
                "predictions": total_predictions,
                "true_positives": total_tp,
                "false_positives": total_fp,
                "false_negatives": total_fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "mean_matched_iou": safe_divide(
                    weighted_iou_sum,
                    total_tp,
                ),
            }
        )

    winners = {}

    for sequence_id in common_sequences:
        sequence_rows = [
            row
            for row in by_sequence_rows
            if row["sequence_id"] == sequence_id
        ]

        winners[sequence_id] = max(
            sequence_rows,
            key=lambda row: row["f1"],
        )["model"]

    for row in by_sequence_rows:
        row["f1_winner"] = int(
            row["model"] == winners[row["sequence_id"]]
        )

    by_sequence_path = (
        OUTPUT_DIR
        / "raw_detector_comparison_by_sequence.csv"
    )

    overall_path = (
        OUTPUT_DIR
        / "raw_detector_comparison_overall.csv"
    )

    write_csv(
        by_sequence_path,
        by_sequence_rows,
        [
            "sequence_id",
            "model",
            "frames",
            "predictions",
            "true_positives",
            "false_positives",
            "false_negatives",
            "precision",
            "recall",
            "f1",
            "mean_matched_iou",
            "f1_winner",
        ],
    )

    write_csv(
        overall_path,
        overall_rows,
        [
            "model",
            "sequences",
            "frames",
            "predictions",
            "true_positives",
            "false_positives",
            "false_negatives",
            "precision",
            "recall",
            "f1",
            "mean_matched_iou",
        ],
    )

    print("Raw detector comparison")
    print("=" * 78)

    for row in sorted(
        overall_rows,
        key=lambda item: item["f1"],
        reverse=True,
    ):
        print(
            f"{row['model']:10} "
            f"P={row['precision']:.4f}  "
            f"R={row['recall']:.4f}  "
            f"F1={row['f1']:.4f}  "
            f"IoU={row['mean_matched_iou']:.4f}  "
            f"Predictions={row['predictions']}"
        )

    print("\nPer-sequence F1 wins:")

    for model_name in MODELS:
        wins = sum(
            winner == model_name
            for winner in winners.values()
        )
        print(f"  {model_name}: {wins}")

    print("\nWrote:")
    print(by_sequence_path)
    print(overall_path)


if __name__ == "__main__":
    main()
