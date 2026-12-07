import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path


MODELS = {
    "YOLOv8m": Path("results/benchmark/raw_runs/yolov8m"),
    "YOLO11m": Path("results/benchmark/raw_runs/yolo11m"),
    "RT-DETR-L": Path("results/benchmark/raw_runs/rtdetr_l"),
}

GROUND_TRUTH_ROOT = Path("results/benchmark/ground_truth")
EVALUATOR = Path("src/evaluate_mot_tracking.py")
OUTPUT_ROOT = Path("results/benchmark")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate saved raw detections across confidence thresholds."
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[
            0.15,
            0.20,
            0.25,
            0.30,
            0.40,
            0.50,
            0.60,
            0.70,
            0.80,
        ],
    )
    return parser.parse_args()


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_single_summary(path):
    rows = read_csv(path)

    if len(rows) != 1:
        raise ValueError(f"Expected one summary row in {path}")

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


def evaluate_filtered_predictions(
    prediction_path,
    ground_truth_path,
    threshold,
    temporary_root,
):
    prediction_rows = read_csv(prediction_path)

    filtered_rows = [
        row
        for row in prediction_rows
        if float(row["confidence"]) >= threshold
    ]

    if not prediction_rows:
        raise ValueError(
            f"Prediction file has no rows: {prediction_path}"
        )

    filtered_path = (
        temporary_root
        / f"predictions_{threshold:.2f}.csv"
    )

    write_csv(
        filtered_path,
        filtered_rows,
        prediction_rows[0].keys(),
    )

    evaluation_dir = (
        temporary_root
        / f"evaluation_{threshold:.2f}"
    )

    command = [
        sys.executable,
        str(EVALUATOR),
        "--ground-truth",
        str(ground_truth_path),
        "--predictions",
        str(filtered_path),
        "--output-dir",
        str(evaluation_dir),
        "--iou-threshold",
        "0.50",
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError(
            f"Evaluation failed for {prediction_path} "
            f"at threshold {threshold}"
        )

    summary = read_single_summary(
        evaluation_dir / "tracking_eval_summary.csv"
    )

    return {
        "predictions": len(filtered_rows),
        "true_positives": int(
            float(summary["true_positives"])
        ),
        "false_positives": int(
            float(summary["false_positives"])
        ),
        "false_negatives": int(
            float(summary["false_negatives"])
        ),
        "precision": float(summary["precision"]),
        "recall": float(summary["recall"]),
        "f1": float(summary["f1"]),
        "mean_matched_iou": float(
            summary["mean_matched_iou"]
        ),
    }


def main():
    args = parse_args()

    thresholds = sorted(set(args.thresholds))

    for threshold in thresholds:
        if threshold < 0.15:
            raise ValueError(
                "Thresholds below 0.15 cannot be tested because "
                "the saved inference outputs already discarded them."
            )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    by_sequence_rows = []
    overall_rows = []

    for model_name, prediction_root in MODELS.items():
        sequence_ids = sorted(
            path.parent.name
            for path in prediction_root.glob(
                "*/raw_yolo_predictions.csv"
            )
        )

        if len(sequence_ids) != 12:
            raise ValueError(
                f"{model_name}: expected 12 sequences, "
                f"found {len(sequence_ids)}"
            )

        for threshold in thresholds:
            print(
                f"{model_name}: threshold {threshold:.2f}"
            )

            total_predictions = 0
            total_tp = 0
            total_fp = 0
            total_fn = 0
            weighted_iou_sum = 0.0

            for sequence_id in sequence_ids:
                prediction_path = (
                    prediction_root
                    / sequence_id
                    / "raw_yolo_predictions.csv"
                )

                ground_truth_path = (
                    GROUND_TRUTH_ROOT
                    / sequence_id
                    / "ground_truth_tracks.csv"
                )

                with tempfile.TemporaryDirectory() as temp_dir:
                    metrics = evaluate_filtered_predictions(
                        prediction_path=prediction_path,
                        ground_truth_path=ground_truth_path,
                        threshold=threshold,
                        temporary_root=Path(temp_dir),
                    )

                by_sequence_rows.append(
                    {
                        "model": model_name,
                        "threshold": threshold,
                        "sequence_id": sequence_id,
                        **metrics,
                    }
                )

                total_predictions += metrics["predictions"]
                total_tp += metrics["true_positives"]
                total_fp += metrics["false_positives"]
                total_fn += metrics["false_negatives"]
                weighted_iou_sum += (
                    metrics["mean_matched_iou"]
                    * metrics["true_positives"]
                )

            precision, recall, f1 = calculate_metrics(
                total_tp,
                total_fp,
                total_fn,
            )

            overall_rows.append(
                {
                    "model": model_name,
                    "threshold": threshold,
                    "sequences": len(sequence_ids),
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

    best_rows = []

    for model_name in MODELS:
        model_rows = [
            row
            for row in overall_rows
            if row["model"] == model_name
        ]

        best_rows.append(
            max(
                model_rows,
                key=lambda row: row["f1"],
            )
        )

    by_sequence_path = (
        OUTPUT_ROOT
        / "raw_detector_threshold_sweep_by_sequence.csv"
    )

    overall_path = (
        OUTPUT_ROOT
        / "raw_detector_threshold_sweep_overall.csv"
    )

    best_path = (
        OUTPUT_ROOT
        / "raw_detector_best_thresholds.csv"
    )

    by_sequence_fields = [
        "model",
        "threshold",
        "sequence_id",
        "predictions",
        "true_positives",
        "false_positives",
        "false_negatives",
        "precision",
        "recall",
        "f1",
        "mean_matched_iou",
    ]

    overall_fields = [
        "model",
        "threshold",
        "sequences",
        "predictions",
        "true_positives",
        "false_positives",
        "false_negatives",
        "precision",
        "recall",
        "f1",
        "mean_matched_iou",
    ]

    write_csv(
        by_sequence_path,
        by_sequence_rows,
        by_sequence_fields,
    )

    write_csv(
        overall_path,
        overall_rows,
        overall_fields,
    )

    write_csv(
        best_path,
        best_rows,
        overall_fields,
    )

    print("\nBest measured threshold by aggregate F1")
    print("=" * 72)

    for row in sorted(
        best_rows,
        key=lambda item: item["f1"],
        reverse=True,
    ):
        print(
            f"{row['model']:10} "
            f"threshold={row['threshold']:.2f}  "
            f"P={row['precision']:.4f}  "
            f"R={row['recall']:.4f}  "
            f"F1={row['f1']:.4f}  "
            f"IoU={row['mean_matched_iou']:.4f}"
        )

    print("\nWrote:")
    print(by_sequence_path)
    print(overall_path)
    print(best_path)


if __name__ == "__main__":
    main()
