import csv
import subprocess
import sys
import tempfile
from pathlib import Path


MODELS = {
    "YOLOv8m": Path(
        "results/benchmark/raw_runs/yolov8m"
    ),
    "YOLO11m": Path(
        "results/benchmark/raw_runs/yolo11m"
    ),
    "RT-DETR-L": Path(
        "results/benchmark/raw_runs/rtdetr_l"
    ),
}

GROUND_TRUTH_ROOT = Path(
    "results/benchmark/ground_truth"
)

BEST_THRESHOLDS_PATH = Path(
    "results/benchmark/raw_detector_best_thresholds.csv"
)

EVALUATOR = Path(
    "src/evaluate_mot_tracking.py"
)

OUTPUT_BY_SEQUENCE = Path(
    "results/benchmark/"
    "detector_class_analysis_by_sequence.csv"
)

OUTPUT_OVERALL = Path(
    "results/benchmark/"
    "detector_class_analysis_overall.csv"
)

OUTPUT_DETECTOR_ONLY = Path(
    "results/benchmark/"
    "detector_only_class_predictions.csv"
)

TARGET_CLASSES = [
    "car",
    "pedestrian",
    "truck",
    "bus",
    "bicycle",
    "motorcycle",
]

# This mapping is used only when comparing a detector class
# name with a BDD100K ground-truth class name.
#
# Predictions sent into evaluate_mot_tracking.py must remain
# named "person" because the evaluator already performs:
#
# person -> pedestrian
PREDICTION_TO_GT_CLASS = {
    "person": "pedestrian",
}


def read_csv(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fieldnames):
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
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def read_summary(path):
    rows = read_csv(path)

    if len(rows) != 1:
        raise ValueError(
            f"Expected one summary row in {path}"
        )

    return rows[0]


def safe_divide(numerator, denominator):
    if denominator == 0:
        return 0.0

    return numerator / denominator


def calculate_metrics(tp, fp, fn):
    precision = safe_divide(
        tp,
        tp + fp,
    )

    recall = safe_divide(
        tp,
        tp + fn,
    )

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall,
    )

    return precision, recall, f1


def filter_prediction_rows(rows, threshold):
    """
    Keep predictions at or above the selected confidence
    threshold.

    Class names remain in their original detector form.

    In particular, "person" must remain "person" because
    evaluate_mot_tracking.py already maps it to
    BDD100K's "pedestrian" class.
    """

    output = []

    for row in rows:
        confidence = float(row["confidence"])

        if confidence < threshold:
            continue

        normalized = dict(row)

        normalized["class_name"] = (
            normalized["class_name"]
            .strip()
            .lower()
        )

        output.append(normalized)

    return output


def evaluate_class(
    gt_rows,
    prediction_rows,
    gt_fieldnames,
    prediction_fieldnames,
):
    """
    Evaluate one class for one sequence using the existing
    MOT evaluator.
    """

    if not gt_rows and not prediction_rows:
        return {
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": 0,
            "mean_matched_iou": 0.0,
        }

    if not gt_rows:
        return {
            "true_positives": 0,
            "false_positives": len(prediction_rows),
            "false_negatives": 0,
            "mean_matched_iou": 0.0,
        }

    if not prediction_rows:
        return {
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": len(gt_rows),
            "mean_matched_iou": 0.0,
        }

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)

        gt_path = (
            temp_root / "ground_truth.csv"
        )

        prediction_path = (
            temp_root / "predictions.csv"
        )

        evaluation_dir = (
            temp_root / "evaluation"
        )

        write_csv(
            gt_path,
            gt_rows,
            gt_fieldnames,
        )

        write_csv(
            prediction_path,
            prediction_rows,
            prediction_fieldnames,
        )

        command = [
            sys.executable,
            str(EVALUATOR),
            "--ground-truth",
            str(gt_path),
            "--predictions",
            str(prediction_path),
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
                "Class evaluation failed."
            )

        summary_path = (
            evaluation_dir
            / "tracking_eval_summary.csv"
        )

        summary = read_summary(
            summary_path
        )

        return {
            "true_positives": int(
                float(
                    summary["true_positives"]
                )
            ),
            "false_positives": int(
                float(
                    summary["false_positives"]
                )
            ),
            "false_negatives": int(
                float(
                    summary["false_negatives"]
                )
            ),
            "mean_matched_iou": float(
                summary["mean_matched_iou"]
            ),
        }


def get_prediction_class_name(
    ground_truth_class_name,
):
    """
    Convert a BDD100K ground-truth class name into the
    corresponding raw detector class name.

    The evaluator will perform its own final mapping.
    """

    if ground_truth_class_name == "pedestrian":
        return "person"

    return ground_truth_class_name


def main():
    best_threshold_rows = read_csv(
        BEST_THRESHOLDS_PATH
    )

    best_thresholds = {
        row["model"]: float(
            row["threshold"]
        )
        for row in best_threshold_rows
    }

    sequence_ids = sorted(
        path.parent.name
        for path in GROUND_TRUTH_ROOT.glob(
            "*/ground_truth_tracks.csv"
        )
    )

    if len(sequence_ids) != 12:
        print(
            "Warning: expected 12 benchmark "
            f"sequences, found {len(sequence_ids)}."
        )

    by_sequence_rows = []

    detector_only_counts = {
        model_name: {}
        for model_name in MODELS
    }

    for model_name, prediction_root in MODELS.items():
        if model_name not in best_thresholds:
            raise KeyError(
                "Missing best threshold for "
                f"{model_name}"
            )

        threshold = best_thresholds[
            model_name
        ]

        print(
            f"{model_name}: "
            f"tuned threshold {threshold:.2f}"
        )

        for sequence_id in sequence_ids:
            gt_path = (
                GROUND_TRUTH_ROOT
                / sequence_id
                / "ground_truth_tracks.csv"
            )

            prediction_path = (
                prediction_root
                / sequence_id
                / "raw_yolo_predictions.csv"
            )

            if not prediction_path.exists():
                raise FileNotFoundError(
                    "Prediction file missing: "
                    f"{prediction_path}"
                )

            gt_rows_all = read_csv(
                gt_path
            )

            prediction_rows_original = read_csv(
                prediction_path
            )

            if not gt_rows_all:
                raise ValueError(
                    "Ground-truth file has no rows: "
                    f"{gt_path}"
                )

            if not prediction_rows_original:
                raise ValueError(
                    "Prediction file has no rows: "
                    f"{prediction_path}"
                )

            gt_fieldnames = list(
                gt_rows_all[0].keys()
            )

            prediction_fieldnames = list(
                prediction_rows_original[0].keys()
            )

            prediction_rows_all = (
                filter_prediction_rows(
                    prediction_rows_original,
                    threshold,
                )
            )

            ground_truth_classes = {
                row["category_name"]
                .strip()
                .lower()
                for row in gt_rows_all
                if (
                    row["category_name"]
                    .strip()
                    .lower()
                    != "rider"
                )
            }

            # Count predictions belonging to a class that
            # has no ground-truth examples in this sequence.
            for row in prediction_rows_all:
                detector_class_name = (
                    row["class_name"]
                )

                mapped_gt_class_name = (
                    PREDICTION_TO_GT_CLASS.get(
                        detector_class_name,
                        detector_class_name,
                    )
                )

                if (
                    mapped_gt_class_name
                    not in ground_truth_classes
                ):
                    current_count = (
                        detector_only_counts[
                            model_name
                        ].get(
                            detector_class_name,
                            0,
                        )
                    )

                    detector_only_counts[
                        model_name
                    ][detector_class_name] = (
                        current_count + 1
                    )

            for class_name in TARGET_CLASSES:
                gt_rows = [
                    row
                    for row in gt_rows_all
                    if (
                        row["category_name"]
                        .strip()
                        .lower()
                        == class_name
                    )
                ]

                prediction_class_name = (
                    get_prediction_class_name(
                        class_name
                    )
                )

                prediction_rows = [
                    row
                    for row in prediction_rows_all
                    if (
                        row["class_name"]
                        == prediction_class_name
                    )
                ]

                metrics = evaluate_class(
                    gt_rows,
                    prediction_rows,
                    gt_fieldnames,
                    prediction_fieldnames,
                )

                precision, recall, f1 = (
                    calculate_metrics(
                        metrics[
                            "true_positives"
                        ],
                        metrics[
                            "false_positives"
                        ],
                        metrics[
                            "false_negatives"
                        ],
                    )
                )

                by_sequence_rows.append(
                    {
                        "model": model_name,
                        "threshold": threshold,
                        "sequence_id": sequence_id,
                        "class_name": class_name,
                        "ground_truth_objects": (
                            len(gt_rows)
                        ),
                        "predictions": (
                            len(prediction_rows)
                        ),
                        "true_positives": metrics[
                            "true_positives"
                        ],
                        "false_positives": metrics[
                            "false_positives"
                        ],
                        "false_negatives": metrics[
                            "false_negatives"
                        ],
                        "precision": precision,
                        "recall": recall,
                        "f1": f1,
                        "mean_matched_iou": metrics[
                            "mean_matched_iou"
                        ],
                    }
                )

    overall_rows = []

    for model_name in MODELS:
        threshold = best_thresholds[
            model_name
        ]

        for class_name in TARGET_CLASSES:
            rows = [
                row
                for row in by_sequence_rows
                if (
                    row["model"] == model_name
                    and row["class_name"]
                    == class_name
                )
            ]

            ground_truth_total = sum(
                row["ground_truth_objects"]
                for row in rows
            )

            prediction_total = sum(
                row["predictions"]
                for row in rows
            )

            true_positives = sum(
                row["true_positives"]
                for row in rows
            )

            false_positives = sum(
                row["false_positives"]
                for row in rows
            )

            false_negatives = sum(
                row["false_negatives"]
                for row in rows
            )

            precision, recall, f1 = (
                calculate_metrics(
                    true_positives,
                    false_positives,
                    false_negatives,
                )
            )

            weighted_iou_sum = sum(
                (
                    row["mean_matched_iou"]
                    * row["true_positives"]
                )
                for row in rows
            )

            mean_matched_iou = safe_divide(
                weighted_iou_sum,
                true_positives,
            )

            overall_rows.append(
                {
                    "model": model_name,
                    "threshold": threshold,
                    "class_name": class_name,
                    "ground_truth_objects": (
                        ground_truth_total
                    ),
                    "predictions": (
                        prediction_total
                    ),
                    "true_positives": (
                        true_positives
                    ),
                    "false_positives": (
                        false_positives
                    ),
                    "false_negatives": (
                        false_negatives
                    ),
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "mean_matched_iou": (
                        mean_matched_iou
                    ),
                    "f1_winner": 0,
                }
            )

    for class_name in TARGET_CLASSES:
        class_rows = [
            row
            for row in overall_rows
            if row["class_name"]
            == class_name
        ]

        best_f1 = max(
            row["f1"]
            for row in class_rows
        )

        for row in class_rows:
            row["f1_winner"] = int(
                abs(
                    row["f1"] - best_f1
                )
                < 1e-12
            )

    overall_rows.sort(
        key=lambda row: (
            TARGET_CLASSES.index(
                row["class_name"]
            ),
            -row["f1"],
        )
    )

    detector_only_rows = []

    for model_name, counts in (
        detector_only_counts.items()
    ):
        for class_name, count in sorted(
            counts.items()
        ):
            detector_only_rows.append(
                {
                    "model": model_name,
                    "threshold": (
                        best_thresholds[
                            model_name
                        ]
                    ),
                    "class_name": class_name,
                    "predictions": count,
                }
            )

    by_sequence_fields = [
        "model",
        "threshold",
        "sequence_id",
        "class_name",
        "ground_truth_objects",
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
        "class_name",
        "ground_truth_objects",
        "predictions",
        "true_positives",
        "false_positives",
        "false_negatives",
        "precision",
        "recall",
        "f1",
        "mean_matched_iou",
        "f1_winner",
    ]

    write_csv(
        OUTPUT_BY_SEQUENCE,
        by_sequence_rows,
        by_sequence_fields,
    )

    write_csv(
        OUTPUT_OVERALL,
        overall_rows,
        overall_fields,
    )

    write_csv(
        OUTPUT_DETECTOR_ONLY,
        detector_only_rows,
        [
            "model",
            "threshold",
            "class_name",
            "predictions",
        ],
    )

    print(
        "\nClass-level detector analysis"
    )

    print("=" * 78)

    for class_name in TARGET_CLASSES:
        class_rows = [
            row
            for row in overall_rows
            if (
                row["class_name"]
                == class_name
            )
        ]

        ground_truth_count = (
            class_rows[0][
                "ground_truth_objects"
            ]
        )

        print(
            f"\n{class_name} "
            f"({ground_truth_count} "
            "ground-truth objects)"
        )

        for row in class_rows:
            winner = (
                "  <-- best F1"
                if row["f1_winner"]
                else ""
            )

            print(
                f"  {row['model']:10} "
                f"P={row['precision']:.4f}  "
                f"R={row['recall']:.4f}  "
                f"F1={row['f1']:.4f}  "
                f"IoU="
                f"{row['mean_matched_iou']:.4f}"
                f"{winner}"
            )

    print("\nWrote:")
    print(OUTPUT_BY_SEQUENCE)
    print(OUTPUT_OVERALL)
    print(OUTPUT_DETECTOR_ONLY)


if __name__ == "__main__":
    main()