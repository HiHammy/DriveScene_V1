import csv
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path


MODELS = {
    "YOLOv8m": Path("results/benchmark/raw_runs/yolov8m"),
    "YOLO11m": Path("results/benchmark/raw_runs/yolo11m"),
    "RT-DETR-L": Path("results/benchmark/raw_runs/rtdetr_l"),
}

GROUND_TRUTH_ROOT = Path("results/benchmark/ground_truth")

BEST_THRESHOLDS_PATH = Path(
    "results/benchmark/raw_detector_best_thresholds.csv"
)

EVALUATOR = Path("src/evaluate_mot_tracking.py")

OUTPUT_BY_SEQUENCE = Path(
    "results/benchmark/detector_size_analysis_by_sequence.csv"
)

OUTPUT_OVERALL = Path(
    "results/benchmark/detector_size_analysis_overall.csv"
)

SIZE_ORDER = [
    "small",
    "medium",
    "large",
]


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


def object_size(width, height):
    area = width * height

    if area < 32 * 32:
        return "small"

    if area < 96 * 96:
        return "medium"

    return "large"


def filter_predictions(rows, threshold):
    return [
        row
        for row in rows
        if float(row["confidence"]) >= threshold
    ]


def evaluate_sequence(
    ground_truth_path,
    prediction_path,
    threshold,
):
    gt_rows = read_csv(ground_truth_path)
    prediction_rows = read_csv(prediction_path)

    if not prediction_rows:
        raise ValueError(
            f"No predictions in {prediction_path}"
        )

    filtered_predictions = filter_predictions(
        prediction_rows,
        threshold,
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)

        filtered_path = (
            temp_root / "filtered_predictions.csv"
        )

        evaluation_dir = (
            temp_root / "evaluation"
        )

        write_csv(
            filtered_path,
            filtered_predictions,
            prediction_rows[0].keys(),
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
                f"Evaluation failed for {prediction_path}"
            )

        match_rows = read_csv(
            evaluation_dir
            / "tracking_eval_matches.csv"
        )

    matched_by_key = {}

    for row in match_rows:
        key = (
            int(row["frame_position"]),
            int(row["gt_track_id"]),
            row["class_name"].strip().lower(),
        )

        matched_by_key[key] = float(row["iou"])

    counts = {
        size: {
            "ground_truth_objects": 0,
            "matched_objects": 0,
            "false_negatives": 0,
            "iou_sum": 0.0,
        }
        for size in SIZE_ORDER
    }

    for row in gt_rows:
        class_name = (
            row["category_name"]
            .strip()
            .lower()
        )

        if class_name == "rider":
            continue

        width = float(row["width"])
        height = float(row["height"])

        size = object_size(
            width,
            height,
        )

        key = (
            int(row["frame_position"]),
            int(row["gt_track_id"]),
            class_name,
        )

        counts[size]["ground_truth_objects"] += 1

        if key in matched_by_key:
            counts[size]["matched_objects"] += 1
            counts[size]["iou_sum"] += (
                matched_by_key[key]
            )
        else:
            counts[size]["false_negatives"] += 1

    return counts


def safe_divide(numerator, denominator):
    if denominator == 0:
        return 0.0

    return numerator / denominator


def main():
    best_threshold_rows = read_csv(
        BEST_THRESHOLDS_PATH
    )

    best_thresholds = {
        row["model"]: float(row["threshold"])
        for row in best_threshold_rows
    }

    sequence_ids = sorted(
        path.parent.name
        for path in GROUND_TRUTH_ROOT.glob(
            "*/ground_truth_tracks.csv"
        )
    )

    by_sequence_rows = []

    for model_name, prediction_root in MODELS.items():
        threshold = best_thresholds[model_name]

        print(
            f"{model_name}: "
            f"tuned threshold {threshold:.2f}"
        )

        for sequence_id in sequence_ids:
            ground_truth_path = (
                GROUND_TRUTH_ROOT
                / sequence_id
                / "ground_truth_tracks.csv"
            )

            prediction_path = (
                prediction_root
                / sequence_id
                / "raw_yolo_predictions.csv"
            )

            counts = evaluate_sequence(
                ground_truth_path,
                prediction_path,
                threshold,
            )

            for size in SIZE_ORDER:
                values = counts[size]

                recall = safe_divide(
                    values["matched_objects"],
                    values["ground_truth_objects"],
                )

                mean_iou = safe_divide(
                    values["iou_sum"],
                    values["matched_objects"],
                )

                by_sequence_rows.append(
                    {
                        "model": model_name,
                        "threshold": threshold,
                        "sequence_id": sequence_id,
                        "size_category": size,
                        "ground_truth_objects": values[
                            "ground_truth_objects"
                        ],
                        "matched_objects": values[
                            "matched_objects"
                        ],
                        "false_negatives": values[
                            "false_negatives"
                        ],
                        "recall": recall,
                        "mean_matched_iou": mean_iou,
                    }
                )

    overall_rows = []

    for model_name in MODELS:
        threshold = best_thresholds[model_name]

        for size in SIZE_ORDER:
            rows = [
                row
                for row in by_sequence_rows
                if row["model"] == model_name
                and row["size_category"] == size
            ]

            ground_truth_total = sum(
                row["ground_truth_objects"]
                for row in rows
            )

            matched_total = sum(
                row["matched_objects"]
                for row in rows
            )

            false_negative_total = sum(
                row["false_negatives"]
                for row in rows
            )

            weighted_iou_sum = sum(
                row["mean_matched_iou"]
                * row["matched_objects"]
                for row in rows
            )

            overall_rows.append(
                {
                    "model": model_name,
                    "threshold": threshold,
                    "size_category": size,
                    "ground_truth_objects": ground_truth_total,
                    "matched_objects": matched_total,
                    "false_negatives": false_negative_total,
                    "recall": safe_divide(
                        matched_total,
                        ground_truth_total,
                    ),
                    "mean_matched_iou": safe_divide(
                        weighted_iou_sum,
                        matched_total,
                    ),
                    "recall_winner": 0,
                }
            )

    for size in SIZE_ORDER:
        size_rows = [
            row
            for row in overall_rows
            if row["size_category"] == size
        ]

        best_recall = max(
            row["recall"]
            for row in size_rows
        )

        for row in size_rows:
            row["recall_winner"] = int(
                abs(
                    row["recall"] - best_recall
                )
                < 1e-12
            )

    overall_rows.sort(
        key=lambda row: (
            SIZE_ORDER.index(
                row["size_category"]
            ),
            -row["recall"],
        )
    )

    write_csv(
        OUTPUT_BY_SEQUENCE,
        by_sequence_rows,
        [
            "model",
            "threshold",
            "sequence_id",
            "size_category",
            "ground_truth_objects",
            "matched_objects",
            "false_negatives",
            "recall",
            "mean_matched_iou",
        ],
    )

    write_csv(
        OUTPUT_OVERALL,
        overall_rows,
        [
            "model",
            "threshold",
            "size_category",
            "ground_truth_objects",
            "matched_objects",
            "false_negatives",
            "recall",
            "mean_matched_iou",
            "recall_winner",
        ],
    )

    print("\nObject-size detector analysis")
    print("=" * 78)

    for size in SIZE_ORDER:
        size_rows = [
            row
            for row in overall_rows
            if row["size_category"] == size
        ]

        ground_truth_count = (
            size_rows[0]["ground_truth_objects"]
        )

        print(
            f"\n{size} "
            f"({ground_truth_count} "
            "ground-truth objects)"
        )

        for row in size_rows:
            winner = (
                "  <-- best recall"
                if row["recall_winner"]
                else ""
            )

            print(
                f"  {row['model']:10} "
                f"Recall={row['recall']:.4f}  "
                f"Matched="
                f"{row['matched_objects']}/"
                f"{row['ground_truth_objects']}  "
                f"IoU="
                f"{row['mean_matched_iou']:.4f}"
                f"{winner}"
            )

    print("\nSize definitions:")
    print("  small:  area < 32 x 32 pixels")
    print("  medium: area < 96 x 96 pixels")
    print("  large:  area >= 96 x 96 pixels")

    print("\nWrote:")
    print(OUTPUT_BY_SEQUENCE)
    print(OUTPUT_OVERALL)


if __name__ == "__main__":
    main()
