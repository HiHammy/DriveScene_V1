import csv
from collections import defaultdict
from pathlib import Path


METADATA_PATH = Path(
    "results/benchmark/tracking_sequence_metadata.csv"
)

SWEEP_PATH = Path(
    "results/benchmark/raw_detector_threshold_sweep_by_sequence.csv"
)

BEST_THRESHOLDS_PATH = Path(
    "results/benchmark/raw_detector_best_thresholds.csv"
)

OUTPUT_PATH = Path(
    "results/benchmark/detector_scenario_analysis.csv"
)

JOINED_PATH = Path(
    "results/benchmark/detector_scenario_inputs.csv"
)

DIMENSIONS = [
    "weather",
    "scene",
    "timeofday",
]


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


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


def main():
    metadata_rows = read_csv(METADATA_PATH)
    sweep_rows = read_csv(SWEEP_PATH)
    best_rows = read_csv(BEST_THRESHOLDS_PATH)

    metadata_by_sequence = {
        row["sequence_name"]: row
        for row in metadata_rows
    }

    best_thresholds = {
        row["model"]: float(row["threshold"])
        for row in best_rows
    }

    selected_rows = []

    for row in sweep_rows:
        model = row["model"]
        threshold = float(row["threshold"])

        if model not in best_thresholds:
            continue

        if abs(threshold - best_thresholds[model]) > 1e-9:
            continue

        sequence_id = row["sequence_id"]

        if sequence_id not in metadata_by_sequence:
            raise KeyError(
                f"Metadata missing for sequence {sequence_id}"
            )

        metadata = metadata_by_sequence[sequence_id]

        selected_rows.append(
            {
                "sequence_id": sequence_id,
                "model": model,
                "threshold": threshold,
                "frame_count": int(metadata["frame_count"]),
                "weather": metadata["weather"],
                "scene": metadata["scene"],
                "timeofday": metadata["timeofday"],
                "predictions": int(row["predictions"]),
                "true_positives": int(row["true_positives"]),
                "false_positives": int(row["false_positives"]),
                "false_negatives": int(row["false_negatives"]),
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1"]),
                "mean_matched_iou": float(
                    row["mean_matched_iou"]
                ),
            }
        )

    model_counts = defaultdict(int)

    for row in selected_rows:
        model_counts[row["model"]] += 1

    for model, count in sorted(model_counts.items()):
        if count != 12:
            raise ValueError(
                f"{model}: expected 12 selected rows, found {count}"
            )

    write_csv(
        JOINED_PATH,
        selected_rows,
        [
            "sequence_id",
            "model",
            "threshold",
            "frame_count",
            "weather",
            "scene",
            "timeofday",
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

    grouped = defaultdict(
        lambda: {
            "sequences": set(),
            "frames": 0,
            "predictions": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "weighted_iou_sum": 0.0,
        }
    )

    for row in selected_rows:
        for dimension in DIMENSIONS:
            category = row[dimension]
            key = (
                dimension,
                category,
                row["model"],
            )

            values = grouped[key]

            values["sequences"].add(row["sequence_id"])
            values["frames"] += row["frame_count"]
            values["predictions"] += row["predictions"]
            values["tp"] += row["true_positives"]
            values["fp"] += row["false_positives"]
            values["fn"] += row["false_negatives"]
            values["weighted_iou_sum"] += (
                row["mean_matched_iou"]
                * row["true_positives"]
            )

    output_rows = []

    for (
        dimension,
        category,
        model,
    ), values in grouped.items():
        precision, recall, f1 = calculate_metrics(
            values["tp"],
            values["fp"],
            values["fn"],
        )

        output_rows.append(
            {
                "dimension": dimension,
                "category": category,
                "model": model,
                "threshold": best_thresholds[model],
                "sequences": len(values["sequences"]),
                "frames": values["frames"],
                "predictions": values["predictions"],
                "true_positives": values["tp"],
                "false_positives": values["fp"],
                "false_negatives": values["fn"],
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "mean_matched_iou": safe_divide(
                    values["weighted_iou_sum"],
                    values["tp"],
                ),
                "f1_winner": 0,
            }
        )

    categories = {
        (row["dimension"], row["category"])
        for row in output_rows
    }

    for dimension, category in categories:
        category_rows = [
            row
            for row in output_rows
            if row["dimension"] == dimension
            and row["category"] == category
        ]

        best_f1 = max(
            row["f1"]
            for row in category_rows
        )

        for row in category_rows:
            row["f1_winner"] = int(
                abs(row["f1"] - best_f1) < 1e-12
            )

    dimension_order = {
        name: index
        for index, name in enumerate(DIMENSIONS)
    }

    output_rows.sort(
        key=lambda row: (
            dimension_order[row["dimension"]],
            row["category"],
            -row["f1"],
        )
    )

    write_csv(
        OUTPUT_PATH,
        output_rows,
        [
            "dimension",
            "category",
            "model",
            "threshold",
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
            "f1_winner",
        ],
    )

    print("Detector scenario analysis")
    print("=" * 78)
    print(
        "Using each detector's best measured aggregate-F1 threshold."
    )

    for dimension in DIMENSIONS:
        print(f"\n{dimension.upper()}")
        print("-" * 78)

        dimension_categories = sorted(
            {
                row["category"]
                for row in output_rows
                if row["dimension"] == dimension
            }
        )

        for category in dimension_categories:
            rows = [
                row
                for row in output_rows
                if row["dimension"] == dimension
                and row["category"] == category
            ]

            sequence_count = rows[0]["sequences"]

            print(
                f"\n{category} "
                f"({sequence_count} sequence"
                f"{'' if sequence_count == 1 else 's'})"
            )

            for row in rows:
                winner = "  <-- best F1" if row["f1_winner"] else ""

                print(
                    f"  {row['model']:10} "
                    f"P={row['precision']:.4f}  "
                    f"R={row['recall']:.4f}  "
                    f"F1={row['f1']:.4f}"
                    f"{winner}"
                )

    print("\nWrote:")
    print(JOINED_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
