import csv
from pathlib import Path


METADATA_PATH = Path(
    "results/benchmark/tracking_sequence_metadata.csv"
)

COMPARISON_PATH = Path(
    "results/benchmark/raw_detector_comparison_by_sequence.csv"
)

IMAGE_ROOT = Path(
    "data/bdd100k_mot/bdd100k/images/track/val"
)

GROUND_TRUTH_ROOT = Path(
    "results/benchmark/ground_truth"
)

RAW_RUN_ROOT = Path(
    "results/benchmark/raw_runs"
)

MODEL_DIRECTORIES = {
    "YOLOv8m": "yolov8m",
    "YOLO11m": "yolo11m",
    "RT-DETR-L": "rtdetr_l",
}


def read_csv(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def frame_positions(rows):
    return {
        int(float(row["frame_position"]))
        for row in rows
    }


def summarize_numbers(values, limit=8):
    values = sorted(values)

    if not values:
        return "none"

    shown = ", ".join(
        str(value)
        for value in values[:limit]
    )

    if len(values) > limit:
        shown += f", ... ({len(values)} total)"

    return shown


def main():
    metadata_rows = read_csv(METADATA_PATH)
    comparison_rows = read_csv(COMPARISON_PATH)

    metadata = {
        row["sequence_name"]: int(
            float(row["frame_count"])
        )
        for row in metadata_rows
    }

    # The result file identifies the actual benchmark set.
    benchmark_sequences = sorted(
        {
            row["sequence_id"]
            for row in comparison_rows
        }
    )

    result_lookup = {
        (
            row["sequence_id"],
            row["model"],
        ): row
        for row in comparison_rows
    }

    print("DriveScene corrected benchmark audit")
    print("=" * 78)
    print(
        f"Selected benchmark sequences: "
        f"{len(benchmark_sequences)}"
    )
    print(
        "Important: annotation-active frames may be fewer "
        "than image frames when a frame contains no objects."
    )

    problems = []

    if len(benchmark_sequences) != 12:
        problems.append(
            "Expected 12 benchmark sequences, found "
            f"{len(benchmark_sequences)}."
        )

    total_expected_images = 0
    total_actual_images = 0
    total_unreadable_images = 0

    for sequence_id in benchmark_sequences:
        print()
        print(sequence_id)

        if sequence_id not in metadata:
            problems.append(
                f"{sequence_id}: missing metadata row."
            )
            print("  STATUS: missing metadata")
            continue

        expected_frames = metadata[sequence_id]
        total_expected_images += expected_frames

        image_directory = (
            IMAGE_ROOT / sequence_id
        )

        image_paths = sorted(
            image_directory.glob("*.jpg")
        )

        total_actual_images += len(image_paths)

        # Do not decode every image during this audit.
        # The files were already exercised during model inference,
        # and repeatedly opening iCloud-backed images can stall.
        unreadable_images = []

        total_unreadable_images += 0

        ground_truth_path = (
            GROUND_TRUTH_ROOT
            / sequence_id
            / "ground_truth_tracks.csv"
        )

        if ground_truth_path.exists():
            ground_truth_rows = read_csv(
                ground_truth_path
            )
            gt_positions = frame_positions(
                ground_truth_rows
            )
        else:
            ground_truth_rows = []
            gt_positions = set()

        valid_positions = set(
            range(1, expected_frames + 1)
        )

        invalid_gt_positions = (
            gt_positions - valid_positions
        )

        empty_gt_frames = (
            valid_positions - gt_positions
        )

        source_ok = (
            len(image_paths) == expected_frames
            and not unreadable_images
            and ground_truth_path.exists()
            and not invalid_gt_positions
        )

        print(
            f"  Expected image frames:       "
            f"{expected_frames}"
        )
        print(
            f"  Image files present:         "
            f"{len(image_paths)}"
        )
        print(
            "  Image decode check:          "
            "skipped"
        )
        print(
            f"  Frames with GT objects:      "
            f"{len(gt_positions)}"
        )
        print(
            f"  Frames with no GT objects:   "
            f"{len(empty_gt_frames)}"
        )

        if empty_gt_frames:
            print(
                "  Empty GT frame positions:    "
                f"{summarize_numbers(empty_gt_frames)}"
            )

        print(
            "  Source status:               "
            f"{'OK' if source_ok else 'CHECK'}"
        )

        if len(image_paths) != expected_frames:
            problems.append(
                f"{sequence_id}: expected "
                f"{expected_frames} images, found "
                f"{len(image_paths)}."
            )

        if unreadable_images:
            problems.append(
                f"{sequence_id}: "
                f"{len(unreadable_images)} unreadable images."
            )

        if not ground_truth_path.exists():
            problems.append(
                f"{sequence_id}: ground-truth file missing."
            )

        if invalid_gt_positions:
            problems.append(
                f"{sequence_id}: invalid GT positions "
                f"{summarize_numbers(invalid_gt_positions)}."
            )

        for model_name, model_directory in (
            MODEL_DIRECTORIES.items()
        ):
            prediction_path = (
                RAW_RUN_ROOT
                / model_directory
                / sequence_id
                / "raw_yolo_predictions.csv"
            )

            result_row = result_lookup.get(
                (
                    sequence_id,
                    model_name,
                )
            )

            if prediction_path.exists():
                prediction_rows = read_csv(
                    prediction_path
                )
                prediction_positions = (
                    frame_positions(
                        prediction_rows
                    )
                )
            else:
                prediction_rows = []
                prediction_positions = set()

            invalid_prediction_positions = (
                prediction_positions
                - valid_positions
            )

            missing_prediction_images = {
                row["frame_filename"]
                for row in prediction_rows
                if not (
                    image_directory
                    / row["frame_filename"]
                ).exists()
            }

            # The evaluator's "frames" field represents frames
            # containing GT or prediction rows, not necessarily
            # every source image that the model processed.
            active_evaluation_frames = (
                gt_positions
                | prediction_positions
            )

            if result_row is not None:
                reported_active_frames = int(
                    float(result_row["frames"])
                )
            else:
                reported_active_frames = None

            summary_consistent = (
                reported_active_frames
                == len(active_evaluation_frames)
            )

            model_ok = (
                prediction_path.exists()
                and result_row is not None
                and not invalid_prediction_positions
                and not missing_prediction_images
                and summary_consistent
            )

            print(
                f"  {model_name:10} "
                f"prediction-active="
                f"{len(prediction_positions):3d}, "
                f"evaluation-active="
                f"{reported_active_frames}, "
                f"expected-active="
                f"{len(active_evaluation_frames):3d}, "
                f"{'OK' if model_ok else 'CHECK'}"
            )

            if not prediction_path.exists():
                problems.append(
                    f"{sequence_id} {model_name}: "
                    "prediction file missing."
                )

            if result_row is None:
                problems.append(
                    f"{sequence_id} {model_name}: "
                    "comparison result missing."
                )

            if invalid_prediction_positions:
                problems.append(
                    f"{sequence_id} {model_name}: "
                    "invalid prediction frame positions."
                )

            if missing_prediction_images:
                problems.append(
                    f"{sequence_id} {model_name}: "
                    "prediction rows reference missing images."
                )

            if not summary_consistent:
                problems.append(
                    f"{sequence_id} {model_name}: "
                    f"reported active frames "
                    f"{reported_active_frames}, but GT/prediction "
                    f"union contains "
                    f"{len(active_evaluation_frames)}."
                )

    print()
    print("=" * 78)
    print(
        f"Total expected source images: "
        f"{total_expected_images}"
    )
    print(
        f"Total source images present:  "
        f"{total_actual_images}"
    )
    print(
        "Full image decode check:       skipped"
    )

    if problems:
        print(
            f"\nAUDIT NEEDS REVIEW: "
            f"{len(problems)} real issue(s)"
        )

        for problem in problems:
            print(f"  - {problem}")
    else:
        print(
            "\nAUDIT PASSED: the 12-sequence benchmark "
            "files and saved evaluation summaries are consistent."
        )

    print()
    print(
        "Note: raw prediction CSVs contain only frames "
        "with detections. They cannot independently prove "
        "that inference visited every empty frame."
    )


if __name__ == "__main__":
    main()
