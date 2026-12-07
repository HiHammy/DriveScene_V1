import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

SELECTION_CSV = Path(
    "results/benchmark/benchmark_selection.csv"
)

FRAMES_ROOT = Path(
    "data/bdd100k_mot/bdd100k/images/track/val"
)

GROUND_TRUTH_ROOT = Path(
    "results/benchmark/ground_truth"
)

RUNS_ROOT = Path(
    "results/benchmark/runs/yolov8m"
)

EVALUATIONS_ROOT = Path(
    "results/benchmark/evaluations/yolov8m"
)

STATUS_CSV = Path(
    "results/benchmark/yolov8m_run_status.csv"
)

MIN_FREE_GIB = 10.0


def run_command(command):
    print("\nRunning:")
    print(" ".join(str(item) for item in command))
    subprocess.run(command, check=True)


def main():
    with SELECTION_CSV.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        sequences = list(csv.DictReader(file))

    status_rows = []

    for index, row in enumerate(sequences, start=1):
        sequence = row["sequence_name"]

        frames_dir = FRAMES_ROOT / sequence
        ground_truth = (
            GROUND_TRUTH_ROOT
            / sequence
            / "ground_truth_tracks.csv"
        )

        run_dir = RUNS_ROOT / sequence
        predictions = (
            run_dir / "bytetrack_predictions.csv"
        )

        evaluation_dir = (
            EVALUATIONS_ROOT / sequence
        )

        evaluation_summary = (
            evaluation_dir
            / "tracking_eval_summary.csv"
        )

        print("\n" + "=" * 76)
        print(
            f"Sequence {index}/{len(sequences)}: "
            f"{sequence}"
        )
        print(
            f"Scenario: {row['weather']}, "
            f"{row['scene']}, {row['timeofday']}"
        )
        print("=" * 76)

        disk = shutil.disk_usage(".")
        free_gib = disk.free / 1024**3

        print(f"Free storage: {free_gib:.2f} GiB")

        if free_gib < MIN_FREE_GIB:
            print(
                "STOP: Free storage is below "
                f"{MIN_FREE_GIB:.1f} GiB."
            )
            break

        start_time = time.time()
        status = "completed"
        error_message = ""

        try:
            if predictions.exists():
                print(
                    "Predictions already exist. "
                    "Skipping tracking."
                )
            else:
                run_command(
                    [
                        sys.executable,
                        "-u",
                        "src/run_bytetrack_sequence.py",
                        "--frames-dir",
                        str(frames_dir),
                        "--model",
                        "yolov8m.pt",
                        "--tracker",
                        "bytetrack.yaml",
                        "--output-dir",
                        str(run_dir),
                        "--confidence",
                        "0.15",
                        "--iou",
                        "0.50",
                        "--imgsz",
                        "1280",
                        "--fps",
                        "5",
                        "--max-frames",
                        "0",
                    ]
                )

            if evaluation_summary.exists():
                print(
                    "Evaluation already exists. "
                    "Skipping evaluation."
                )
            else:
                run_command(
                    [
                        sys.executable,
                        "-u",
                        "src/evaluate_mot_tracking.py",
                        "--ground-truth",
                        str(ground_truth),
                        "--predictions",
                        str(predictions),
                        "--output-dir",
                        str(evaluation_dir),
                        "--iou-threshold",
                        "0.50",
                    ]
                )

        except subprocess.CalledProcessError as error:
            status = "failed"
            error_message = (
                f"Command failed with exit code "
                f"{error.returncode}"
            )
            print(error_message)

        elapsed_minutes = (
            time.time() - start_time
        ) / 60.0

        status_rows.append(
            {
                "sequence_name": sequence,
                "benchmark_category": row[
                    "benchmark_category"
                ],
                "weather": row["weather"],
                "scene": row["scene"],
                "timeofday": row["timeofday"],
                "status": status,
                "elapsed_minutes": round(
                    elapsed_minutes,
                    2,
                ),
                "error": error_message,
            }
        )

        STATUS_CSV.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with STATUS_CSV.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=status_rows[0].keys(),
            )
            writer.writeheader()
            writer.writerows(status_rows)

    completed = sum(
        row["status"] == "completed"
        for row in status_rows
    )

    failed = sum(
        row["status"] == "failed"
        for row in status_rows
    )

    print("\n" + "=" * 76)
    print("YOLOv8m benchmark finished")
    print("=" * 76)
    print(f"Completed: {completed}")
    print(f"Failed: {failed}")
    print(f"Status CSV: {STATUS_CSV}")


if __name__ == "__main__":
    main()
