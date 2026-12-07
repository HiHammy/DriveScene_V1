import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2


DEFAULT_SEQUENCE = "b251064f-8d92db81"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render MOT tracking failure cases from existing evaluation CSVs."
    )

    parser.add_argument(
        "--sequence-id",
        default=DEFAULT_SEQUENCE,
    )

    parser.add_argument(
        "--frames-dir",
        default=f"data/bdd100k_mot/bdd100k/images/track/val/{DEFAULT_SEQUENCE}",
    )

    parser.add_argument(
        "--eval-dir",
        default=f"results/tracking/{DEFAULT_SEQUENCE}_full",
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=12,
        help="Number of worst false-negative frames to render.",
    )

    parser.add_argument(
        "--ignore-gt-classes",
        default="rider",
        help="Comma-separated GT classes to ignore, matching evaluator behavior.",
    )

    return parser.parse_args()


def safe_int(value):
    try:
        return int(float(value))
    except Exception:
        return 0


def safe_float(value):
    try:
        return float(value)
    except Exception:
        return 0.0


def draw_box(frame, box, color, label, thickness=2):
    x1, y1, x2, y2 = [int(round(v)) for v in box]

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        thickness,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    text_thickness = 1

    text_size, baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        text_thickness,
    )

    text_w, text_h = text_size
    label_y1 = max(0, y1 - text_h - baseline - 6)

    cv2.rectangle(
        frame,
        (x1, label_y1),
        (x1 + text_w + 6, label_y1 + text_h + baseline + 6),
        color,
        -1,
    )

    cv2.putText(
        frame,
        label,
        (x1 + 3, label_y1 + text_h + 2),
        font,
        font_scale,
        (0, 0, 0),
        text_thickness,
        cv2.LINE_AA,
    )


def add_title(frame, title):
    cv2.rectangle(
        frame,
        (0, 0),
        (frame.shape[1], 48),
        (0, 0, 0),
        -1,
    )

    cv2.putText(
        frame,
        title,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def load_frame_summary(path):
    rows = []

    with Path(path).open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            rows.append(
                {
                    "frame_position": safe_int(row["frame_position"]),
                    "gt_count": safe_int(row["gt_count"]),
                    "prediction_count": safe_int(row["prediction_count"]),
                    "true_positives": safe_int(row["true_positives"]),
                    "false_positives": safe_int(row["false_positives"]),
                    "false_negatives": safe_int(row["false_negatives"]),
                    "precision": safe_float(row["precision"]),
                    "recall": safe_float(row["recall"]),
                    "f1": safe_float(row["f1"]),
                    "mean_matched_iou": safe_float(row["mean_matched_iou"]),
                }
            )

    return rows


def load_ground_truth(path, ignored_classes):
    by_frame = defaultdict(list)

    with Path(path).open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            category = row["category_name"].strip().lower()

            if category in ignored_classes:
                continue

            frame_position = safe_int(row["frame_position"])

            by_frame[frame_position].append(
                {
                    "frame_position": frame_position,
                    "frame_filename": row["frame_filename"],
                    "gt_track_id": safe_int(row["gt_track_id"]),
                    "category_name": category,
                    "bbox": [
                        safe_float(row["x1"]),
                        safe_float(row["y1"]),
                        safe_float(row["x2"]),
                        safe_float(row["y2"]),
                    ],
                }
            )

    return by_frame


def load_predictions(path):
    by_frame = defaultdict(list)

    with Path(path).open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            frame_position = safe_int(row["frame_position"])

            by_frame[frame_position].append(
                {
                    "frame_position": frame_position,
                    "frame_filename": row["frame_filename"],
                    "track_id": safe_int(row["track_id"]),
                    "class_name": row["class_name"].strip().lower(),
                    "confidence": safe_float(row["confidence"]),
                    "bbox": [
                        safe_float(row["x1"]),
                        safe_float(row["y1"]),
                        safe_float(row["x2"]),
                        safe_float(row["y2"]),
                    ],
                }
            )

    return by_frame


def load_matches(path):
    matched_gt_keys = set()

    with Path(path).open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            frame_position = safe_int(row["frame_position"])
            gt_track_id = safe_int(row["gt_track_id"])

            matched_gt_keys.add(
                (frame_position, gt_track_id)
            )

    return matched_gt_keys


def write_csv(path, rows, fieldnames):
    with Path(path).open("w", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def main():
    args = parse_args()

    frames_dir = Path(args.frames_dir)
    eval_dir = Path(args.eval_dir)

    output_dir = eval_dir / "failure_analysis"
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    ignored_classes = {
        name.strip().lower()
        for name in args.ignore_gt_classes.split(",")
        if name.strip()
    }

    frame_summary_path = eval_dir / "tracking_eval_frame_summary.csv"
    gt_path = eval_dir / "ground_truth_tracks.csv"
    prediction_path = eval_dir / "bytetrack_predictions.csv"
    matches_path = eval_dir / "tracking_eval_matches.csv"

    print("Loading frame summary:", frame_summary_path)
    frame_summary_rows = load_frame_summary(frame_summary_path)

    print("Loading ground truth:", gt_path)
    ground_truth_by_frame = load_ground_truth(
        gt_path,
        ignored_classes,
    )

    print("Loading predictions:", prediction_path)
    predictions_by_frame = load_predictions(prediction_path)

    print("Loading matches:", matches_path)
    matched_gt_keys = load_matches(matches_path)

    worst_frames = sorted(
        frame_summary_rows,
        key=lambda row: (
            row["false_negatives"],
            row["false_positives"],
            row["gt_count"],
        ),
        reverse=True,
    )[: args.top_n]

    failure_summary_rows = []
    missed_object_rows = []

    print(f"Rendering top {len(worst_frames)} failure frames...")

    for rank, frame_stats in enumerate(worst_frames, start=1):
        frame_position = frame_stats["frame_position"]

        gt_rows = ground_truth_by_frame.get(frame_position, [])
        pred_rows = predictions_by_frame.get(frame_position, [])

        if not gt_rows:
            continue

        frame_filename = gt_rows[0]["frame_filename"]
        frame_path = frames_dir / frame_filename

        frame = cv2.imread(str(frame_path))

        if frame is None:
            print("Could not read frame:", frame_path)
            continue

        gt_panel = frame.copy()
        pred_panel = frame.copy()
        missed_panel = frame.copy()

        missed_rows = []

        for gt in gt_rows:
            gt_key = (
                gt["frame_position"],
                gt["gt_track_id"],
            )

            is_missed = gt_key not in matched_gt_keys

            if is_missed:
                missed_rows.append(gt)

            gt_label = (
                f"GT {gt['category_name']} "
                f"ID {gt['gt_track_id']}"
            )

            if is_missed:
                gt_color = (0, 0, 255)
                gt_thickness = 3
            else:
                gt_color = (0, 180, 0)
                gt_thickness = 1

            draw_box(
                gt_panel,
                gt["bbox"],
                gt_color,
                gt_label,
                gt_thickness,
            )

            if is_missed:
                missed_label = (
                    f"MISSED {gt['category_name']} "
                    f"ID {gt['gt_track_id']}"
                )

                draw_box(
                    missed_panel,
                    gt["bbox"],
                    (0, 0, 255),
                    missed_label,
                    3,
                )

                missed_object_rows.append(
                    {
                        "rank": rank,
                        "frame_position": frame_position,
                        "frame_filename": frame_filename,
                        "gt_track_id": gt["gt_track_id"],
                        "category_name": gt["category_name"],
                        "x1": gt["bbox"][0],
                        "y1": gt["bbox"][1],
                        "x2": gt["bbox"][2],
                        "y2": gt["bbox"][3],
                    }
                )

        for pred in pred_rows:
            pred_label = (
                f"PRED {pred['class_name']} "
                f"ID {pred['track_id']} "
                f"{pred['confidence']:.2f}"
            )

            draw_box(
                pred_panel,
                pred["bbox"],
                (255, 180, 0),
                pred_label,
                2,
            )

        missed_class_counts = Counter(
            gt["category_name"]
            for gt in missed_rows
        )

        add_title(
            gt_panel,
            (
                f"Ground truth | frame {frame_position} | "
                f"missed in red"
            ),
        )

        add_title(
            pred_panel,
            (
                f"Predictions | TP {frame_stats['true_positives']} "
                f"FP {frame_stats['false_positives']} "
                f"FN {frame_stats['false_negatives']}"
            ),
        )

        add_title(
            missed_panel,
            (
                f"Missed GT only | frame {frame_position} | "
                f"FN {len(missed_rows)}"
            ),
        )

        comparison = cv2.hconcat(
            [
                gt_panel,
                pred_panel,
            ]
        )

        failure_filename = (
            f"rank_{rank:02d}_frame_{frame_position:04d}_failure.jpg"
        )

        missed_filename = (
            f"rank_{rank:02d}_frame_{frame_position:04d}_missed_only.jpg"
        )

        cv2.imwrite(
            str(output_dir / failure_filename),
            comparison,
        )

        cv2.imwrite(
            str(output_dir / missed_filename),
            missed_panel,
        )

        failure_summary_rows.append(
            {
                "rank": rank,
                "frame_position": frame_position,
                "frame_filename": frame_filename,
                "gt_count": frame_stats["gt_count"],
                "prediction_count": frame_stats["prediction_count"],
                "true_positives": frame_stats["true_positives"],
                "false_positives": frame_stats["false_positives"],
                "false_negatives": frame_stats["false_negatives"],
                "precision": frame_stats["precision"],
                "recall": frame_stats["recall"],
                "f1": frame_stats["f1"],
                "mean_matched_iou": frame_stats["mean_matched_iou"],
                "missed_class_counts": dict(missed_class_counts),
                "comparison_image": failure_filename,
                "missed_only_image": missed_filename,
            }
        )

        print(
            f"Rank {rank:02d} | "
            f"frame {frame_position:04d} | "
            f"FN {frame_stats['false_negatives']} | "
            f"FP {frame_stats['false_positives']} | "
            f"saved {failure_filename}"
        )

    failure_summary_path = output_dir / "failure_summary.csv"
    missed_objects_path = output_dir / "missed_objects.csv"

    write_csv(
        failure_summary_path,
        failure_summary_rows,
        [
            "rank",
            "frame_position",
            "frame_filename",
            "gt_count",
            "prediction_count",
            "true_positives",
            "false_positives",
            "false_negatives",
            "precision",
            "recall",
            "f1",
            "mean_matched_iou",
            "missed_class_counts",
            "comparison_image",
            "missed_only_image",
        ],
    )

    write_csv(
        missed_objects_path,
        missed_object_rows,
        [
            "rank",
            "frame_position",
            "frame_filename",
            "gt_track_id",
            "category_name",
            "x1",
            "y1",
            "x2",
            "y2",
        ],
    )

    total_missed_by_class = Counter(
        row["category_name"]
        for row in missed_object_rows
    )

    print("\nFailure analysis complete.")
    print("Ignored GT classes:", sorted(ignored_classes))
    print("Output folder:", output_dir)
    print("Failure summary:", failure_summary_path)
    print("Missed objects:", missed_objects_path)

    print("\nMissed objects in rendered failure set:")
    for class_name, count in total_missed_by_class.most_common():
        print(f"{class_name}: {count}")


if __name__ == "__main__":
    main()