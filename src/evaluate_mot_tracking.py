import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


YOLO_TO_BDD_CLASS = {
    "person": "pedestrian",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "train": "train",
    "truck": "truck",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO + ByteTrack predictions against BDD100K MOT ground truth."
    )

    parser.add_argument(
        "--ground-truth",
        required=True,
        help="Path to ground_truth_tracks.csv",
    )

    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to bytetrack_predictions.csv",
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where evaluation CSVs will be written.",
    )

    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.50,
        help="Minimum IoU needed to count as a matched detection.",
    )

    parser.add_argument(
        "--ignore-gt-classes",
        default="rider",
        help=(
            "Comma-separated BDD ground-truth classes to ignore. "
            "Default ignores rider because YOLO COCO does not directly predict rider."
        ),
    )

    return parser.parse_args()


def safe_int(value):
    try:
        return int(float(value))
    except Exception:
        return value


def safe_float(value):
    try:
        return float(value)
    except Exception:
        return 0.0


def box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_width = max(0.0, inter_x2 - inter_x1)
    inter_height = max(0.0, inter_y2 - inter_y1)
    intersection = inter_width * inter_height

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def load_ground_truth(path, ignored_classes):
    by_frame = defaultdict(list)
    total_rows = 0
    ignored_rows = 0

    with Path(path).open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            total_rows += 1

            category_name = row["category_name"].strip().lower()

            if category_name in ignored_classes:
                ignored_rows += 1
                continue

            x1 = safe_float(row["x1"])
            y1 = safe_float(row["y1"])
            x2 = safe_float(row["x2"])
            y2 = safe_float(row["y2"])

            if x2 <= x1 or y2 <= y1:
                continue

            frame_position = safe_int(row["frame_position"])

            record = {
                "frame_position": frame_position,
                "frame_filename": row["frame_filename"],
                "gt_track_id": safe_int(row["gt_track_id"]),
                "class_name": category_name,
                "bbox": [x1, y1, x2, y2],
            }

            by_frame[frame_position].append(record)

    return by_frame, total_rows, ignored_rows


def load_predictions(path):
    by_frame = defaultdict(list)
    total_rows = 0
    skipped_rows = 0

    with Path(path).open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            total_rows += 1

            yolo_class_name = row["class_name"].strip().lower()
            mapped_class_name = YOLO_TO_BDD_CLASS.get(yolo_class_name)

            if mapped_class_name is None:
                skipped_rows += 1
                continue

            x1 = safe_float(row["x1"])
            y1 = safe_float(row["y1"])
            x2 = safe_float(row["x2"])
            y2 = safe_float(row["y2"])

            if x2 <= x1 or y2 <= y1:
                skipped_rows += 1
                continue

            frame_position = safe_int(row["frame_position"])

            record = {
                "frame_position": frame_position,
                "frame_filename": row["frame_filename"],
                "pred_track_id": safe_int(row["track_id"]),
                "class_name": mapped_class_name,
                "raw_yolo_class_name": yolo_class_name,
                "confidence": safe_float(row["confidence"]),
                "bbox": [x1, y1, x2, y2],
            }

            by_frame[frame_position].append(record)

    return by_frame, total_rows, skipped_rows


def precision_recall_f1(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return precision, recall, f1


def write_csv(path, rows, fieldnames):
    with Path(path).open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def evaluate(ground_truth_by_frame, prediction_by_frame, iou_threshold):
    all_frames = sorted(
        set(ground_truth_by_frame.keys()) |
        set(prediction_by_frame.keys())
    )

    match_rows = []
    frame_summary_rows = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    matched_ious = []

    for frame_position in all_frames:
        gt_rows = ground_truth_by_frame.get(frame_position, [])
        pred_rows = prediction_by_frame.get(frame_position, [])

        candidates = []

        for gt_index, gt in enumerate(gt_rows):
            for pred_index, pred in enumerate(pred_rows):
                if gt["class_name"] != pred["class_name"]:
                    continue

                iou = box_iou(gt["bbox"], pred["bbox"])

                if iou >= iou_threshold:
                    candidates.append(
                        (iou, gt_index, pred_index)
                    )

        candidates.sort(reverse=True)

        used_gt = set()
        used_pred = set()
        frame_matches = []

        for iou, gt_index, pred_index in candidates:
            if gt_index in used_gt or pred_index in used_pred:
                continue

            used_gt.add(gt_index)
            used_pred.add(pred_index)

            gt = gt_rows[gt_index]
            pred = pred_rows[pred_index]

            frame_matches.append(
                {
                    "frame_position": frame_position,
                    "frame_filename": gt["frame_filename"],
                    "gt_track_id": gt["gt_track_id"],
                    "pred_track_id": pred["pred_track_id"],
                    "class_name": gt["class_name"],
                    "iou": iou,
                    "confidence": pred["confidence"],
                }
            )

            matched_ious.append(iou)

        tp = len(frame_matches)
        fp = len(pred_rows) - len(used_pred)
        fn = len(gt_rows) - len(used_gt)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        precision, recall, f1 = precision_recall_f1(tp, fp, fn)

        mean_iou = (
            sum(row["iou"] for row in frame_matches) / len(frame_matches)
            if frame_matches
            else 0.0
        )

        frame_summary_rows.append(
            {
                "frame_position": frame_position,
                "gt_count": len(gt_rows),
                "prediction_count": len(pred_rows),
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "mean_matched_iou": mean_iou,
            }
        )

        match_rows.extend(frame_matches)

    detection_precision, detection_recall, detection_f1 = precision_recall_f1(
        total_tp,
        total_fp,
        total_fn,
    )

    mean_matched_iou = (
        sum(matched_ious) / len(matched_ious)
        if matched_ious
        else 0.0
    )

    detection_summary = {
        "frames_evaluated": len(all_frames),
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": detection_precision,
        "recall": detection_recall,
        "f1": detection_f1,
        "mean_matched_iou": mean_matched_iou,
    }

    return detection_summary, frame_summary_rows, match_rows


def evaluate_tracks(ground_truth_by_frame, match_rows):
    gt_total_appearances = Counter()

    for frame_rows in ground_truth_by_frame.values():
        for gt in frame_rows:
            gt_total_appearances[gt["gt_track_id"]] += 1

    matches_by_gt_track = defaultdict(list)

    for row in match_rows:
        matches_by_gt_track[row["gt_track_id"]].append(row)

    track_summary_rows = []
    total_id_switches = 0
    coverage_values = []
    consistency_values = []

    for gt_track_id in sorted(gt_total_appearances.keys(), key=str):
        rows = sorted(
            matches_by_gt_track.get(gt_track_id, []),
            key=lambda row: row["frame_position"],
        )

        total_gt_frames = gt_total_appearances[gt_track_id]
        matched_frames = len(rows)

        pred_ids = [row["pred_track_id"] for row in rows]
        pred_id_counts = Counter(pred_ids)

        if pred_id_counts:
            dominant_pred_id, dominant_count = pred_id_counts.most_common(1)[0]
        else:
            dominant_pred_id = ""
            dominant_count = 0

        id_switches = 0
        previous_pred_id = None

        for row in rows:
            current_pred_id = row["pred_track_id"]

            if previous_pred_id is not None and current_pred_id != previous_pred_id:
                id_switches += 1

            previous_pred_id = current_pred_id

        total_id_switches += id_switches

        coverage = matched_frames / total_gt_frames if total_gt_frames > 0 else 0.0
        consistency = dominant_count / matched_frames if matched_frames > 0 else 0.0

        coverage_values.append(coverage)

        if matched_frames > 0:
            consistency_values.append(consistency)

        track_summary_rows.append(
            {
                "gt_track_id": gt_track_id,
                "total_gt_frames": total_gt_frames,
                "matched_frames": matched_frames,
                "coverage": coverage,
                "unique_predicted_ids": len(pred_id_counts),
                "dominant_predicted_id": dominant_pred_id,
                "dominant_predicted_id_frames": dominant_count,
                "track_consistency": consistency,
                "id_switches": id_switches,
            }
        )

    mean_track_coverage = (
        sum(coverage_values) / len(coverage_values)
        if coverage_values
        else 0.0
    )

    mean_track_consistency = (
        sum(consistency_values) / len(consistency_values)
        if consistency_values
        else 0.0
    )

    track_summary = {
        "ground_truth_tracks": len(gt_total_appearances),
        "matched_ground_truth_tracks": len(matches_by_gt_track),
        "total_id_switches": total_id_switches,
        "mean_track_coverage": mean_track_coverage,
        "mean_track_consistency": mean_track_consistency,
    }

    return track_summary, track_summary_rows


def main():
    args = parse_args()

    output_directory = Path(args.output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    ignored_classes = {
        class_name.strip().lower()
        for class_name in args.ignore_gt_classes.split(",")
        if class_name.strip()
    }

    print("Loading ground truth:", args.ground_truth)
    ground_truth_by_frame, gt_total_rows, gt_ignored_rows = load_ground_truth(
        args.ground_truth,
        ignored_classes,
    )

    print("Loading predictions:", args.predictions)
    prediction_by_frame, pred_total_rows, pred_skipped_rows = load_predictions(
        args.predictions
    )

    print("IoU threshold:", args.iou_threshold)
    print("Ignored GT classes:", sorted(ignored_classes))

    detection_summary, frame_summary_rows, match_rows = evaluate(
        ground_truth_by_frame,
        prediction_by_frame,
        args.iou_threshold,
    )

    track_summary, track_summary_rows = evaluate_tracks(
        ground_truth_by_frame,
        match_rows,
    )

    summary = {
        **detection_summary,
        **track_summary,
        "ground_truth_rows_loaded_before_ignore": gt_total_rows,
        "ground_truth_rows_ignored": gt_ignored_rows,
        "prediction_rows_loaded_before_mapping": pred_total_rows,
        "prediction_rows_skipped": pred_skipped_rows,
        "iou_threshold": args.iou_threshold,
        "ignored_gt_classes": ",".join(sorted(ignored_classes)),
    }

    summary_path = output_directory / "tracking_eval_summary.csv"
    frame_summary_path = output_directory / "tracking_eval_frame_summary.csv"
    matches_path = output_directory / "tracking_eval_matches.csv"
    track_summary_path = output_directory / "tracking_eval_track_summary.csv"

    write_csv(
        summary_path,
        [summary],
        list(summary.keys()),
    )

    write_csv(
        frame_summary_path,
        frame_summary_rows,
        [
            "frame_position",
            "gt_count",
            "prediction_count",
            "true_positives",
            "false_positives",
            "false_negatives",
            "precision",
            "recall",
            "f1",
            "mean_matched_iou",
        ],
    )

    write_csv(
        matches_path,
        match_rows,
        [
            "frame_position",
            "frame_filename",
            "gt_track_id",
            "pred_track_id",
            "class_name",
            "iou",
            "confidence",
        ],
    )

    write_csv(
        track_summary_path,
        track_summary_rows,
        [
            "gt_track_id",
            "total_gt_frames",
            "matched_frames",
            "coverage",
            "unique_predicted_ids",
            "dominant_predicted_id",
            "dominant_predicted_id_frames",
            "track_consistency",
            "id_switches",
        ],
    )

    print("\nEvaluation complete.")
    print("True positives:", summary["true_positives"])
    print("False positives:", summary["false_positives"])
    print("False negatives:", summary["false_negatives"])
    print("Precision:", round(summary["precision"], 4))
    print("Recall:", round(summary["recall"], 4))
    print("F1:", round(summary["f1"], 4))
    print("Mean matched IoU:", round(summary["mean_matched_iou"], 4))
    print("Ground-truth tracks:", summary["ground_truth_tracks"])
    print("Matched ground-truth tracks:", summary["matched_ground_truth_tracks"])
    print("Total ID switches:", summary["total_id_switches"])
    print("Mean track coverage:", round(summary["mean_track_coverage"], 4))
    print("Mean track consistency:", round(summary["mean_track_consistency"], 4))

    print("\nWrote:")
    print(summary_path)
    print(frame_summary_path)
    print(matches_path)
    print(track_summary_path)


if __name__ == "__main__":
    main()
