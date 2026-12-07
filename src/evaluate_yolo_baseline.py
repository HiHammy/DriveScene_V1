from pathlib import Path
import argparse
import json
from collections import defaultdict

import pandas as pd


# First-pass fair mapping between BDD100K categories and YOLO/COCO categories.
# We intentionally ignore lane/drivable-area labels and generic traffic signs for now.
BDD_TO_YOLO = {
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "person": "person",
    "bike": "bicycle",
    "motor": "motorcycle",
    "traffic light": "traffic light",
}

EVAL_CLASSES = sorted(set(BDD_TO_YOLO.values()))


def compute_iou(box_a, box_b):
    """Compute intersection-over-union for two xyxy boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0

    return inter_area / union


def load_bdd_ground_truth(label_path):
    """Load BDD100K JSON label and return relevant object boxes."""
    with open(label_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data.get("frames", []) or []
    if not frames:
        return []

    objects = frames[0].get("objects", []) or []

    gt_boxes = []

    for obj in objects:
        bdd_category = obj.get("category")
        if bdd_category not in BDD_TO_YOLO:
            continue

        box = obj.get("box2d")
        if not box:
            continue

        gt_boxes.append(
            {
                "class_name": BDD_TO_YOLO[bdd_category],
                "bdd_category": bdd_category,
                "x1": float(box["x1"]),
                "y1": float(box["y1"]),
                "x2": float(box["x2"]),
                "y2": float(box["y2"]),
            }
        )

    return gt_boxes


def safe_div(num, den):
    return num / den if den else 0.0


def evaluate_image(sample_id, gt_boxes, pred_boxes, iou_threshold):
    """Greedy matching of predictions to ground-truth boxes per class."""
    image_counts = {
        "sample_id": sample_id,
        "gt_count": len(gt_boxes),
        "pred_count": len(pred_boxes),
        "true_positives": 0,
        "false_positives": 0,
        "false_negatives": 0,
    }

    class_counts = {
        cls: {"tp": 0, "fp": 0, "fn": 0}
        for cls in EVAL_CLASSES
    }

    match_rows = []

    for cls in EVAL_CLASSES:
        gt_cls = [g for g in gt_boxes if g["class_name"] == cls]
        pred_cls = [p for p in pred_boxes if p["class_name"] == cls]

        # Evaluate highest-confidence predictions first.
        pred_cls = sorted(pred_cls, key=lambda x: x["confidence"], reverse=True)

        matched_gt_indices = set()

        for pred in pred_cls:
            pred_box = [pred["x1"], pred["y1"], pred["x2"], pred["y2"]]

            best_iou = 0.0
            best_gt_idx = None

            for gt_idx, gt in enumerate(gt_cls):
                if gt_idx in matched_gt_indices:
                    continue

                gt_box = [gt["x1"], gt["y1"], gt["x2"], gt["y2"]]
                iou = compute_iou(pred_box, gt_box)

                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_threshold and best_gt_idx is not None:
                matched_gt_indices.add(best_gt_idx)

                image_counts["true_positives"] += 1
                class_counts[cls]["tp"] += 1

                match_rows.append(
                    {
                        "sample_id": sample_id,
                        "class_name": cls,
                        "match_type": "true_positive",
                        "confidence": pred["confidence"],
                        "iou": best_iou,
                    }
                )
            else:
                image_counts["false_positives"] += 1
                class_counts[cls]["fp"] += 1

                match_rows.append(
                    {
                        "sample_id": sample_id,
                        "class_name": cls,
                        "match_type": "false_positive",
                        "confidence": pred["confidence"],
                        "iou": best_iou,
                    }
                )

        missed = len(gt_cls) - len(matched_gt_indices)

        image_counts["false_negatives"] += missed
        class_counts[cls]["fn"] += missed

        for _ in range(missed):
            match_rows.append(
                {
                    "sample_id": sample_id,
                    "class_name": cls,
                    "match_type": "false_negative",
                    "confidence": None,
                    "iou": None,
                }
            )

    image_counts["precision"] = safe_div(
        image_counts["true_positives"],
        image_counts["true_positives"] + image_counts["false_positives"],
    )
    image_counts["recall"] = safe_div(
        image_counts["true_positives"],
        image_counts["true_positives"] + image_counts["false_negatives"],
    )

    return image_counts, class_counts, match_rows


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO predictions against BDD100K ground truth."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/bdd100k_sample_manifest.csv"),
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("results/yolo_baseline/yolo_predictions.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/yolo_baseline/evaluation"),
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
    )

    args = parser.parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    if not args.predictions.exists():
        raise FileNotFoundError(f"Predictions not found: {args.predictions}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.manifest)
    preds = pd.read_csv(args.predictions)

    # Keep only YOLO predictions for the classes we can fairly compare.
    preds = preds[preds["class_name"].isin(EVAL_CLASSES)].copy()

    image_metric_rows = []
    all_match_rows = []

    total_class_counts = {
        cls: {"tp": 0, "fp": 0, "fn": 0}
        for cls in EVAL_CLASSES
    }

    for _, row in manifest.iterrows():
        sample_id = row["sample_id"]
        label_path = Path(row["label_path"])

        gt_boxes = load_bdd_ground_truth(label_path)

        pred_rows = preds[preds["sample_id"] == sample_id]
        pred_boxes = []

        for _, p in pred_rows.iterrows():
            pred_boxes.append(
                {
                    "class_name": p["class_name"],
                    "confidence": float(p["confidence"]),
                    "x1": float(p["x1"]),
                    "y1": float(p["y1"]),
                    "x2": float(p["x2"]),
                    "y2": float(p["y2"]),
                }
            )

        image_counts, class_counts, match_rows = evaluate_image(
            sample_id=sample_id,
            gt_boxes=gt_boxes,
            pred_boxes=pred_boxes,
            iou_threshold=args.iou_threshold,
        )

        image_counts["weather"] = row.get("weather", "")
        image_counts["scene"] = row.get("scene", "")
        image_counts["time_of_day"] = row.get("time_of_day", "")
        image_counts["image_path"] = row.get("image_path", "")
        image_counts["label_path"] = row.get("label_path", "")

        image_metric_rows.append(image_counts)
        all_match_rows.extend(match_rows)

        for cls in EVAL_CLASSES:
            total_class_counts[cls]["tp"] += class_counts[cls]["tp"]
            total_class_counts[cls]["fp"] += class_counts[cls]["fp"]
            total_class_counts[cls]["fn"] += class_counts[cls]["fn"]

    image_metrics = pd.DataFrame(image_metric_rows)

    class_metric_rows = []
    for cls, counts in total_class_counts.items():
        tp = counts["tp"]
        fp = counts["fp"]
        fn = counts["fn"]

        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)

        class_metric_rows.append(
            {
                "class_name": cls,
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    class_metrics = pd.DataFrame(class_metric_rows).sort_values("class_name")
    match_details = pd.DataFrame(all_match_rows)

    # Scenario breakdowns.
    scenario_rows = []
    for scenario_col in ["time_of_day", "weather", "scene"]:
        for value, group in image_metrics.groupby(scenario_col):
            tp = int(group["true_positives"].sum())
            fp = int(group["false_positives"].sum())
            fn = int(group["false_negatives"].sum())

            precision = safe_div(tp, tp + fp)
            recall = safe_div(tp, tp + fn)
            f1 = safe_div(2 * precision * recall, precision + recall)

            scenario_rows.append(
                {
                    "scenario_type": scenario_col,
                    "scenario_value": value,
                    "num_images": len(group),
                    "true_positives": tp,
                    "false_positives": fp,
                    "false_negatives": fn,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }
            )

    scenario_metrics = pd.DataFrame(scenario_rows)

    # Failure candidates: prioritize images with many misses and false positives.
    failure_candidates = image_metrics.copy()
    failure_candidates["failure_score"] = (
        2 * failure_candidates["false_negatives"]
        + failure_candidates["false_positives"]
    )
    failure_candidates = failure_candidates.sort_values(
        "failure_score", ascending=False
    )

    image_metrics.to_csv(args.out_dir / "image_metrics.csv", index=False)
    class_metrics.to_csv(args.out_dir / "class_metrics.csv", index=False)
    scenario_metrics.to_csv(args.out_dir / "scenario_metrics.csv", index=False)
    match_details.to_csv(args.out_dir / "match_details.csv", index=False)
    failure_candidates.to_csv(args.out_dir / "failure_candidates.csv", index=False)

    total_tp = int(image_metrics["true_positives"].sum())
    total_fp = int(image_metrics["false_positives"].sum())
    total_fn = int(image_metrics["false_negatives"].sum())

    overall_precision = safe_div(total_tp, total_tp + total_fp)
    overall_recall = safe_div(total_tp, total_tp + total_fn)
    overall_f1 = safe_div(
        2 * overall_precision * overall_recall,
        overall_precision + overall_recall,
    )

    print("YOLO baseline evaluation complete.")
    print(f"IoU threshold: {args.iou_threshold}")
    print(f"Images evaluated: {len(image_metrics)}")
    print(f"Relevant eval classes: {', '.join(EVAL_CLASSES)}")
    print()
    print("Overall metrics:")
    print(f"  True positives:  {total_tp}")
    print(f"  False positives: {total_fp}")
    print(f"  False negatives: {total_fn}")
    print(f"  Precision:       {overall_precision:.3f}")
    print(f"  Recall:          {overall_recall:.3f}")
    print(f"  F1:              {overall_f1:.3f}")
    print()
    print("Class metrics:")
    print(class_metrics.to_string(index=False))
    print()
    print(f"Saved evaluation files to: {args.out_dir}")


if __name__ == "__main__":
    main()