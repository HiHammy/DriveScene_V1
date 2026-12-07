from pathlib import Path
import argparse
import json

import pandas as pd
from PIL import Image, ImageDraw


KEEP_CLASSES = {"car", "truck", "bus", "person", "bike", "motor", "traffic light"}


def draw_ground_truth(sample_id, image_dir, label_dir, out_dir):
    img_path = image_dir / f"{sample_id}.jpg"
    label_path = label_dir / f"{sample_id}.json"

    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    with open(label_path, "r") as f:
        data = json.load(f)

    count = 0

    for obj in data["frames"][0]["objects"]:
        cat = obj.get("category")
        box = obj.get("box2d")

        if cat not in KEEP_CLASSES or not box:
            continue

        count += 1
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]

        draw.rectangle([x1, y1, x2, y2], outline="lime", width=3)
        draw.text((x1, max(0, y1 - 12)), cat, fill="lime")

    out_path = out_dir / f"{sample_id}_ground_truth.jpg"
    img.save(out_path)

    return out_path, count


def draw_yolo_predictions(sample_id, image_dir, predictions_csv, out_dir):
    img_path = image_dir / f"{sample_id}.jpg"

    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    preds = pd.read_csv(predictions_csv)
    preds = preds[preds["sample_id"] == sample_id]

    count = 0

    for _, row in preds.iterrows():
        count += 1

        x1, y1, x2, y2 = row["x1"], row["y1"], row["x2"], row["y2"]
        label = f'{row["class_name"]} {row["confidence"]:.2f}'

        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1, max(0, y1 - 12)), label, fill="red")

    out_path = out_dir / f"{sample_id}_yolo_predictions.jpg"
    img.save(out_path)

    return out_path, count


def make_side_by_side(sample_id, gt_path, yolo_path, out_dir):
    gt = Image.open(gt_path).convert("RGB")
    yolo = Image.open(yolo_path).convert("RGB")

    width, height = gt.size
    combined = Image.new("RGB", (width * 2, height), "black")

    combined.paste(gt, (0, 0))
    combined.paste(yolo, (width, 0))

    out_path = out_dir / f"{sample_id}_comparison.jpg"
    combined.save(out_path)

    return out_path


def save_summary(sample_id, failure_csv, match_csv, out_dir):
    import pandas as pd
    from pathlib import Path

    out_dir = Path(out_dir)

    failures = pd.read_csv(failure_csv)
    matches = pd.read_csv(match_csv)

    row = failures[failures["sample_id"] == sample_id]
    if row.empty:
        print(f"No failure summary row found for {sample_id}")
        return

    row = row.iloc[0]
    sample_matches = matches[matches["sample_id"] == sample_id]

    tp = sample_matches[sample_matches["match_type"] == "true_positive"]
    fp = sample_matches[sample_matches["match_type"] == "false_positive"]
    fn = sample_matches[sample_matches["match_type"] == "false_negative"]

    lines = []
    lines.append(f"Sample ID: {sample_id}")
    lines.append(f"Scene: {row['scene']}")
    lines.append(f"Weather: {row['weather']}")
    lines.append(f"Time of day: {row['time_of_day']}")
    lines.append("")
    lines.append("Overall:")
    lines.append(f"  GT objects: {row['gt_count']}")
    lines.append(f"  YOLO predictions: {row['pred_count']}")
    lines.append(f"  True positives: {row['true_positives']}")
    lines.append(f"  False positives: {row['false_positives']}")
    lines.append(f"  False negatives: {row['false_negatives']}")
    lines.append(f"  Precision: {row['precision']:.3f}")
    lines.append(f"  Recall: {row['recall']:.3f}")
    lines.append("")

    lines.append("True positives by class:")
    for cls, cnt in tp["class_name"].value_counts().items():
        lines.append(f"  {cls}: {cnt}")
    lines.append("")

    lines.append("False negatives (missed objects) by class:")
    for cls, cnt in fn["class_name"].value_counts().items():
        lines.append(f"  {cls}: {cnt}")
    lines.append("")

    lines.append("False positives by class:")
    for cls, cnt in fp["class_name"].value_counts().items():
        lines.append(f"  {cls}: {cnt}")

    out_path = out_dir / f"{sample_id}_summary.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved summary to: {out_path}")





def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-id", required=True)
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("data/bdd100k_sample/images/val"),
    )
    parser.add_argument(
        "--label-dir",
        type=Path,
        default=Path("data/bdd100k_sample/labels/detection"),
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("results/yolov8s_conf_015/yolo_predictions.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/yolov8s_conf_015/failure_rendered"),
    )

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gt_path, gt_count = draw_ground_truth(
        args.sample_id,
        args.image_dir,
        args.label_dir,
        args.out_dir,
    )

    yolo_path, yolo_count = draw_yolo_predictions(
        args.sample_id,
        args.image_dir,
        args.predictions,
        args.out_dir,
    )

    comparison_path = make_side_by_side(
        args.sample_id,
        gt_path,
        yolo_path,
        args.out_dir,
    )

    save_summary(
        sample_id=args.sample_id,
        failure_csv="results/yolov8s_conf_015/evaluation/failure_candidates.csv",
        match_csv="results/yolov8s_conf_015/evaluation/match_details.csv",
        out_dir=args.out_dir,
    )

    print("Rendered failure case:", args.sample_id)
    print("Ground-truth boxes:", gt_count)
    print("YOLO prediction boxes:", yolo_count)
    print("Ground truth:", gt_path)
    print("YOLO predictions:", yolo_path)
    print("Comparison:", comparison_path)


if __name__ == "__main__":
    main()