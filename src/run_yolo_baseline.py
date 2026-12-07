from pathlib import Path
import argparse
import csv
import pandas as pd
import cv2
import torch
from ultralytics import YOLO


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def main():
    parser = argparse.ArgumentParser(
        description="Run YOLO baseline inference on the BDD100K sample."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/bdd100k_sample_manifest.csv"),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Ultralytics model name or local weight path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/yolo_baseline"),
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--save-annotated-limit",
        type=int,
        default=25,
        help="Number of annotated prediction images to save.",
    )
    args = parser.parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    device = choose_device(args.device)

    print(f"Loading model: {args.model}")
    print(f"Using device: {device}")

    model = YOLO(args.model)

    df = pd.read_csv(args.manifest)

    pred_dir = args.out_dir / "predictions"
    ann_dir = args.out_dir / "annotated"
    pred_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    pred_csv = args.out_dir / "yolo_predictions.csv"

    rows = []

    for i, row in df.iterrows():
        sample_id = row["sample_id"]
        image_path = Path(row["image_path"])

        if not image_path.exists():
            print(f"WARNING: missing image {image_path}")
            continue

        results = model.predict(
            source=str(image_path),
            imgsz=args.imgsz,
            conf=args.conf,
            device=device,
            verbose=False,
        )

        result = results[0]
        names = result.names

        if result.boxes is not None:
            for box in result.boxes:
                xyxy = box.xyxy[0].tolist()
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                cls_name = names.get(cls_id, str(cls_id))

                rows.append({
                    "sample_id": sample_id,
                    "image_path": str(image_path),
                    "model": args.model,
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": conf,
                    "x1": xyxy[0],
                    "y1": xyxy[1],
                    "x2": xyxy[2],
                    "y2": xyxy[3],
                })

        if i < args.save_annotated_limit:
            plotted = result.plot()
            out_path = ann_dir / f"{sample_id}_yolo.jpg"
            cv2.imwrite(str(out_path), plotted)

        if (i + 1) % 25 == 0:
            print(f"Processed {i + 1}/{len(df)} images")

    with pred_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "sample_id",
            "image_path",
            "model",
            "class_id",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nYOLO baseline inference complete.")
    print(f"Images processed: {len(df)}")
    print(f"Predictions saved: {len(rows)}")
    print(f"Prediction CSV: {pred_csv}")
    print(f"Annotated examples: {ann_dir}")


if __name__ == "__main__":
    main()
