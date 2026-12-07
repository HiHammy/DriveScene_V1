from pathlib import Path
import argparse
import csv
import json
import random

import cv2


BOX_CATEGORIES = {
    "car",
    "truck",
    "bus",
    "person",
    "rider",
    "bike",
    "motor",
    "traffic light",
    "traffic sign",
    "train",
}


def draw_label(image_path: Path, label_path: Path, out_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    with label_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data.get("frames", []) or []
    objects = frames[0].get("objects", []) if frames else []

    for obj in objects:
        category = obj.get("category", "")
        box = obj.get("box2d")

        if category not in BOX_CATEGORIES:
            continue

        if not box:
            continue

        x1 = int(round(box["x1"]))
        y1 = int(round(box["y1"]))
        x2 = int(round(box["x2"]))
        y2 = int(round(box["y2"]))

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            category,
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/bdd100k_sample_manifest.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/label_sanity_check"),
    )
    parser.add_argument("--num-images", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    random.seed(args.seed)
    selected = random.sample(rows, min(args.num_images, len(rows)))

    for row in selected:
        image_path = Path(row["image_path"])
        label_path = Path(row["label_path"])
        out_path = args.out_dir / f"{row['sample_id']}_boxes.jpg"
        draw_label(image_path, label_path, out_path)
        print(f"Wrote {out_path}")

    print(f"\nDone. Open this folder:")
    print(args.out_dir)


if __name__ == "__main__":
    main()
