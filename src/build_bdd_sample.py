from pathlib import Path
import argparse
import csv
import json
import random
import shutil
from collections import Counter


def load_label_metadata(label_path: Path) -> dict:
    """Load one BDD100K per-image JSON label file and extract useful metadata."""
    with label_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    attributes = data.get("attributes", {}) or {}

    frames = data.get("frames", []) or []
    if frames:
        objects = frames[0].get("objects", []) or []
    else:
        objects = []

    categories = []
    box_count = 0

    for obj in objects:
        category = obj.get("category")
        if category:
            categories.append(category)
        if "box2d" in obj:
            box_count += 1

    return {
        "weather": attributes.get("weather", ""),
        "scene": attributes.get("scene", ""),
        "time_of_day": attributes.get("timeofday", ""),
        "num_objects": len(objects),
        "num_box2d_objects": box_count,
        "categories": "|".join(sorted(set(categories))),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Create a small matched BDD100K validation sample."
    )
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("data/bdd100k_source/images/100k/val"),
    )
    parser.add_argument(
        "--label-dir",
        type=Path,
        default=Path("data/bdd100k_source/labels/100k/val"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/bdd100k_sample"),
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("data/manifests/bdd100k_sample_manifest.csv"),
    )
    args = parser.parse_args()

    if not args.image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {args.image_dir}")

    if not args.label_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {args.label_dir}")

    images = {p.stem: p for p in args.image_dir.glob("*.jpg")}
    labels = {p.stem: p for p in args.label_dir.glob("*.json")}

    matched_ids = sorted(images.keys() & labels.keys())

    if len(matched_ids) == 0:
        raise RuntimeError("No matched image/label pairs found.")

    if args.num_samples > len(matched_ids):
        raise ValueError(
            f"Requested {args.num_samples} samples, but only {len(matched_ids)} matched pairs exist."
        )

    random.seed(args.seed)
    selected_ids = sorted(random.sample(matched_ids, args.num_samples))

    out_img_dir = args.out_dir / "images" / "val"
    out_label_dir = args.out_dir / "labels" / "detection"

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    weather_counter = Counter()
    scene_counter = Counter()
    time_counter = Counter()
    category_counter = Counter()

    for sample_id in selected_ids:
        src_img = images[sample_id]
        src_label = labels[sample_id]

        dst_img = out_img_dir / src_img.name
        dst_label = out_label_dir / src_label.name

        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_label, dst_label)

        meta = load_label_metadata(src_label)

        weather_counter[meta["weather"]] += 1
        scene_counter[meta["scene"]] += 1
        time_counter[meta["time_of_day"]] += 1

        for category in meta["categories"].split("|"):
            if category:
                category_counter[category] += 1

        rows.append({
            "sample_id": sample_id,
            "source": "bdd100k",
            "split": "val",
            "image_path": str(dst_img),
            "label_path": str(dst_label),
            "weather": meta["weather"],
            "scene": meta["scene"],
            "time_of_day": meta["time_of_day"],
            "num_objects": meta["num_objects"],
            "num_box2d_objects": meta["num_box2d_objects"],
            "categories": meta["categories"],
        })

    fieldnames = [
        "sample_id",
        "source",
        "split",
        "image_path",
        "label_path",
        "weather",
        "scene",
        "time_of_day",
        "num_objects",
        "num_box2d_objects",
        "categories",
    ]

    with args.manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("BDD100K sample created successfully.")
    print(f"Matched source pairs available: {len(matched_ids)}")
    print(f"Sample size: {len(rows)}")
    print(f"Images copied to: {out_img_dir}")
    print(f"Labels copied to: {out_label_dir}")
    print(f"Manifest written to: {args.manifest_path}")

    print("\nTime of day counts:")
    for k, v in time_counter.most_common():
        print(f"  {k}: {v}")

    print("\nWeather counts:")
    for k, v in weather_counter.most_common():
        print(f"  {k}: {v}")

    print("\nScene counts:")
    for k, v in scene_counter.most_common():
        print(f"  {k}: {v}")

    print("\nTop categories:")
    for k, v in category_counter.most_common(15):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
