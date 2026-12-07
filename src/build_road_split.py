from pathlib import Path
import argparse
import csv
import random


def build_manifest(
    image_dir: Path,
    mask_dir: Path,
    output_path: Path,
    train_fraction: float,
    seed: int,
):
    rows = []

    for mask_path in sorted(mask_dir.glob("*_road_mask.png")):
        sample_id = mask_path.name.replace("_road_mask.png", "")
        image_path = image_dir / f"{sample_id}.jpg"

        if not image_path.exists():
            print(f"Skipping missing image: {image_path}")
            continue

        rows.append(
            {
                "sample_id": sample_id,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
            }
        )

    if not rows:
        raise RuntimeError("No matching image-mask pairs were found.")

    random.Random(seed).shuffle(rows)

    split_index = int(len(rows) * train_fraction)

    for index, row in enumerate(rows):
        row["split"] = "train" if index < split_index else "val"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "image_path",
                "mask_path",
                "split",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    train_count = sum(row["split"] == "train" for row in rows)
    val_count = sum(row["split"] == "val" for row in rows)

    print("Total pairs:", len(rows))
    print("Train pairs:", train_count)
    print("Validation pairs:", val_count)
    print("Random seed:", seed)
    print("Saved:", output_path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("data/bdd100k_sample/images/val"),
    )
    parser.add_argument(
        "--mask-dir",
        type=Path,
        default=Path("data/bdd100k_sample/masks/road"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifests/road_segmentation_manifest.csv"),
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.80,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    build_manifest(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        output_path=args.output,
        train_fraction=args.train_fraction,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()