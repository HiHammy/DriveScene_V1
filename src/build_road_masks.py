from pathlib import Path
import argparse
import json
import csv

import numpy as np
from PIL import Image, ImageDraw


# Mask class values:
# 0 = background
# 1 = drivable area
# 2 = alternative area
# 3 = lane marking


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def get_poly_items(poly2d):
    """
    BDD poly2d can appear as:
        [[x, y, "L"], [x, y, "C"], ...]
    or:
        [{"vertices": [[x, y], [x, y], ...]}]
    """
    if not poly2d:
        return []

    if isinstance(poly2d, list) and poly2d and isinstance(poly2d[0], list):
        return [poly2d]

    if isinstance(poly2d, list):
        return poly2d

    if isinstance(poly2d, dict):
        return [poly2d]

    return []


def extract_vertices(poly):
    if isinstance(poly, dict):
        return poly.get("vertices", [])

    if isinstance(poly, list):
        return poly

    return []


def clean_points(vertices):
    points = []

    for v in vertices:
        if not isinstance(v, (list, tuple)) or len(v) < 2:
            continue

        x = float(v[0])
        y = float(v[1])
        points.append((x, y))

    return points


def build_mask_for_sample(image_path, label_path, lane_width):
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    # Grayscale mask. Each pixel stores class ID.
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    data = load_json(label_path)
    objects = data["frames"][0]["objects"]

    drivable_count = 0
    alternative_count = 0
    lane_count = 0

    # Draw road areas first.
    for obj in objects:
        category = obj.get("category", "")
        poly_items = get_poly_items(obj.get("poly2d"))

        if not poly_items:
            continue

        if category == "area/drivable":
            class_value = 1
        elif category == "area/alternative":
            class_value = 2
        else:
            continue

        for poly in poly_items:
            vertices = extract_vertices(poly)
            points = clean_points(vertices)

            if len(points) >= 3:
                draw.polygon(points, fill=class_value)

                if class_value == 1:
                    drivable_count += 1
                elif class_value == 2:
                    alternative_count += 1

    # Draw lanes on top.
    for obj in objects:
        category = obj.get("category", "")
        poly_items = get_poly_items(obj.get("poly2d"))

        if not poly_items:
            continue

        if not category.startswith("lane/"):
            continue

        for poly in poly_items:
            vertices = extract_vertices(poly)
            points = clean_points(vertices)

            if len(points) >= 2:
                draw.line(points, fill=3, width=lane_width)
                lane_count += 1

    return mask, {
        "drivable_polygons": drivable_count,
        "alternative_polygons": alternative_count,
        "lane_polylines": lane_count,
    }


def colorize_mask(mask):
    """
    Converts grayscale class mask into RGB preview.
    """
    arr = np.array(mask)

    color = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)

    # 0 background = black
    color[arr == 1] = [0, 120, 255]      # drivable = blue
    color[arr == 2] = [180, 0, 255]      # alternative = purple
    color[arr == 3] = [255, 255, 0]      # lanes = yellow

    return Image.fromarray(color)


def make_overlay(image_path, mask):
    image = Image.open(image_path).convert("RGB")
    color_mask = colorize_mask(mask).convert("RGBA")

    # Make black background transparent in preview mask.
    arr = np.array(color_mask)
    alpha = np.where(np.any(arr[:, :, :3] > 0, axis=2), 120, 0)
    arr[:, :, 3] = alpha
    color_mask = Image.fromarray(arr)

    overlay = Image.alpha_composite(image.convert("RGBA"), color_mask)
    return overlay.convert("RGB")


def main():
    parser = argparse.ArgumentParser()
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
        "--mask-dir",
        type=Path,
        default=Path("data/bdd100k_sample/masks/road"),
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=Path("results/road_mask_previews"),
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("results/road_mask_summary.csv"),
    )
    parser.add_argument(
        "--lane-width",
        type=int,
        default=6,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for quick testing.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Save color preview overlays.",
    )

    args = parser.parse_args()

    args.mask_dir.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)

    label_paths = sorted(args.label_dir.glob("*.json"))

    if args.limit is not None:
        label_paths = label_paths[: args.limit]

    rows = []

    for idx, label_path in enumerate(label_paths, start=1):
        sample_id = label_path.stem
        image_path = args.image_dir / f"{sample_id}.jpg"

        if not image_path.exists():
            print(f"Skipping missing image: {image_path}")
            continue

        mask, counts = build_mask_for_sample(
            image_path=image_path,
            label_path=label_path,
            lane_width=args.lane_width,
        )

        mask_path = args.mask_dir / f"{sample_id}_road_mask.png"
        mask.save(mask_path)

        unique_values = sorted(np.unique(np.array(mask)).tolist())

        row = {
            "sample_id": sample_id,
            "mask_path": str(mask_path),
            "unique_values": unique_values,
            **counts,
        }
        rows.append(row)

        if args.preview:
            overlay = make_overlay(image_path, mask)
            preview_path = args.preview_dir / f"{sample_id}_road_mask_overlay.jpg"
            overlay.save(preview_path)

        print(
            f"[{idx}/{len(label_paths)}] {sample_id} "
            f"lanes={counts['lane_polylines']} "
            f"drivable={counts['drivable_polygons']} "
            f"alternative={counts['alternative_polygons']} "
            f"values={unique_values}"
        )

    with open(args.summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "mask_path",
                "unique_values",
                "drivable_polygons",
                "alternative_polygons",
                "lane_polylines",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nDone.")
    print("Masks saved to:", args.mask_dir)
    print("Summary saved to:", args.summary_csv)

    if args.preview:
        print("Previews saved to:", args.preview_dir)


if __name__ == "__main__":
    main()