from pathlib import Path
import argparse
import json

from PIL import Image, ImageDraw


LANE_CATEGORIES = {
    "lane/single white",
    "lane/double white",
    "lane/single yellow",
    "lane/double yellow",
    "lane/road curb",
    "lane/crosswalk",
}

AREA_CATEGORIES = {
    "area/drivable",
    "area/alternative",
}


def load_label(label_path):
    with open(label_path, "r") as f:
        return json.load(f)


def get_poly_items(poly2d):
    """
    BDD poly2d can appear in different shapes.

    Shape A:
        [[x, y, "L"], [x, y, "L"], [x, y, "C"]]

    Shape B:
        [{"vertices": [[x, y], [x, y], ...]}]

    This normalizes both into a list of polygon/polyline items.
    """
    if not poly2d:
        return []

    # Direct list of vertices: [[x, y, "L"], [x, y, "C"]]
    if isinstance(poly2d, list) and poly2d and isinstance(poly2d[0], list):
        return [poly2d]

    # List of polygon dictionaries
    if isinstance(poly2d, list):
        return poly2d

    # Single polygon dictionary
    if isinstance(poly2d, dict):
        return [poly2d]

    return []


def extract_vertices(poly):
    """
    Supports:
        {"vertices": [[x, y], [x, y], ...]}
        [[x, y, "L"], [x, y, "C"], ...]
        [[x, y], [x, y], ...]
    """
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

        x, y = v[0], v[1]
        points.append((float(x), float(y)))

    return points


def draw_polyline(draw, vertices, color, width=4):
    points = clean_points(vertices)

    if len(points) < 2:
        return False

    draw.line(points, fill=color, width=width)
    return True


def draw_polygon(draw, vertices, fill, outline):
    points = clean_points(vertices)

    if len(points) < 3:
        return False

    draw.polygon(points, fill=fill, outline=outline)
    return True


def visualize_lanes_and_drivable(sample_id, image_dir, label_dir, out_dir):
    image_path = image_dir / f"{sample_id}.jpg"
    label_path = label_dir / f"{sample_id}.json"

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not label_path.exists():
        raise FileNotFoundError(f"Label not found: {label_path}")

    image = Image.open(image_path).convert("RGB")

    data = load_label(label_path)
    objects = data["frames"][0]["objects"]

    lane_count = 0
    drivable_count = 0

    # Transparent overlay for drivable areas.
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)

    # First draw drivable/alternative areas.
    for obj in objects:
        category = obj.get("category")

        if category not in AREA_CATEGORIES:
            continue

        poly_items = get_poly_items(obj.get("poly2d"))

        for poly in poly_items:
            vertices = extract_vertices(poly)

            if category == "area/drivable":
                fill = (0, 120, 255, 70)       # transparent blue
                outline = (0, 120, 255, 180)
            else:
                fill = (180, 0, 255, 70)       # transparent purple
                outline = (180, 0, 255, 180)

            drew = draw_polygon(
                overlay_draw,
                vertices,
                fill=fill,
                outline=outline,
            )

            if drew:
                drivable_count += 1

    # Composite drivable overlay onto image.
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    line_draw = ImageDraw.Draw(image)

    # Then draw lane markings on top.
    for obj in objects:
        category = obj.get("category")

        if category not in LANE_CATEGORIES:
            continue

        poly_items = get_poly_items(obj.get("poly2d"))

        for poly in poly_items:
            vertices = extract_vertices(poly)

            if "yellow" in category:
                color = "yellow"
            elif "white" in category:
                color = "cyan"
            elif "curb" in category:
                color = "orange"
            elif "crosswalk" in category:
                color = "magenta"
            else:
                color = "lime"

            drew = draw_polyline(
                line_draw,
                vertices,
                color=color,
                width=4,
            )

            if drew:
                lane_count += 1

                points = clean_points(vertices)
                if points:
                    x, y = points[0]
                    line_draw.text(
                        (x, max(0, y - 12)),
                        category,
                        fill=color,
                    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sample_id}_lanes_drivable.jpg"
    image.save(out_path)

    print("Rendered lane/drivable visualization:", sample_id)
    print("Lane polylines:", lane_count)
    print("Drivable/area polygons:", drivable_count)
    print("Saved:", out_path)

    return out_path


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
        "--out-dir",
        type=Path,
        default=Path("results/bdd_lanes_drivable"),
    )

    args = parser.parse_args()

    visualize_lanes_and_drivable(
        sample_id=args.sample_id,
        image_dir=args.image_dir,
        label_dir=args.label_dir,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()