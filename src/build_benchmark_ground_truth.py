import csv
import json
from collections import defaultdict
from pathlib import Path

TRACKING_JSON = Path(
    "data/bdd100k_source/downloads/"
    "bdd_box_track_val_cocofmt.json"
)

SELECTION_CSV = Path(
    "results/benchmark/benchmark_selection.csv"
)

OUTPUT_ROOT = Path(
    "results/benchmark/ground_truth"
)


def main():
    print("Reading benchmark selection...")

    with SELECTION_CSV.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        selected_rows = list(csv.DictReader(file))

    selected_names = {
        row["sequence_name"] for row in selected_rows
    }

    print(f"Selected sequences: {len(selected_names)}")
    print("Loading BDD100K tracking annotations...")

    with TRACKING_JSON.open(
        "r", encoding="utf-8"
    ) as file:
        data = json.load(file)

    category_names = {
        category["id"]: category["name"]
        for category in data["categories"]
    }

    video_id_to_name = {
        video["id"]: video["name"]
        for video in data["videos"]
        if video["name"] in selected_names
    }

    selected_video_ids = set(video_id_to_name)

    image_lookup = {}

    for image in data["images"]:
        if image["video_id"] not in selected_video_ids:
            continue

        sequence_name = video_id_to_name[
            image["video_id"]
        ]

        image_lookup[image["id"]] = {
            "sequence_id": sequence_name,
            "frame_position": image["frame_id"] + 1,
            "bdd_frame_id": image["frame_id"],
            "frame_filename": Path(
                image["file_name"]
            ).name,
            "image_id": image["id"],
        }

    print(
        f"Selected images indexed: "
        f"{len(image_lookup):,}"
    )

    rows_by_sequence = defaultdict(list)

    for annotation in data["annotations"]:
        image_info = image_lookup.get(
            annotation["image_id"]
        )

        if image_info is None:
            continue

        if annotation.get("ignore", 0) != 0:
            continue

        if annotation.get("iscrowd", 0) != 0:
            continue

        x, y, width, height = annotation["bbox"]

        category_id = annotation["category_id"]

        rows_by_sequence[
            image_info["sequence_id"]
        ].append(
            {
                **image_info,
                "gt_track_id": annotation[
                    "instance_id"
                ],
                "category_id": category_id,
                "category_name": category_names.get(
                    category_id,
                    "unknown",
                ),
                "x1": x,
                "y1": y,
                "x2": x + width,
                "y2": y + height,
                "width": width,
                "height": height,
            }
        )

    fieldnames = [
        "sequence_id",
        "frame_position",
        "bdd_frame_id",
        "frame_filename",
        "image_id",
        "gt_track_id",
        "category_id",
        "category_name",
        "x1",
        "y1",
        "x2",
        "y2",
        "width",
        "height",
    ]

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nWriting ground-truth CSV files...")

    total_rows = 0

    for selected_row in selected_rows:
        sequence_name = selected_row["sequence_name"]
        rows = rows_by_sequence[sequence_name]

        rows.sort(
            key=lambda row: (
                row["frame_position"],
                row["gt_track_id"],
            )
        )

        output_dir = OUTPUT_ROOT / sequence_name
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            output_dir / "ground_truth_tracks.csv"
        )

        with output_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            writer.writerows(rows)

        frame_count = len(
            {
                row["frame_position"]
                for row in rows
            }
        )

        track_count = len(
            {
                row["gt_track_id"]
                for row in rows
            }
        )

        print(
            f"{sequence_name}: "
            f"{len(rows):,} boxes, "
            f"{track_count:,} tracks, "
            f"{frame_count:,} labeled frames"
        )

        total_rows += len(rows)

    missing = selected_names - set(rows_by_sequence)

    print("\nGround-truth generation complete.")
    print(f"Sequences written: {len(rows_by_sequence)}")
    print(f"Total boxes written: {total_rows:,}")
    print(f"Missing sequences: {len(missing)}")
    print(f"Output root: {OUTPUT_ROOT}")

    if missing:
        print("Missing:")
        for name in sorted(missing):
            print(f"  {name}")


if __name__ == "__main__":
    main()
