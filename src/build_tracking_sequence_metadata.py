import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(
        description="Match BDD100K tracking sequences to scene metadata."
    )
    parser.add_argument(
        "--tracking-json",
        type=Path,
        default=Path(
            "data/bdd100k_source/downloads/"
            "bdd_box_track_val_cocofmt.json"
        ),
    )
    parser.add_argument(
        "--labels-zip",
        type=Path,
        default=Path(
            "data/bdd100k_source/downloads/"
            "bdd100k_labels.zip"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/benchmark/tracking_sequence_metadata.csv"
        ),
    )
    args = parser.parse_args()

    if not args.tracking_json.exists():
        raise FileNotFoundError(
            f"Tracking JSON not found: {args.tracking_json}"
        )

    if not args.labels_zip.exists():
        raise FileNotFoundError(
            f"Labels ZIP not found: {args.labels_zip}"
        )

    print("Loading tracking annotations...")
    with args.tracking_json.open("r", encoding="utf-8") as file:
        tracking_data = json.load(file)

    videos = tracking_data["videos"]
    images = tracking_data["images"]

    frame_counts = Counter(
        image["video_id"] for image in images
    )

    print(f"Tracking sequences found: {len(videos):,}")
    print("Opening label archive...")

    rows = []
    missing = []

    with ZipFile(args.labels_zip) as archive:
        print("Indexing JSON filenames inside label archive...")

        json_entries = {
            Path(name).name: name
            for name in archive.namelist()
            if name.lower().endswith(".json")
        }

        print(f"JSON files indexed: {len(json_entries):,}")
        print("Reading metadata for tracking sequences...")

        for index, video in enumerate(videos, start=1):
            sequence_name = video["name"]
            filename = f"{sequence_name}.json"
            archive_name = json_entries.get(filename)

            weather = ""
            scene = ""
            timeofday = ""

            if archive_name is None:
                missing.append(sequence_name)
            else:
                with archive.open(archive_name) as file:
                    metadata = json.load(file)

                attributes = metadata.get("attributes", {})
                weather = attributes.get("weather", "")
                scene = attributes.get("scene", "")
                timeofday = attributes.get("timeofday", "")

            rows.append(
                {
                    "video_id": video["id"],
                    "sequence_name": sequence_name,
                    "frame_count": frame_counts[video["id"]],
                    "weather": weather,
                    "scene": scene,
                    "timeofday": timeofday,
                }
            )

            if index % 25 == 0 or index == len(videos):
                print(f"Processed {index}/{len(videos)} sequences")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video_id",
                "sequence_name",
                "frame_count",
                "weather",
                "scene",
                "timeofday",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    weather_counts = Counter(row["weather"] for row in rows)
    scene_counts = Counter(row["scene"] for row in rows)
    time_counts = Counter(row["timeofday"] for row in rows)

    print("\nWeather:")
    for name, count in sorted(weather_counts.items()):
        print(f"  {name or 'missing'}: {count}")

    print("\nScene:")
    for name, count in sorted(scene_counts.items()):
        print(f"  {name or 'missing'}: {count}")

    print("\nTime of day:")
    for name, count in sorted(time_counts.items()):
        print(f"  {name or 'missing'}: {count}")

    print(f"\nMissing metadata records: {len(missing)}")
    print(f"CSV written to: {args.output}")


if __name__ == "__main__":
    main()
