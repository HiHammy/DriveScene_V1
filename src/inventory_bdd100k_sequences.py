#!/usr/bin/env python3
"""
Inventory BDD100K assets available in the local DriveScene project.

This script searches for:

- Video files
- Directories containing extracted image sequences
- JSON metadata files
- Scene, weather, and time-of-day attributes
- Possible sequence identifiers

It does not select benchmark sequences yet. Its purpose is to determine what
sequence-level data is actually available before building the stress-test set.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def load_json(json_path: Path) -> Any:
    """Load a JSON file with a useful error message."""

    try:
        with json_path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {json_path}: line {error.lineno}, "
            f"column {error.colno}"
        ) from error


def extract_records(data: Any) -> list[dict[str, Any]]:
    """
    Extract records from common BDD100K-style JSON layouts.

    BDD100K metadata may appear as:

    - A top-level list of image/video records
    - A dictionary containing a list under keys such as:
      frames, images, videos, labels, or data
    """

    if isinstance(data, list):
        return [record for record in data if isinstance(record, dict)]

    if isinstance(data, dict):
        possible_keys = (
            "frames",
            "images",
            "videos",
            "labels",
            "data",
        )

        for key in possible_keys:
            value = data.get(key)

            if isinstance(value, list):
                return [
                    record
                    for record in value
                    if isinstance(record, dict)
                ]

    return []


def find_files(
    root: Path,
    extensions: set[str],
) -> list[Path]:
    """Recursively find files matching any supplied extension."""

    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )


def find_possible_frame_sequences(
    root: Path,
    minimum_frames: int,
) -> list[dict[str, Any]]:
    """
    Find directories that may represent extracted video sequences.

    Any directory containing at least `minimum_frames` image files is reported
    as a possible frame sequence.
    """

    image_counts: Counter[Path] = Counter()

    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_counts[path.parent] += 1

    possible_sequences = []

    for directory, image_count in image_counts.items():
        if image_count >= minimum_frames:
            possible_sequences.append(
                {
                    "directory": str(directory),
                    "image_count": image_count,
                }
            )

    possible_sequences.sort(
        key=lambda item: item["image_count"],
        reverse=True,
    )

    return possible_sequences


def get_record_name(record: dict[str, Any]) -> str | None:
    """Return a filename or record identifier when available."""

    possible_keys = (
        "name",
        "file_name",
        "filename",
        "videoName",
        "video_name",
        "sequence",
        "sequence_id",
        "id",
    )

    for key in possible_keys:
        value = record.get(key)

        if value is not None:
            return str(value)

    return None


def summarize_metadata_file(
    json_path: Path,
) -> dict[str, Any]:
    """Summarize useful BDD100K metadata fields from one JSON file."""

    try:
        data = load_json(json_path)
        records = extract_records(data)

    except Exception as error:
        return {
            "path": str(json_path),
            "error": f"{type(error).__name__}: {error}",
        }

    time_of_day_counts: Counter[str] = Counter()
    weather_counts: Counter[str] = Counter()
    scene_counts: Counter[str] = Counter()
    sequence_field_counts: Counter[str] = Counter()

    sample_names: list[str] = []

    sequence_keys = (
        "videoName",
        "video_name",
        "sequence",
        "sequence_id",
        "video",
    )

    for record in records:
        attributes = record.get("attributes", {})

        if not isinstance(attributes, dict):
            attributes = {}

        time_of_day = attributes.get("timeofday")
        weather = attributes.get("weather")
        scene = attributes.get("scene")

        if time_of_day is not None:
            time_of_day_counts[str(time_of_day)] += 1

        if weather is not None:
            weather_counts[str(weather)] += 1

        if scene is not None:
            scene_counts[str(scene)] += 1

        for key in sequence_keys:
            if record.get(key) is not None:
                sequence_field_counts[key] += 1

        record_name = get_record_name(record)

        if record_name and len(sample_names) < 10:
            sample_names.append(record_name)

    return {
        "path": str(json_path),
        "record_count": len(records),
        "time_of_day_counts": dict(
            time_of_day_counts.most_common()
        ),
        "weather_counts": dict(
            weather_counts.most_common()
        ),
        "scene_counts": dict(
            scene_counts.most_common()
        ),
        "sequence_fields_found": dict(
            sequence_field_counts.most_common()
        ),
        "sample_record_names": sample_names,
    }


def print_counter_summary(
    title: str,
    counter: Counter[str],
) -> None:
    """Print an aligned counter summary."""

    print(f"\n{title}")

    if not counter:
        print("  None found")
        return

    for key, count in counter.most_common():
        print(f"  {key:<25} {count}")


def combine_metadata_counts(
    summaries: list[dict[str, Any]],
    field: str,
) -> Counter[str]:
    """Combine one metadata count field across inspected JSON files."""

    combined: Counter[str] = Counter()

    for summary in summaries:
        values = summary.get(field, {})

        if isinstance(values, dict):
            combined.update(
                {
                    str(key): int(value)
                    for key, value in values.items()
                }
            )

    return combined


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Inventory local BDD100K videos, frame sequences, "
            "and metadata."
        )
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help=(
            "Root directory containing the local BDD100K or "
            "DriveScene dataset."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/benchmark/sequence_inventory.json"
        ),
        help="Path for the generated inventory JSON report.",
    )

    parser.add_argument(
        "--minimum-sequence-frames",
        type=int,
        default=10,
        help=(
            "Minimum images required for a directory to be "
            "reported as a possible extracted sequence."
        ),
    )

    parser.add_argument(
        "--max-json-files",
        type=int,
        default=100,
        help=(
            "Maximum number of JSON metadata files to inspect."
        ),
    )

    args = parser.parse_args()

    data_root = args.data_root.expanduser().resolve()
    output_path = args.output.expanduser()

    if not data_root.exists():
        raise FileNotFoundError(
            f"Data root does not exist: {data_root}"
        )

    if not data_root.is_dir():
        raise NotADirectoryError(
            f"Data root is not a directory: {data_root}"
        )

    print("Scanning dataset...")
    print(f"Data root: {data_root}")

    video_files = find_files(
        data_root,
        VIDEO_EXTENSIONS,
    )

    possible_frame_sequences = find_possible_frame_sequences(
        data_root,
        minimum_frames=args.minimum_sequence_frames,
    )

    all_json_files = sorted(data_root.rglob("*.json"))
    inspected_json_files = all_json_files[: args.max_json_files]

    metadata_summaries = [
        summarize_metadata_file(json_path)
        for json_path in inspected_json_files
    ]

    time_of_day_counts = combine_metadata_counts(
        metadata_summaries,
        "time_of_day_counts",
    )

    weather_counts = combine_metadata_counts(
        metadata_summaries,
        "weather_counts",
    )

    scene_counts = combine_metadata_counts(
        metadata_summaries,
        "scene_counts",
    )

    report = {
        "data_root": str(data_root),
        "video_count": len(video_files),
        "videos": [
            str(path)
            for path in video_files
        ],
        "possible_frame_sequence_count": len(
            possible_frame_sequences
        ),
        "possible_frame_sequences": possible_frame_sequences,
        "json_file_count": len(all_json_files),
        "json_files_inspected": len(inspected_json_files),
        "metadata_summaries": metadata_summaries,
        "combined_metadata_counts": {
            "time_of_day": dict(
                time_of_day_counts.most_common()
            ),
            "weather": dict(
                weather_counts.most_common()
            ),
            "scene": dict(
                scene_counts.most_common()
            ),
        },
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    print("\nBDD100K Sequence Inventory")
    print("=" * 40)
    print(f"Video files found: {len(video_files)}")
    print(
        "Possible extracted-frame sequences: "
        f"{len(possible_frame_sequences)}"
    )
    print(f"JSON files found: {len(all_json_files)}")
    print(
        f"JSON files inspected: {len(inspected_json_files)}"
    )

    print_counter_summary(
        "Time of day",
        time_of_day_counts,
    )

    print_counter_summary(
        "Weather",
        weather_counts,
    )

    print_counter_summary(
        "Scene type",
        scene_counts,
    )

    print(f"\nInventory written to:\n  {output_path}")

    if not video_files and not possible_frame_sequences:
        print(
            "\nWARNING: No sequence-level assets were found."
        )
        print(
            "The available data may contain isolated BDD100K "
            "images rather than complete video sequences."
        )

    if not time_of_day_counts and not weather_counts and not scene_counts:
        print(
            "\nWARNING: No scene/weather/time metadata was found "
            "in the inspected JSON files."
        )


if __name__ == "__main__":
    main()