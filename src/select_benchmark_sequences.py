import csv
import random
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

METADATA_CSV = Path(
    "results/benchmark/tracking_sequence_metadata.csv"
)
TRACKING_ZIP = Path(
    "data/bdd100k_source/downloads/images20-track-val-1.zip"
)
OUTPUT_CSV = Path(
    "results/benchmark/benchmark_selection.csv"
)

SEED = 42
CLIPS_PER_CATEGORY = 2
MAX_EXTRACTED_BYTES = 5 * 1024**3


def load_rows(path):
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def main():
    rows = load_rows(METADATA_CSV)
    rng = random.Random(SEED)

    normal_weather = {"clear", "overcast", "partly cloudy"}

    categories = [
        (
            "rainy",
            lambda row: row["weather"] == "rainy",
        ),
        (
            "snowy",
            lambda row: row["weather"] == "snowy",
        ),
        (
            "night",
            lambda row: (
                row["timeofday"] == "night"
                and row["weather"] in normal_weather
            ),
        ),
        (
            "highway_day",
            lambda row: (
                row["scene"] == "highway"
                and row["timeofday"] == "daytime"
                and row["weather"] in normal_weather
            ),
        ),
        (
            "residential_day",
            lambda row: (
                row["scene"] == "residential"
                and row["timeofday"] == "daytime"
                and row["weather"] in normal_weather
            ),
        ),
        (
            "city_day",
            lambda row: (
                row["scene"] == "city street"
                and row["timeofday"] == "daytime"
                and row["weather"] in normal_weather
            ),
        ),
    ]

    selected = []
    selected_names = set()

    for category, condition in categories:
        candidates = [
            row for row in rows
            if condition(row)
            and row["sequence_name"] not in selected_names
        ]

        rng.shuffle(candidates)
        picks = candidates[:CLIPS_PER_CATEGORY]

        if len(picks) < CLIPS_PER_CATEGORY:
            raise RuntimeError(
                f"Only {len(picks)} candidates found for {category}"
            )

        for row in picks:
            row = dict(row)
            row["benchmark_category"] = category
            selected.append(row)
            selected_names.add(row["sequence_name"])

    size_stats = {
        name: {
            "archive_files": 0,
            "compressed_bytes": 0,
            "uncompressed_bytes": 0,
        }
        for name in selected_names
    }

    print("Inspecting selected clips inside tracking ZIP...")

    with ZipFile(TRACKING_ZIP) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue

            path = PurePosixPath(info.filename)
            matched_name = None

            for part in path.parts:
                if part in selected_names:
                    matched_name = part
                    break

            if matched_name is None:
                for sequence_name in selected_names:
                    if path.name.startswith(sequence_name + "-"):
                        matched_name = sequence_name
                        break

            if matched_name is not None:
                stats = size_stats[matched_name]
                stats["archive_files"] += 1
                stats["compressed_bytes"] += info.compress_size
                stats["uncompressed_bytes"] += info.file_size

    for row in selected:
        stats = size_stats[row["sequence_name"]]
        row["archive_files"] = stats["archive_files"]
        row["compressed_mib"] = round(
            stats["compressed_bytes"] / 1024**2, 2
        )
        row["uncompressed_mib"] = round(
            stats["uncompressed_bytes"] / 1024**2, 2
        )

    total_uncompressed = sum(
        stats["uncompressed_bytes"]
        for stats in size_stats.values()
    )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "benchmark_category",
        "video_id",
        "sequence_name",
        "frame_count",
        "weather",
        "scene",
        "timeofday",
        "archive_files",
        "compressed_mib",
        "uncompressed_mib",
    ]

    with OUTPUT_CSV.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)

    print("\nSelected benchmark clips")
    print("=" * 72)

    for row in selected:
        print(
            f"{row['benchmark_category']:16} "
            f"{row['sequence_name']}  "
            f"{row['weather']}, {row['scene']}, "
            f"{row['timeofday']}  "
            f"{row['uncompressed_mib']} MiB"
        )

    total_gib = total_uncompressed / 1024**3

    print(f"\nSelected clips: {len(selected)}")
    print(f"Estimated extracted size: {total_gib:.2f} GiB")
    print(f"Hard storage cap: {MAX_EXTRACTED_BYTES / 1024**3:.2f} GiB")
    print(f"Selection written to: {OUTPUT_CSV}")

    if total_uncompressed > MAX_EXTRACTED_BYTES:
        print("\nSTOP: Selection exceeds the 5 GiB storage cap.")
    else:
        print("\nSAFE: Selection is below the 5 GiB storage cap.")
        print("No files have been extracted.")


if __name__ == "__main__":
    main()
