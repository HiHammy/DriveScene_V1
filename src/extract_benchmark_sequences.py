import csv
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

SELECTION_CSV = Path(
    "results/benchmark/benchmark_selection.csv"
)

TRACKING_ZIP = Path(
    "data/bdd100k_source/downloads/images20-track-val-1.zip"
)

OUTPUT_ROOT = Path(
    "data/bdd100k_mot/bdd100k/images/track/val"
)

MANIFEST_CSV = Path(
    "results/benchmark/extraction_manifest.csv"
)

MAX_EXTRACT_BYTES = 5 * 1024**3
MIN_FREE_AFTER_EXTRACTION = 10 * 1024**3


def load_selected_sequences():
    with SELECTION_CSV.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    return rows, {
        row["sequence_name"] for row in rows
    }


def match_sequence(filename, selected_names):
    path = PurePosixPath(filename)

    for part in path.parts:
        if part in selected_names:
            return part

    for sequence_name in selected_names:
        if path.name.startswith(sequence_name + "-"):
            return sequence_name

    return None


def main():
    if not SELECTION_CSV.exists():
        raise FileNotFoundError(
            f"Selection CSV not found: {SELECTION_CSV}"
        )

    if not TRACKING_ZIP.exists():
        raise FileNotFoundError(
            f"Tracking ZIP not found: {TRACKING_ZIP}"
        )

    selection_rows, selected_names = load_selected_sequences()

    print(f"Selected sequences: {len(selected_names)}")
    print("Inspecting archive members...")

    selected_members = []
    sequence_counts = Counter()
    total_bytes = 0

    with ZipFile(TRACKING_ZIP) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue

            sequence_name = match_sequence(
                info.filename,
                selected_names,
            )

            if sequence_name is None:
                continue

            selected_members.append(
                (info, sequence_name)
            )
            sequence_counts[sequence_name] += 1
            total_bytes += info.file_size

        total_gib = total_bytes / 1024**3

        print(f"Files to extract: {len(selected_members):,}")
        print(f"Extraction size: {total_gib:.2f} GiB")

        missing = [
            name for name in selected_names
            if sequence_counts[name] == 0
        ]

        if missing:
            raise RuntimeError(
                "No archive files found for: "
                + ", ".join(sorted(missing))
            )

        if total_bytes > MAX_EXTRACT_BYTES:
            raise RuntimeError(
                "Extraction exceeds the 5 GiB hard cap."
            )

        disk = shutil.disk_usage(".")
        free_after = disk.free - total_bytes

        print(
            f"Current free space: "
            f"{disk.free / 1024**3:.2f} GiB"
        )
        print(
            f"Estimated free space afterward: "
            f"{free_after / 1024**3:.2f} GiB"
        )

        if free_after < MIN_FREE_AFTER_EXTRACTION:
            raise RuntimeError(
                "Extraction would leave less than "
                "10 GiB free. Nothing was extracted."
            )

        OUTPUT_ROOT.mkdir(
            parents=True,
            exist_ok=True,
        )

        extracted_rows = []
        skipped = 0

        print("\nExtracting selected sequences...")

        for index, (info, sequence_name) in enumerate(
            selected_members,
            start=1,
        ):
            source_name = PurePosixPath(
                info.filename
            ).name

            destination = (
                OUTPUT_ROOT
                / sequence_name
                / source_name
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            if (
                destination.exists()
                and destination.stat().st_size
                == info.file_size
            ):
                skipped += 1
            else:
                with archive.open(info) as source:
                    with destination.open("wb") as target:
                        shutil.copyfileobj(
                            source,
                            target,
                            length=1024 * 1024,
                        )

            extracted_rows.append(
                {
                    "sequence_name": sequence_name,
                    "filename": source_name,
                    "size_bytes": info.file_size,
                    "destination": str(destination),
                }
            )

            if (
                index % 250 == 0
                or index == len(selected_members)
            ):
                print(
                    f"Processed "
                    f"{index}/{len(selected_members)} files"
                )

    MANIFEST_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with MANIFEST_CSV.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "sequence_name",
                "filename",
                "size_bytes",
                "destination",
            ],
        )
        writer.writeheader()
        writer.writerows(extracted_rows)

    print("\nExtraction complete.")
    print(f"Sequences extracted: {len(selected_names)}")
    print(f"Files processed: {len(selected_members):,}")
    print(f"Existing files skipped: {skipped:,}")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"Manifest: {MANIFEST_CSV}")


if __name__ == "__main__":
    main()
