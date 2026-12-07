import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare raw YOLO true-positive matches with "
            "YOLO+ByteTrack true-positive matches."
        )
    )

    parser.add_argument(
        "--raw-matches",
        required=True,
    )

    parser.add_argument(
        "--tracked-matches",
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    return parser.parse_args()


def read_rows(path):
    with Path(path).open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def confidence_bucket(confidence):
    if confidence < 0.20:
        return "0.15-0.20"
    if confidence < 0.25:
        return "0.20-0.25"
    if confidence < 0.50:
        return "0.25-0.50"
    if confidence < 0.75:
        return "0.50-0.75"
    return "0.75-1.00"


def streak_bucket(length):
    if length == 1:
        return "1_frame"
    if length == 2:
        return "2_frames"
    if length <= 5:
        return "3_to_5_frames"
    if length <= 10:
        return "6_to_10_frames"
    return "11_plus_frames"


def write_csv(path, rows, fieldnames):
    with Path(path).open(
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


def summarize(rows, group_key):
    grouped = defaultdict(list)

    for row in rows:
        grouped[row[group_key]].append(row)

    output = []

    for group_name, group_rows in sorted(grouped.items()):
        total = len(group_rows)
        survived = sum(
            row["survived_bytetrack"] == 1
            for row in group_rows
        )
        lost = total - survived

        output.append(
            {
                group_key: group_name,
                "raw_true_positives": total,
                "survived_bytetrack": survived,
                "lost_after_bytetrack": lost,
                "survival_rate": (
                    survived / total if total else 0.0
                ),
            }
        )

    return output


def main():
    args = parse_args()

    raw_rows = read_rows(args.raw_matches)
    tracked_rows = read_rows(args.tracked_matches)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    tracked_keys = {
        (
            int(row["frame_position"]),
            int(row["gt_track_id"]),
            row["class_name"].strip().lower(),
        )
        for row in tracked_rows
    }

    frames_by_track = defaultdict(set)

    for row in raw_rows:
        key = (
            int(row["gt_track_id"]),
            row["class_name"].strip().lower(),
        )
        frames_by_track[key].add(
            int(row["frame_position"])
        )

    streak_info = {}

    for track_key, frames in frames_by_track.items():
        sorted_frames = sorted(frames)

        current_streak = []

        def save_streak(streak):
            length = len(streak)

            for position, frame in enumerate(
                streak,
                start=1,
            ):
                streak_info[
                    (track_key, frame)
                ] = {
                    "streak_length": length,
                    "streak_position": position,
                }

        for frame in sorted_frames:
            if (
                current_streak
                and frame != current_streak[-1] + 1
            ):
                save_streak(current_streak)
                current_streak = []

            current_streak.append(frame)

        if current_streak:
            save_streak(current_streak)

    detailed_rows = []

    for row in raw_rows:
        frame_position = int(row["frame_position"])
        gt_track_id = int(row["gt_track_id"])
        class_name = row["class_name"].strip().lower()
        confidence = float(row["confidence"])

        track_key = (
            gt_track_id,
            class_name,
        )

        match_key = (
            frame_position,
            gt_track_id,
            class_name,
        )

        info = streak_info[
            (track_key, frame_position)
        ]

        streak_length = info["streak_length"]
        streak_position = info["streak_position"]

        if streak_length == 1:
            temporal_role = "isolated"
        elif streak_position == 1:
            temporal_role = "streak_start"
        else:
            temporal_role = "confirmed_candidate"

        detailed_rows.append(
            {
                "frame_position": frame_position,
                "frame_filename": row[
                    "frame_filename"
                ],
                "gt_track_id": gt_track_id,
                "class_name": class_name,
                "confidence": confidence,
                "confidence_bucket": (
                    confidence_bucket(confidence)
                ),
                "streak_length": streak_length,
                "streak_bucket": (
                    streak_bucket(streak_length)
                ),
                "streak_position": streak_position,
                "temporal_role": temporal_role,
                "survived_bytetrack": int(
                    match_key in tracked_keys
                ),
            }
        )

    confidence_summary = summarize(
        detailed_rows,
        "confidence_bucket",
    )

    streak_summary = summarize(
        detailed_rows,
        "streak_bucket",
    )

    role_summary = summarize(
        detailed_rows,
        "temporal_role",
    )

    write_csv(
        output_dir / "detection_survival_rows.csv",
        detailed_rows,
        [
            "frame_position",
            "frame_filename",
            "gt_track_id",
            "class_name",
            "confidence",
            "confidence_bucket",
            "streak_length",
            "streak_bucket",
            "streak_position",
            "temporal_role",
            "survived_bytetrack",
        ],
    )

    write_csv(
        output_dir
        / "detection_survival_by_confidence.csv",
        confidence_summary,
        [
            "confidence_bucket",
            "raw_true_positives",
            "survived_bytetrack",
            "lost_after_bytetrack",
            "survival_rate",
        ],
    )

    write_csv(
        output_dir
        / "detection_survival_by_streak.csv",
        streak_summary,
        [
            "streak_bucket",
            "raw_true_positives",
            "survived_bytetrack",
            "lost_after_bytetrack",
            "survival_rate",
        ],
    )

    write_csv(
        output_dir
        / "detection_survival_by_temporal_role.csv",
        role_summary,
        [
            "temporal_role",
            "raw_true_positives",
            "survived_bytetrack",
            "lost_after_bytetrack",
            "survival_rate",
        ],
    )

    total = len(detailed_rows)
    survived = sum(
        row["survived_bytetrack"] == 1
        for row in detailed_rows
    )

    role_counts = Counter(
        row["temporal_role"]
        for row in detailed_rows
    )

    print("Detection survival analysis")
    print("=" * 72)
    print(f"Raw matched detections: {total}")
    print(f"Survived ByteTrack: {survived}")
    print(f"Lost after ByteTrack: {total - survived}")
    print(
        f"Overall survival rate: "
        f"{survived / total:.4f}"
    )

    print("\nRaw true positives by temporal role:")
    for role, count in sorted(role_counts.items()):
        print(f"  {role}: {count}")

    print("\nSurvival by temporal role:")
    for row in role_summary:
        print(
            f"  {row['temporal_role']:20} "
            f"{row['survival_rate']:.4f} "
            f"({row['survived_bytetrack']}/"
            f"{row['raw_true_positives']})"
        )

    print("\nSurvival by confidence:")
    for row in confidence_summary:
        print(
            f"  {row['confidence_bucket']:12} "
            f"{row['survival_rate']:.4f} "
            f"({row['survived_bytetrack']}/"
            f"{row['raw_true_positives']})"
        )

    print("\nWrote analysis files to:")
    print(output_dir)


if __name__ == "__main__":
    main()
