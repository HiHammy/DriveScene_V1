import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2


DEFAULT_SEQUENCE = "b251064f-8d92db81"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render BDD100K MOT ground truth and compare it with predictions."
    )

    parser.add_argument(
        "--sequence-id",
        default=DEFAULT_SEQUENCE,
    )

    parser.add_argument(
        "--frames-dir",
        default=(
            "data/bdd100k_mot/bdd100k/images/track/val/"
            f"{DEFAULT_SEQUENCE}"
        ),
    )

    parser.add_argument(
        "--annotations",
        default=(
            "data/bdd100k_source/downloads/"
            "bdd_box_track_val_cocofmt.json"
        ),
    )

    parser.add_argument(
        "--prediction-video",
        default=(
            "results/tracking/"
            f"{DEFAULT_SEQUENCE}_smoke/"
            "bytetrack_annotated.mp4"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "results/tracking/"
            f"{DEFAULT_SEQUENCE}_smoke"
        ),
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=30,
        help="0 means use every available frame.",
    )

    return parser.parse_args()


def get_track_color(track_id):
    """Create a repeatable BGR color from a track ID."""
    return (
        80 + (track_id * 37) % 175,
        80 + (track_id * 67) % 175,
        80 + (track_id * 97) % 175,
    )


def draw_label(frame, text, x1, y1, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.50
    thickness = 1

    text_size, baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )

    text_width, text_height = text_size

    label_top = max(
        0,
        y1 - text_height - baseline - 8,
    )

    cv2.rectangle(
        frame,
        (x1, label_top),
        (
            x1 + text_width + 8,
            label_top + text_height + baseline + 8,
        ),
        color,
        -1,
    )

    cv2.putText(
        frame,
        text,
        (x1 + 4, label_top + text_height + 3),
        font,
        font_scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )


def add_panel_title(frame, title):
    cv2.rectangle(
        frame,
        (0, 0),
        (frame.shape[1], 52),
        (0, 0, 0),
        -1,
    )

    cv2.putText(
        frame,
        title,
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main():
    args = parse_args()

    sequence_id = args.sequence_id
    frames_directory = Path(args.frames_dir)
    annotation_path = Path(args.annotations)
    prediction_video_path = Path(args.prediction_video)
    output_directory = Path(args.output_dir)

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame_paths = sorted(
        frames_directory.glob("*.jpg")
    )

    if not frame_paths:
        raise FileNotFoundError(
            f"No JPG frames found in {frames_directory}"
        )

    if args.max_frames > 0:
        frame_paths = frame_paths[:args.max_frames]

    selected_filenames = {
        frame_path.name
        for frame_path in frame_paths
    }

    print("Sequence:", sequence_id)
    print("Frames selected:", len(frame_paths))
    print("Loading annotations:", annotation_path)

    with annotation_path.open("r") as annotation_file:
        annotation_data = json.load(annotation_file)

    category_names = {
        int(category["id"]): category["name"]
        for category in annotation_data["categories"]
    }

    image_records = {}

    for image_record in annotation_data["images"]:
        file_name = Path(
            image_record["file_name"]
        ).name

        if file_name in selected_filenames:
            image_records[file_name] = image_record

    missing_labels = (
        selected_filenames - set(image_records.keys())
    )

    if missing_labels:
        print(
            "Warning: frames missing JSON image records:",
            len(missing_labels),
        )

    image_ids = {
        int(image_record["id"])
        for image_record in image_records.values()
    }

    annotations_by_image = defaultdict(list)

    for annotation in annotation_data["annotations"]:
        image_id = int(annotation["image_id"])

        if image_id in image_ids:
            annotations_by_image[image_id].append(
                annotation
            )

    first_frame = cv2.imread(
        str(frame_paths[0])
    )

    if first_frame is None:
        raise RuntimeError(
            f"Could not read {frame_paths[0]}"
        )

    frame_height, frame_width = first_frame.shape[:2]

    ground_truth_video_path = (
        output_directory /
        "ground_truth_annotated.mp4"
    )

    comparison_video_path = (
        output_directory /
        "ground_truth_vs_predictions.mp4"
    )

    ground_truth_csv_path = (
        output_directory /
        "ground_truth_tracks.csv"
    )

    codec = cv2.VideoWriter_fourcc(*"mp4v")

    ground_truth_writer = cv2.VideoWriter(
        str(ground_truth_video_path),
        codec,
        args.fps,
        (frame_width, frame_height),
    )

    if not ground_truth_writer.isOpened():
        raise RuntimeError(
            "Could not create ground-truth video."
        )

    prediction_capture = None
    comparison_writer = None

    if prediction_video_path.exists():
        prediction_capture = cv2.VideoCapture(
            str(prediction_video_path)
        )

        if prediction_capture.isOpened():
            comparison_writer = cv2.VideoWriter(
                str(comparison_video_path),
                codec,
                args.fps,
                (frame_width * 2, frame_height),
            )
        else:
            print(
                "Warning: prediction video could not be opened."
            )
            prediction_capture.release()
            prediction_capture = None
    else:
        print(
            "Warning: prediction video does not exist:",
            prediction_video_path,
        )

    csv_fields = [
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

    unique_ground_truth_ids = set()
    total_ground_truth_rows = 0

    try:
        with ground_truth_csv_path.open(
            "w",
            newline="",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=csv_fields,
            )

            writer.writeheader()

            for frame_position, frame_path in enumerate(
                frame_paths,
                start=1,
            ):
                frame = cv2.imread(
                    str(frame_path)
                )

                if frame is None:
                    print(
                        "Skipping unreadable frame:",
                        frame_path,
                    )
                    continue

                image_record = image_records.get(
                    frame_path.name
                )

                frame_annotations = []

                if image_record is not None:
                    image_id = int(
                        image_record["id"]
                    )

                    frame_annotations = (
                        annotations_by_image[image_id]
                    )

                    for annotation in frame_annotations:
                        if int(
                            annotation.get("ignore", 0)
                        ) == 1:
                            continue

                        x, y, width, height = (
                            annotation["bbox"]
                        )

                        x1 = max(0, int(round(x)))
                        y1 = max(0, int(round(y)))
                        x2 = min(
                            frame_width - 1,
                            int(round(x + width)),
                        )
                        y2 = min(
                            frame_height - 1,
                            int(round(y + height)),
                        )

                        category_id = int(
                            annotation["category_id"]
                        )

                        category_name = (
                            category_names.get(
                                category_id,
                                f"class_{category_id}",
                            )
                        )

                        track_id = int(
                            annotation["instance_id"]
                        )

                        unique_ground_truth_ids.add(
                            track_id
                        )

                        total_ground_truth_rows += 1

                        color = get_track_color(
                            track_id
                        )

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            color,
                            2,
                        )

                        label = (
                            f"GT {category_name} "
                            f"ID {track_id}"
                        )

                        draw_label(
                            frame,
                            label,
                            x1,
                            y1,
                            color,
                        )

                        writer.writerow(
                            {
                                "sequence_id": sequence_id,
                                "frame_position": (
                                    frame_position
                                ),
                                "bdd_frame_id": (
                                    image_record.get(
                                        "frame_id"
                                    )
                                ),
                                "frame_filename": (
                                    frame_path.name
                                ),
                                "image_id": image_id,
                                "gt_track_id": track_id,
                                "category_id": (
                                    category_id
                                ),
                                "category_name": (
                                    category_name
                                ),
                                "x1": float(x),
                                "y1": float(y),
                                "x2": float(
                                    x + width
                                ),
                                "y2": float(
                                    y + height
                                ),
                                "width": float(width),
                                "height": float(height),
                            }
                        )

                cv2.putText(
                    frame,
                    (
                        f"Frame {frame_position}/"
                        f"{len(frame_paths)}"
                    ),
                    (20, frame_height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                ground_truth_writer.write(frame)

                if (
                    prediction_capture is not None
                    and comparison_writer is not None
                ):
                    success, prediction_frame = (
                        prediction_capture.read()
                    )

                    if success:
                        prediction_frame = cv2.resize(
                            prediction_frame,
                            (frame_width, frame_height),
                        )

                        ground_truth_panel = (
                            frame.copy()
                        )

                        prediction_panel = (
                            prediction_frame.copy()
                        )

                        add_panel_title(
                            ground_truth_panel,
                            "HUMAN GROUND TRUTH",
                        )

                        add_panel_title(
                            prediction_panel,
                            "YOLO + BYTETRACK PREDICTIONS",
                        )

                        comparison_frame = cv2.hconcat(
                            [
                                ground_truth_panel,
                                prediction_panel,
                            ]
                        )

                        comparison_writer.write(
                            comparison_frame
                        )

                if (
                    frame_position == 1
                    or frame_position % 10 == 0
                    or frame_position == len(frame_paths)
                ):
                    print(
                        f"Rendered {frame_position}/"
                        f"{len(frame_paths)} frames"
                    )

    finally:
        ground_truth_writer.release()

        if prediction_capture is not None:
            prediction_capture.release()

        if comparison_writer is not None:
            comparison_writer.release()

    print("\nGround-truth rendering complete.")
    print(
        "Ground-truth object rows:",
        total_ground_truth_rows,
    )
    print(
        "Unique ground-truth track IDs:",
        len(unique_ground_truth_ids),
    )
    print(
        "Ground-truth video:",
        ground_truth_video_path,
    )
    print(
        "Ground-truth CSV:",
        ground_truth_csv_path,
    )

    if comparison_writer is not None:
        print(
            "Comparison video:",
            comparison_video_path,
        )


if __name__ == "__main__":
    main()