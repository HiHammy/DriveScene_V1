import argparse
import csv
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


DEFAULT_SEQUENCE = "b251064f-8d92db81"

# COCO classes that approximately correspond to BDD100K tracking classes.
TRACK_CLASS_IDS = [
    0,  # person
    1,  # bicycle
    2,  # car
    3,  # motorcycle
    5,  # bus
    6,  # train
    7,  # truck
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run YOLOv8m + ByteTrack on a BDD100K frame sequence."
    )

    parser.add_argument(
        "--frames-dir",
        default=(
            "data/bdd100k_mot/bdd100k/images/track/val/"
            f"{DEFAULT_SEQUENCE}"
        ),
    )

    parser.add_argument(
        "--model",
        default="yolov8m.pt",
    )

    parser.add_argument(
        "--tracker",
        default="bytetrack.yaml",
    )

    parser.add_argument(
        "--output-dir",
        default=f"results/tracking/{DEFAULT_SEQUENCE}",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0 means process every frame.",
    )
    
    parser.add_argument(
    "--imgsz",
    type=int,
    default=1280,
    help="YOLO inference image size",
)

    return parser.parse_args()


def get_device():
    if torch.backends.mps.is_available():
        return "mps"

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def main():
    args = parse_args()

    frames_directory = Path(args.frames_dir)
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
            f"No JPG frames found in: {frames_directory}"
        )

    if args.max_frames > 0:
        frame_paths = frame_paths[:args.max_frames]

    first_frame = cv2.imread(
        str(frame_paths[0])
    )

    if first_frame is None:
        raise RuntimeError(
            f"Could not read first frame: {frame_paths[0]}"
        )

    frame_height, frame_width = first_frame.shape[:2]

    video_path = output_directory / "bytetrack_annotated.mp4"
    csv_path = output_directory / "bytetrack_predictions.csv"

    video_writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (frame_width, frame_height),
    )

    if not video_writer.isOpened():
        raise RuntimeError(
            f"Could not create output video: {video_path}"
        )

    device = get_device()
    model = YOLO(args.model)

    unique_track_ids = set()
    total_track_rows = 0

    csv_fields = [
        "sequence_id",
        "frame_position",
        "frame_filename",
        "track_id",
        "class_id",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "width",
        "height",
    ]

    print("Device:", device)
    print("Model:", args.model)
    print("Tracker:", args.tracker)
    print("Frames:", len(frame_paths))
    print("Resolution:", f"{frame_width}x{frame_height}")
    print("Confidence threshold:", args.confidence)
    print("Inference image size:", args.imgsz)
    print("Output video:", video_path)
    print("Output CSV:", csv_path)

    try:
        with csv_path.open(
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

                results = model.track(
                    source=frame,
                    persist=True,
                    tracker=args.tracker,
                    conf=args.confidence,
                    iou=args.iou,
                    classes=TRACK_CLASS_IDS,
                    device=device,
                    imgsz=args.imgsz,
                    verbose=False,
)

                result = results[0]
                boxes = result.boxes

                annotated_frame = result.plot(
                    line_width=2,
                )

                cv2.putText(
                    annotated_frame,
                    f"Frame {frame_position}/{len(frame_paths)}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                video_writer.write(
                    annotated_frame
                )

                if (
                    boxes is not None
                    and len(boxes) > 0
                    and boxes.id is not None
                ):
                    coordinates = (
                        boxes.xyxy
                        .cpu()
                        .numpy()
                    )

                    confidences = (
                        boxes.conf
                        .cpu()
                        .numpy()
                    )

                    class_ids = (
                        boxes.cls
                        .cpu()
                        .numpy()
                        .astype(int)
                    )

                    track_ids = (
                        boxes.id
                        .cpu()
                        .numpy()
                        .astype(int)
                    )

                    for (
                        coordinates_row,
                        confidence,
                        class_id,
                        track_id,
                    ) in zip(
                        coordinates,
                        confidences,
                        class_ids,
                        track_ids,
                    ):
                        x1, y1, x2, y2 = (
                            coordinates_row.tolist()
                        )

                        unique_track_ids.add(
                            int(track_id)
                        )

                        total_track_rows += 1

                        writer.writerow(
                            {
                                "sequence_id": (
                                    frames_directory.name
                                ),
                                "frame_position": (
                                    frame_position
                                ),
                                "frame_filename": (
                                    frame_path.name
                                ),
                                "track_id": int(track_id),
                                "class_id": int(class_id),
                                "class_name": (
                                    model.names[int(class_id)]
                                ),
                                "confidence": float(
                                    confidence
                                ),
                                "x1": float(x1),
                                "y1": float(y1),
                                "x2": float(x2),
                                "y2": float(y2),
                                "width": float(x2 - x1),
                                "height": float(y2 - y1),
                            }
                        )

                if (
                    frame_position == 1
                    or frame_position % 25 == 0
                    or frame_position == len(frame_paths)
                ):
                    print(
                        f"Processed "
                        f"{frame_position}/{len(frame_paths)} frames"
                    )

    finally:
        video_writer.release()

    print("\nTracking complete.")
    print("Tracked CSV rows:", total_track_rows)
    print("Unique predicted track IDs:", len(unique_track_ids))
    print("Annotated video:", video_path)
    print("Prediction CSV:", csv_path)


if __name__ == "__main__":
    main()