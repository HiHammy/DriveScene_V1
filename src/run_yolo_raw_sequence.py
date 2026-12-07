import argparse
import csv
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


# COCO classes corresponding to the BDD100K tracking classes:
# person, bicycle, car, motorcycle, bus, train, truck
TRACK_CLASS_IDS = [0, 1, 2, 3, 5, 6, 7]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run raw YOLO detection on a BDD100K frame sequence "
            "without ByteTrack."
        )
    )

    parser.add_argument(
        "--frames-dir",
        required=True,
    )

    parser.add_argument(
        "--model",
        default="yolov8m.pt",
    )

    parser.add_argument(
        "--output-dir",
        required=True,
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
        "--imgsz",
        type=int,
        default=1280,
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0 means process every frame.",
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

    if not frames_directory.exists():
        raise FileNotFoundError(
            f"Frames directory not found: {frames_directory}"
        )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame_paths = sorted(
        path
        for path in frames_directory.iterdir()
        if path.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
        }
    )

    if args.max_frames > 0:
        frame_paths = frame_paths[:args.max_frames]

    if not frame_paths:
        raise RuntimeError(
            f"No image frames found in: {frames_directory}"
        )

    output_csv = (
        output_directory / "raw_yolo_predictions.csv"
    )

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

    device = get_device()
    model = YOLO(args.model)

    total_detections = 0
    dummy_detection_id = 0

    print("Device:", device)
    print("Model:", args.model)
    print("Frames:", len(frame_paths))
    print("Confidence threshold:", args.confidence)
    print("NMS IoU threshold:", args.iou)
    print("Inference image size:", args.imgsz)
    print("Output CSV:", output_csv)

    with output_csv.open(
        "w",
        encoding="utf-8",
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
            frame = cv2.imread(str(frame_path))

            if frame is None:
                print(
                    "Skipping unreadable frame:",
                    frame_path,
                )
                continue

            results = model.predict(
                source=frame,
                conf=args.confidence,
                iou=args.iou,
                classes=TRACK_CLASS_IDS,
                device=device,
                imgsz=args.imgsz,
                verbose=False,
            )

            result = results[0]
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                coordinates = (
                    boxes.xyxy.cpu().numpy()
                )
                confidences = (
                    boxes.conf.cpu().numpy()
                )
                class_ids = (
                    boxes.cls.cpu()
                    .numpy()
                    .astype(int)
                )

                for (
                    coordinates_row,
                    confidence,
                    class_id,
                ) in zip(
                    coordinates,
                    confidences,
                    class_ids,
                ):
                    dummy_detection_id += 1
                    total_detections += 1

                    x1, y1, x2, y2 = (
                        coordinates_row.tolist()
                    )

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
                            # Dummy ID required by the existing
                            # CSV loader. It has no tracking meaning.
                            "track_id": dummy_detection_id,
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
                    f"Processed {frame_position}/"
                    f"{len(frame_paths)} frames"
                )

    print("\nRaw YOLO detection complete.")
    print("Detection rows:", total_detections)
    print("Prediction CSV:", output_csv)


if __name__ == "__main__":
    main()
