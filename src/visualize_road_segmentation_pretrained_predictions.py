import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from road_segmentation_dataset import RoadSegmentationDataset
from road_segmentation_model import get_device
from road_segmentation_pretrained_model import PretrainedDeepLabV3


DEFAULT_SAMPLE_IDS = [
    "bc07bbae-a3783fe4",
    "c889c950-53fabe91",
    "b63b1c14-f01a2f6b",
    "c760a824-730269a3",
    "bc07d865-b2971089",
    "c926408d-366b16ee",
]

# 0 = background, 1 = drivable, 2 = alternative, 3 = lane
PALETTE = np.array(
    [
        [0, 0, 0],
        [40, 110, 255],
        [180, 60, 220],
        [255, 220, 40],
    ],
    dtype=np.uint8,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        default="data/manifests/road_segmentation_manifest.csv",
    )
    parser.add_argument(
        "--checkpoint",
        default="models/road_segmentation_deeplabv3_fgmiou0305_final.pt",
    )
    parser.add_argument(
        "--out-dir",
        default="results/road_segmentation_predictions_deeplabv3",
    )
    parser.add_argument("--image-height", type=int, default=288)
    parser.add_argument("--image-width", type=int, default=512)

    return parser.parse_args()


def row_identifier(row):
    preferred_columns = [
        "image_id",
        "id",
        "name",
        "image_name",
        "filename",
        "image_path",
        "image",
    ]

    for column in preferred_columns:
        value = row.get(column)

        if value:
            return Path(value).stem

    for value in row.values():
        if value and Path(value).suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
        }:
            return Path(value).stem

    return None


def load_validation_rows(manifest_path):
    with open(manifest_path, newline="") as file:
        rows = list(csv.DictReader(file))

    validation_rows = [
        row
        for row in rows
        if row.get("split", "").lower() == "val"
    ]

    return validation_rows


def colorize_mask(mask):
    return PALETTE[mask]


def create_overlay(image, mask, alpha=0.55):
    image_uint8 = np.clip(
        image * 255.0,
        0,
        255,
    ).astype(np.uint8)

    colors = colorize_mask(mask)
    overlay = image_uint8.copy()

    foreground = mask != 0

    overlay[foreground] = (
        (1.0 - alpha) * image_uint8[foreground]
        + alpha * colors[foreground]
    ).astype(np.uint8)

    return overlay


def main():
    args = parse_args()

    device = get_device()
    output_directory = Path(args.out_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    dataset = RoadSegmentationDataset(
        manifest_path=args.manifest,
        split="val",
        image_size=(
            args.image_height,
            args.image_width,
        ),
    )

    validation_rows = load_validation_rows(args.manifest)

    if len(validation_rows) != len(dataset):
        raise RuntimeError(
            "Validation manifest rows do not match dataset length: "
            f"{len(validation_rows)} rows versus {len(dataset)} samples."
        )

    id_to_index = {}

    for index, row in enumerate(validation_rows):
        identifier = row_identifier(row)

        if identifier:
            id_to_index[identifier] = index

    model = PretrainedDeepLabV3(num_classes=4)

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print("Device:", device)
    print("Validation samples:", len(dataset))
    print("Checkpoint:", args.checkpoint)

    selected_ids = [
        sample_id
        for sample_id in DEFAULT_SAMPLE_IDS
        if sample_id in id_to_index
    ]

    missing_ids = [
        sample_id
        for sample_id in DEFAULT_SAMPLE_IDS
        if sample_id not in id_to_index
    ]

    if missing_ids:
        print("Missing requested IDs:", missing_ids)

    if not selected_ids:
        selected_ids = list(id_to_index.keys())[:6]
        print("Using the first six validation samples instead.")

    with torch.inference_mode():
        for sample_id in selected_ids:
            sample = dataset[id_to_index[sample_id]]

            image_tensor = sample["image"]
            target_tensor = sample["mask"]

            logits = model(
                image_tensor.unsqueeze(0).to(device)
            )

            prediction_tensor = logits.argmax(dim=1)[0].cpu()

            image = (
                image_tensor
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )

            target = target_tensor.cpu().numpy()
            prediction = prediction_tensor.numpy()

            target_overlay = create_overlay(image, target)
            prediction_overlay = create_overlay(
                image,
                prediction,
            )

            figure, axes = plt.subplots(
                1,
                3,
                figsize=(18, 6),
            )

            axes[0].imshow(np.clip(image, 0.0, 1.0))
            axes[0].set_title("Original image")

            axes[1].imshow(target_overlay)
            axes[1].set_title("Ground truth")

            axes[2].imshow(prediction_overlay)
            axes[2].set_title("DeepLabV3 prediction")

            for axis in axes:
                axis.axis("off")

            figure.suptitle(sample_id)
            figure.tight_layout()

            output_path = (
                output_directory
                / f"{sample_id}_comparison.jpg"
            )

            figure.savefig(
                output_path,
                dpi=160,
                bbox_inches="tight",
            )

            plt.close(figure)

            print(
                sample_id,
                "target classes:",
                np.unique(target).tolist(),
                "predicted classes:",
                np.unique(prediction).tolist(),
            )

    print("Saved comparisons to:", output_directory)


if __name__ == "__main__":
    main()