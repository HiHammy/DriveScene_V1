from pathlib import Path
import argparse

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from road_segmentation_dataset import RoadSegmentationDataset
from road_segmentation_model import SmallUNet, get_device


CLASS_COLORS = {
    0: (0, 0, 0),          # background
    1: (0, 120, 255),      # drivable
    2: (180, 0, 255),      # alternative area
    3: (255, 255, 0),      # lane
}


def tensor_to_image(image_tensor):
    image = image_tensor.permute(1, 2, 0).cpu().numpy()
    image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(image)


def colorize_mask(mask_tensor):
    mask = mask_tensor.cpu().numpy()
    color = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)

    for class_id, rgb in CLASS_COLORS.items():
        color[mask == class_id] = rgb

    return Image.fromarray(color)


def make_comparison(original, ground_truth, prediction):
    width, height = original.size
    header_height = 30

    comparison = Image.new(
        "RGB",
        (width * 3, height + header_height),
        "white",
    )

    comparison.paste(original, (0, header_height))
    comparison.paste(ground_truth, (width, header_height))
    comparison.paste(prediction, (width * 2, header_height))

    draw = ImageDraw.Draw(comparison)
    draw.text((10, 8), "Original image", fill="black")
    draw.text((width + 10, 8), "Ground truth", fill="black")
    draw.text((width * 2 + 10, 8), "U-Net prediction", fill="black")

    return comparison


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/road_segmentation_manifest.csv"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/road_segmentation_unet_best.pt"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/road_segmentation_predictions"),
    )
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--width", type=int, default=512)

    args = parser.parse_args()

    device = get_device()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dataset = RoadSegmentationDataset(
        manifest_path=args.manifest,
        split="val",
        image_size=(args.height, args.width),
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu")

    model = SmallUNet(num_classes=4)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print("Device:", device)
    print("Validation samples:", len(dataset))
    print("Checkpoint:", args.checkpoint)

    with torch.inference_mode():
        for index, batch in enumerate(loader):
            if index >= args.num_samples:
                break

            sample_id = batch["sample_id"][0]
            image = batch["image"].to(device)
            target_mask = batch["mask"][0]

            output = model(image)
            predicted_mask = output.argmax(dim=1)[0].cpu()

            original_image = tensor_to_image(batch["image"][0])
            ground_truth_image = colorize_mask(target_mask)
            predicted_image = colorize_mask(predicted_mask)

            comparison = make_comparison(
                original=original_image,
                ground_truth=ground_truth_image,
                prediction=predicted_image,
            )

            output_path = args.out_dir / f"{sample_id}_comparison.jpg"
            comparison.save(output_path)

            print(
                sample_id,
                "target classes:",
                torch.unique(target_mask).tolist(),
                "predicted classes:",
                torch.unique(predicted_mask).tolist(),
            )

    print("Saved comparisons to:", args.out_dir)


if __name__ == "__main__":
    main()