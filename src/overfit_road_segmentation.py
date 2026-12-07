from pathlib import Path
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset

from road_segmentation_dataset import RoadSegmentationDataset
from road_segmentation_model import SmallUNet, get_device


CLASS_NAMES = [
    "background",
    "drivable",
    "alternative",
    "lane",
]

CLASS_COLORS = {
    0: (0, 0, 0),
    1: (0, 120, 255),
    2: (180, 0, 255),
    3: (255, 255, 0),
}


def select_overfit_indices(dataset, num_samples):
    """
    Prefer samples containing all four classes so the tiny test
    includes background, drivable, alternative, and lane pixels.
    """
    selected = []

    for index in range(len(dataset)):
        sample = dataset[index]
        classes = set(torch.unique(sample["mask"]).tolist())

        if {0, 1, 2, 3}.issubset(classes):
            selected.append(index)

        if len(selected) == num_samples:
            return selected

    # Fallback if there are not enough samples containing all classes.
    for index in range(len(dataset)):
        if index not in selected:
            selected.append(index)

        if len(selected) == num_samples:
            break

    return selected


def compute_class_weights(masks, num_classes, device):
    pixel_counts = torch.bincount(
        masks.cpu().reshape(-1),
        minlength=num_classes,
    ).double()

    frequencies = pixel_counts / pixel_counts.sum()

    weights = 1.0 / torch.sqrt(frequencies + 1e-8)
    weights = weights / weights.mean()

    print("\nTiny-set pixel distribution:")

    for class_id, name in enumerate(CLASS_NAMES):
        print(
            f"  Class {class_id} ({name}): "
            f"{int(pixel_counts[class_id]):,} pixels | "
            f"frequency={frequencies[class_id]:.6f} | "
            f"weight={weights[class_id]:.4f}"
        )

    return weights.float().to(device)


def foreground_dice_loss(logits, targets, num_classes=4):
    """
    Dice loss directly rewards overlap between the predicted regions
    and the correct masks.

    Background is excluded so the large amount of background cannot
    dominate this part of the loss.
    """
    probabilities = torch.softmax(logits, dim=1)

    targets_one_hot = F.one_hot(
        targets,
        num_classes=num_classes,
    ).permute(0, 3, 1, 2).float()

    dimensions = (0, 2, 3)

    intersection = (
        probabilities * targets_one_hot
    ).sum(dim=dimensions)

    denominator = (
        probabilities + targets_one_hot
    ).sum(dim=dimensions)

    smooth = 1e-6

    dice_per_class = (
        2.0 * intersection + smooth
    ) / (
        denominator + smooth
    )

    # Exclude class 0, which is background.
    foreground_dice = dice_per_class[1:]

    return 1.0 - foreground_dice.mean()


def calculate_iou(predictions, targets, num_classes=4):
    ious = []

    for class_id in range(num_classes):
        predicted_class = predictions == class_id
        target_class = targets == class_id

        intersection = (
            predicted_class & target_class
        ).sum().item()

        union = (
            predicted_class | target_class
        ).sum().item()

        if union == 0:
            ious.append(float("nan"))
        else:
            ious.append(intersection / union)

    valid_ious = [value for value in ious if not np.isnan(value)]
    mean_iou = sum(valid_ious) / len(valid_ious)

    return ious, mean_iou


def tensor_to_image(image_tensor):
    array = image_tensor.permute(1, 2, 0).cpu().numpy()
    array = np.clip(array * 255.0, 0, 255).astype(np.uint8)

    return Image.fromarray(array)


def colorize_mask(mask_tensor):
    mask = mask_tensor.cpu().numpy()

    color = np.zeros(
        (mask.shape[0], mask.shape[1], 3),
        dtype=np.uint8,
    )

    for class_id, rgb in CLASS_COLORS.items():
        color[mask == class_id] = rgb

    return Image.fromarray(color)


def make_comparison(original, target, prediction):
    width, height = original.size
    header_height = 30

    comparison = Image.new(
        "RGB",
        (width * 3, height + header_height),
        "white",
    )

    comparison.paste(original, (0, header_height))
    comparison.paste(target, (width, header_height))
    comparison.paste(prediction, (width * 2, header_height))

    draw = ImageDraw.Draw(comparison)

    draw.text((10, 8), "Original image", fill="black")
    draw.text((width + 10, 8), "Ground truth", fill="black")
    draw.text(
        (width * 2 + 10, 8),
        "Overfit U-Net prediction",
        fill="black",
    )

    return comparison


@torch.inference_mode()
def save_comparisons(model, dataset, device, out_dir):
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)

    for index in range(len(dataset)):
        sample = dataset[index]

        image = sample["image"].unsqueeze(0).to(device)
        target = sample["mask"]

        logits = model(image)
        prediction = logits.argmax(dim=1)[0].cpu()

        original_image = tensor_to_image(sample["image"])
        target_image = colorize_mask(target)
        prediction_image = colorize_mask(prediction)

        comparison = make_comparison(
            original=original_image,
            target=target_image,
            prediction=prediction_image,
        )

        output_path = (
            out_dir / f"{sample['sample_id']}_overfit_comparison.jpg"
        )

        comparison.save(output_path)

        print(
            sample["sample_id"],
            "| target classes:",
            torch.unique(target).tolist(),
            "| predicted classes:",
            torch.unique(prediction).tolist(),
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/manifests/road_segmentation_manifest.csv"
        ),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=150,
    )

    parser.add_argument(
        "--num-samples",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--height",
        type=int,
        default=288,
    )

    parser.add_argument(
        "--width",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--print-every",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path(
            "models/road_segmentation_unet_overfit.pt"
        ),
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "results/road_segmentation_overfit"
        ),
    )

    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = get_device()

    full_dataset = RoadSegmentationDataset(
        manifest_path=args.manifest,
        split="train",
        image_size=(args.height, args.width),
    )

    selected_indices = select_overfit_indices(
        dataset=full_dataset,
        num_samples=args.num_samples,
    )

    tiny_dataset = Subset(
        full_dataset,
        selected_indices,
    )

    loader = DataLoader(
        tiny_dataset,
        batch_size=len(tiny_dataset),
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    images = batch["image"].to(device)
    masks = batch["mask"].to(device)

    print("Device:", device)
    print("Selected sample IDs:", list(batch["sample_id"]))
    print("Image shape:", images.shape)
    print("Mask shape:", masks.shape)

    class_weights = compute_class_weights(
        masks=masks,
        num_classes=4,
        device=device,
    )

    model = SmallUNet(
        num_classes=4,
    ).to(device)

    cross_entropy = nn.CrossEntropyLoss(
        weight=class_weights,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
    )

    args.model_out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_loss = float("inf")

    print("\nBeginning tiny overfit test...\n")

    for epoch in range(1, args.epochs + 1):
        model.train()

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        ce_loss = cross_entropy(
            logits,
            masks,
        )

        dice_loss = foreground_dice_loss(
            logits,
            masks,
            num_classes=4,
        )

        total_loss = ce_loss + dice_loss

        total_loss.backward()
        optimizer.step()

        loss_value = total_loss.item()

        if loss_value < best_loss:
            best_loss = loss_value

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_classes": 4,
                    "image_size": (
                        args.height,
                        args.width,
                    ),
                    "selected_indices": selected_indices,
                    "selected_sample_ids": list(batch["sample_id"]),
                    "best_loss": best_loss,
                    "class_weights": class_weights.cpu(),
                },
                args.model_out,
            )

        should_print = (
            epoch == 1
            or epoch % args.print_every == 0
            or epoch == args.epochs
        )

        if should_print:
            model.eval()

            with torch.inference_mode():
                evaluation_logits = model(images)
                predictions = evaluation_logits.argmax(dim=1)

                pixel_accuracy = (
                    predictions == masks
                ).float().mean().item()

                class_ious, mean_iou = calculate_iou(
                    predictions=predictions,
                    targets=masks,
                    num_classes=4,
                )

            formatted_ious = [
                "nan" if np.isnan(value) else f"{value:.3f}"
                for value in class_ious
            ]

            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"total={loss_value:.4f} | "
                f"ce={ce_loss.item():.4f} | "
                f"dice={dice_loss.item():.4f} | "
                f"pixel_acc={pixel_accuracy:.4f} | "
                f"mIoU={mean_iou:.4f} | "
                f"class_IoU={formatted_ious}"
            )

    checkpoint = torch.load(
        args.model_out,
        map_location="cpu",
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    print("\nSaving tiny-set comparisons...")

    save_comparisons(
        model=model,
        dataset=tiny_dataset,
        device=device,
        out_dir=args.out_dir,
    )

    print("\nTiny overfit test complete.")
    print("Best loss:", best_loss)
    print("Saved model:", args.model_out)
    print("Saved comparisons:", args.out_dir)


if __name__ == "__main__":
    main()