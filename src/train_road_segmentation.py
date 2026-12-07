from pathlib import Path
import argparse
import csv
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from road_segmentation_dataset import RoadSegmentationDataset
from road_segmentation_model import SmallUNet, get_device


CLASS_NAMES = [
    "background",
    "drivable",
    "alternative",
    "lane",
]


def compute_class_weights(loader, num_classes, device):
    pixel_counts = torch.zeros(num_classes, dtype=torch.float64)

    for batch in loader:
        masks = batch["mask"]

        pixel_counts += torch.bincount(
            masks.reshape(-1),
            minlength=num_classes,
        ).double()

    frequencies = pixel_counts / pixel_counts.sum()

    # Rare classes receive larger weights.
    weights = 1.0 / torch.sqrt(frequencies + 1e-8)
    weights = weights / weights.mean()

    print("\nTraining pixel distribution:")

    for class_id, class_name in enumerate(CLASS_NAMES):
        print(
            f"  Class {class_id} ({class_name}): "
            f"{int(pixel_counts[class_id]):,} pixels | "
            f"frequency={frequencies[class_id]:.6f} | "
            f"weight={weights[class_id]:.4f}"
        )

    print()

    return weights.float().to(device)


def foreground_dice_loss(logits, targets, num_classes=4):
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

    # Exclude background from Dice loss.
    foreground_dice = dice_per_class[1:]

    return 1.0 - foreground_dice.mean()


def train_one_epoch(
    model,
    loader,
    cross_entropy,
    optimizer,
    device,
    dice_weight,
    gradient_clip,
):
    model.train()

    total_loss_sum = 0.0
    ce_loss_sum = 0.0
    dice_loss_sum = 0.0

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        ce_loss = cross_entropy(logits, masks)

        dice_loss = foreground_dice_loss(
            logits,
            masks,
            num_classes=4,
        )

        total_loss = ce_loss + dice_weight * dice_loss

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=gradient_clip,
        )

        optimizer.step()

        total_loss_sum += total_loss.item()
        ce_loss_sum += ce_loss.item()
        dice_loss_sum += dice_loss.item()

    number_of_batches = len(loader)

    return {
        "total_loss": total_loss_sum / number_of_batches,
        "ce_loss": ce_loss_sum / number_of_batches,
        "dice_loss": dice_loss_sum / number_of_batches,
    }


@torch.inference_mode()
def validate(
    model,
    loader,
    cross_entropy,
    device,
    dice_weight,
    num_classes=4,
):
    model.eval()

    total_loss_sum = 0.0
    ce_loss_sum = 0.0
    dice_loss_sum = 0.0

    correct_pixels = 0
    total_pixels = 0

    intersections = [0 for _ in range(num_classes)]
    unions = [0 for _ in range(num_classes)]

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        logits = model(images)

        ce_loss = cross_entropy(logits, masks)

        dice_loss = foreground_dice_loss(
            logits,
            masks,
            num_classes=num_classes,
        )

        total_loss = ce_loss + dice_weight * dice_loss
        predictions = logits.argmax(dim=1)

        total_loss_sum += total_loss.item()
        ce_loss_sum += ce_loss.item()
        dice_loss_sum += dice_loss.item()

        correct_pixels += (
            predictions == masks
        ).sum().item()

        total_pixels += masks.numel()

        for class_id in range(num_classes):
            predicted_class = predictions == class_id
            target_class = masks == class_id

            intersections[class_id] += (
                predicted_class & target_class
            ).sum().item()

            unions[class_id] += (
                predicted_class | target_class
            ).sum().item()

    class_ious = []

    for class_id in range(num_classes):
        if unions[class_id] == 0:
            class_ious.append(float("nan"))
        else:
            class_ious.append(
                intersections[class_id] / unions[class_id]
            )

    valid_all_ious = [
        value
        for value in class_ious
        if not math.isnan(value)
    ]

    valid_foreground_ious = [
        class_ious[class_id]
        for class_id in range(1, num_classes)
        if not math.isnan(class_ious[class_id])
    ]

    mean_iou = (
        sum(valid_all_ious) / len(valid_all_ious)
        if valid_all_ious
        else float("nan")
    )

    foreground_mean_iou = (
        sum(valid_foreground_ious) / len(valid_foreground_ious)
        if valid_foreground_ious
        else float("nan")
    )

    number_of_batches = len(loader)

    return {
        "total_loss": total_loss_sum / number_of_batches,
        "ce_loss": ce_loss_sum / number_of_batches,
        "dice_loss": dice_loss_sum / number_of_batches,
        "pixel_accuracy": correct_pixels / total_pixels,
        "class_ious": class_ious,
        "mean_iou": mean_iou,
        "foreground_mean_iou": foreground_mean_iou,
    }


def save_training_history(history, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "epoch",
        "learning_rate",
        "train_total_loss",
        "train_ce_loss",
        "train_dice_loss",
        "val_total_loss",
        "val_ce_loss",
        "val_dice_loss",
        "pixel_accuracy",
        "background_iou",
        "drivable_iou",
        "alternative_iou",
        "lane_iou",
        "mean_iou",
        "foreground_mean_iou",
    ]

    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(history)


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
        default=20,
        help="Number of additional epochs to run.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0005,
    )

    parser.add_argument(
        "--dice-weight",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--gradient-clip",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=8,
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
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Checkpoint whose model weights should be continued.",
    )

    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path(
            "models/road_segmentation_unet_full_best.pt"
        ),
    )

    parser.add_argument(
        "--history-out",
        type=Path,
        default=Path(
            "results/road_segmentation_training_history.csv"
        ),
    )

    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = get_device()

    train_dataset = RoadSegmentationDataset(
        manifest_path=args.manifest,
        split="train",
        image_size=(args.height, args.width),
    )

    val_dataset = RoadSegmentationDataset(
        manifest_path=args.manifest,
        split="val",
        image_size=(args.height, args.width),
    )

    weight_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    class_weights = compute_class_weights(
        loader=weight_loader,
        num_classes=4,
        device=device,
    )

    model = SmallUNet(
        num_classes=4,
    ).to(device)

    start_epoch = 0
    best_foreground_miou = -1.0
    best_val_loss = float("inf")

    if args.resume is not None:
        if not args.resume.exists():
            raise FileNotFoundError(
                f"Resume checkpoint not found: {args.resume}"
            )

        checkpoint = torch.load(
            args.resume,
            map_location="cpu",
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        start_epoch = int(
            checkpoint.get("epoch", 0)
        )

        best_foreground_miou = float(
            checkpoint.get(
                "best_foreground_miou",
                -1.0,
            )
        )

        best_val_loss = float(
            checkpoint.get(
                "best_val_loss",
                float("inf"),
            )
        )

        print("Loaded checkpoint:", args.resume)
        print("Continuing after epoch:", start_epoch)
        print(
            "Previous best foreground mIoU:",
            best_foreground_miou,
        )
        print(
            "Using a fresh optimizer with learning rate:",
            args.learning_rate,
        )
        print()

    cross_entropy = nn.CrossEntropyLoss(
        weight=class_weights,
    )

    # Deliberately use a fresh optimizer so the new lower
    # learning rate is applied when resuming.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )

    args.model_out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    epochs_without_improvement = 0
    history = []

    final_epoch = start_epoch + args.epochs

    print("Device:", device)
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Starting epoch:", start_epoch + 1)
    print("Final possible epoch:", final_epoch)
    print("Batch size:", args.batch_size)
    print("Initial learning rate:", args.learning_rate)
    print("Dice weight:", args.dice_weight)
    print("Gradient clip:", args.gradient_clip)
    print("Early-stopping patience:", args.early_stopping_patience)
    print("Best model output:", args.model_out)
    print()

    for run_epoch in range(1, args.epochs + 1):
        epoch = start_epoch + run_epoch

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            cross_entropy=cross_entropy,
            optimizer=optimizer,
            device=device,
            dice_weight=args.dice_weight,
            gradient_clip=args.gradient_clip,
        )

        val_metrics = validate(
            model=model,
            loader=val_loader,
            cross_entropy=cross_entropy,
            device=device,
            dice_weight=args.dice_weight,
            num_classes=4,
        )

        class_ious = val_metrics["class_ious"]
        current_learning_rate = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "learning_rate": current_learning_rate,
                "train_total_loss": train_metrics["total_loss"],
                "train_ce_loss": train_metrics["ce_loss"],
                "train_dice_loss": train_metrics["dice_loss"],
                "val_total_loss": val_metrics["total_loss"],
                "val_ce_loss": val_metrics["ce_loss"],
                "val_dice_loss": val_metrics["dice_loss"],
                "pixel_accuracy": val_metrics["pixel_accuracy"],
                "background_iou": class_ious[0],
                "drivable_iou": class_ious[1],
                "alternative_iou": class_ious[2],
                "lane_iou": class_ious[3],
                "mean_iou": val_metrics["mean_iou"],
                "foreground_mean_iou": (
                    val_metrics["foreground_mean_iou"]
                ),
            }
        )

        formatted_ious = [
            "nan" if math.isnan(value) else f"{value:.3f}"
            for value in class_ious
        ]

        print(
            f"Epoch {epoch:02d}/{final_epoch} | "
            f"lr={current_learning_rate:.6f} | "
            f"train={train_metrics['total_loss']:.4f} | "
            f"val={val_metrics['total_loss']:.4f} | "
            f"pixel_acc={val_metrics['pixel_accuracy']:.4f} | "
            f"mIoU={val_metrics['mean_iou']:.4f} | "
            f"foreground_mIoU="
            f"{val_metrics['foreground_mean_iou']:.4f}"
        )

        print(
            "  Class IoU "
            "[background, drivable, alternative, lane]: "
            f"{formatted_ious}"
        )

        current_foreground_miou = (
            val_metrics["foreground_mean_iou"]
        )

        scheduler.step(current_foreground_miou)

        improved = (
            current_foreground_miou
            > best_foreground_miou + 1e-4
        )

        if improved:
            best_foreground_miou = current_foreground_miou
            best_val_loss = val_metrics["total_loss"]
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "num_classes": 4,
                    "image_size": (
                        args.height,
                        args.width,
                    ),
                    "class_names": CLASS_NAMES,
                    "class_weights": class_weights.cpu(),
                    "best_val_loss": best_val_loss,
                    "best_foreground_miou": (
                        best_foreground_miou
                    ),
                    "validation_class_ious": class_ious,
                    "seed": args.seed,
                    "resumed_from": (
                        str(args.resume)
                        if args.resume is not None
                        else None
                    ),
                },
                args.model_out,
            )

            print(
                "  Saved new best model:",
                args.model_out,
            )

        else:
            epochs_without_improvement += 1

            print(
                "  No foreground-IoU improvement for",
                epochs_without_improvement,
                "epoch(s).",
            )

        save_training_history(
            history=history,
            output_path=args.history_out,
        )

        if (
            epochs_without_improvement
            >= args.early_stopping_patience
        ):
            print(
                "\nEarly stopping triggered after",
                epochs_without_improvement,
                "epochs without improvement.",
            )
            break

    print("\nTraining complete.")
    print("Best foreground mean IoU:", best_foreground_miou)
    print("Best validation loss:", best_val_loss)
    print("Best model:", args.model_out)
    print("Training history:", args.history_out)


if __name__ == "__main__":
    main()

