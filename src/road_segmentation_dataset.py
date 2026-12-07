from pathlib import Path
import argparse
import csv

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class RoadSegmentationDataset(Dataset):
    def __init__(
        self,
        manifest_path,
        split,
        image_size=(288, 512),
    ):
        self.image_size = image_size
        self.samples = []

        with open(manifest_path, newline="") as f:
            reader = csv.DictReader(f)

            for row in reader:
                if row["split"] == split:
                    self.samples.append(row)

        if not self.samples:
            raise ValueError(f"No samples found for split: {split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]

        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        height, width = self.image_size

        # Normal image interpolation.
        image = image.resize((width, height), Image.Resampling.BILINEAR)

        # Nearest-neighbor preserves mask class values 0, 1, 2, 3.
        mask = mask.resize((width, height), Image.Resampling.NEAREST)

        image_array = np.array(image, dtype=np.float32) / 255.0
        mask_array = np.array(mask, dtype=np.int64)

        # Image: H,W,C -> C,H,W
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array).long()

        return {
            "sample_id": row["sample_id"],
            "image": image_tensor,
            "mask": mask_tensor,
        }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/road_segmentation_manifest.csv"),
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--width", type=int, default=512)

    args = parser.parse_args()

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

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    batch = next(iter(train_loader))

    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Sample IDs:", batch["sample_id"])
    print("Image batch shape:", batch["image"].shape)
    print("Mask batch shape:", batch["mask"].shape)
    print("Image dtype:", batch["image"].dtype)
    print("Mask dtype:", batch["mask"].dtype)
    print("Mask class values:", torch.unique(batch["mask"]).tolist())


if __name__ == "__main__":
    main()