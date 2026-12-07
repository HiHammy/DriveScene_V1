import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models.segmentation import (
    deeplabv3_mobilenet_v3_large,
    DeepLabV3_MobileNet_V3_Large_Weights,
)

from road_segmentation_dataset import RoadSegmentationDataset
from road_segmentation_model import get_device


class PretrainedDeepLabV3(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT

        self.model = deeplabv3_mobilenet_v3_large(
            weights=weights,
        )

        # Replace the original 21-class output layer
        # with our four road-segmentation classes.
        self.model.classifier[4] = nn.Conv2d(
            in_channels=256,
            out_channels=num_classes,
            kernel_size=1,
        )

        # We are not using the auxiliary output.
        self.model.aux_classifier = None

        # Normalization expected by the pretrained weights.
        self.register_buffer(
            "image_mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "image_std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1),
        )

    def forward(self, images):
        normalized_images = (
            images - self.image_mean
        ) / self.image_std

        output_dictionary = self.model(
            normalized_images
        )

        # Return the same tensor format as SmallUNet:
        # [batch, classes, height, width]
        return output_dictionary["out"]


def main():
    device = get_device()

    dataset = RoadSegmentationDataset(
        manifest_path=(
            "data/manifests/"
            "road_segmentation_manifest.csv"
        ),
        split="train",
        image_size=(288, 512),
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
    )

    batch = next(iter(loader))

    images = batch["image"].to(device)
    masks = batch["mask"].to(device)

    model = PretrainedDeepLabV3(
        num_classes=4,
    ).to(device)

    model.eval()

    with torch.inference_mode():
        outputs = model(images)
        predictions = outputs.argmax(dim=1)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Device:", device)
    print("Input images:", images.shape)
    print("Target masks:", masks.shape)
    print("Raw model output:", outputs.shape)
    print("Predicted masks:", predictions.shape)
    print(
        "Predicted class values:",
        torch.unique(predictions).tolist(),
    )
    print(
        "Total model parameters:",
        f"{total_parameters:,}",
    )


if __name__ == "__main__":
    main()