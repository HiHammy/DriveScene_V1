# Road and Lane Semantic Segmentation — Visual Gallery

![Illustrative blue and purple drivable-area masks with yellow lane marking pixels.](../../assets/v1-road-lane-segmentation-concept.jpg)

*Concept illustration — Classifying road regions and lane markings per pixel. Blue denotes main drivable area, purple denotes alternative drivable area, and yellow denotes lane markings. Not a measured research output.*

[Capability Overview](README.md) · [All visual galleries](../../Visuals.md) · [Technical report](../../DriveScene_V1_FinalReport.pdf) · [Experimental results](../../Experimental_Results.md#semantic-segmentation)

## How to read this gallery

Convert BDD100K annotations into pixel-level training masks, investigate U-Net training and loss behavior, and compare U-Net with pretrained DeepLabV3. Evaluate class-level intersection-over-union (IoU), including the thin lane-marking class. [Read the experimental results and comparisons](../../Experimental_Results.md#semantic-segmentation).

## Actual archived research examples

![DeepLabV3 pixel-level predictions over the camera image](../../assets/road-lane-segmentation.jpg)

Each pixel is assigned a semantic class, rather than enclosing objects in rectangles. Blue marks the predicted main drivable area, purple marks alternative drivable area and yellow marks lane-marking pixels. These are estimated labels, not verified free space.

### Original comparison

![Original image, human annotation, and DeepLabV3 prediction from left to right](../../assets/segmentation-comparison.jpg)

Left: camera image. Middle: human-annotated ground truth. Right: DeepLabV3 prediction. The mask matches the broad road layout but the yellow lane markings are imperfect.

Source: archived documentary asset C:/Users/Michael/DriveScene-Video/public/continuation-assets/segmentation_success_deeplabv3.jpg. The single image above is a crop of the prediction panel; the original comparison is retained here.

See the [quantitative segmentation results](../../Experimental_Results.md#semantic-segmentation) for class-level IoU and limitations.
