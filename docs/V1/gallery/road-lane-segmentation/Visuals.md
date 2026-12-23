# Road and Lane Semantic Segmentation — Visual Gallery

![Illustrative blue and purple drivable-area masks with yellow lane marking pixels.](../../assets/v1-road-lane-segmentation-concept.jpg)

*Concept illustration — Classifying road regions and lane markings per pixel. Blue denotes main drivable area, purple denotes alternative drivable area, and yellow denotes lane markings. Not a measured research output.*

**[Capability Overview](README.md) · [Capability Report (PDF excerpt)](Report_Excerpt.pdf)**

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

## Additional architecture comparisons and failure examples

Actual archived validation-image comparisons from the V1 documentary and technical report. Both residential panels evaluate the same scene, but architecture and initialization changed together.

### U-Net baseline — residential validation image

Left: source image. Middle: ground-truth mask. Right: learned U-Net prediction. The prediction is fragmented and confuses road-region classes (original report Figure 8).

[![U-Net baseline — residential validation image](../../assets/gallery/road-lane-segmentation/seg-unet-comparison.jpg)](../../assets/gallery/road-lane-segmentation/seg-unet-comparison.jpg)

### DeepLabV3 — corresponding residential validation image

Compare the mask on the right with the U-Net prediction above. The main drivable area is more coherent; the masks are not perfect (original report Figure 9).

[![DeepLabV3 — corresponding residential validation image](../../assets/gallery/road-lane-segmentation/seg-deeplab-comparison.jpg)](../../assets/gallery/road-lane-segmentation/seg-deeplab-comparison.jpg)

### DeepLabV3 — nighttime failure

The reference and predicted masks differ substantially; the yellow lane-marking prediction is fragmented and incorrect. This is the original retained nighttime example (Figure 11).

[![DeepLabV3 — nighttime failure](../../assets/gallery/road-lane-segmentation/seg-night-failure.jpg)](../../assets/gallery/road-lane-segmentation/seg-night-failure.jpg)

## Measured class-level segmentation results

This viewing copy is cropped from the original report; measured values are unchanged. IoU is intersection-over-union between predicted and reference pixel regions.

### Original V1 report — Table 9

Foreground mean IoU improved from 0.249 to 0.305, while lane IoU fell from 0.160 to 0.138. Pixel accuracy alone can conceal failures on smaller foreground classes.

[![Original V1 report — Table 9](../../assets/gallery/road-lane-segmentation/seg-original-table9.png)](../../assets/gallery/road-lane-segmentation/seg-original-table9.png)

[Original segmentation results](../../Experimental_Results.md#semantic-segmentation) · [V1 Home](../../../../README.md)
