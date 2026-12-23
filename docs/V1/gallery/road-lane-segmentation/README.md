# Road and Lane Semantic Segmentation — Capability Overview

[![Illustrative blue and purple drivable-area masks with yellow lane marking pixels.](../../assets/v1-road-lane-segmentation-concept.jpg)](Visuals.md)

*Concept illustration — Classifying road regions and lane markings per pixel. Blue denotes main drivable area, purple denotes alternative drivable area, and yellow denotes lane markings. Not a measured research output.*

**Research question:** Learn pixel-level road, drivable-area and lane-marking labels and compare segmentation architectures on the small BDD100K development dataset.

**What we tried:** Rasterized training masks, U-Net training and loss-function investigation, and comparison with pretrained DeepLabV3 using 160 training images and 40 validation images.

**Decision:** Retain the stronger overall foreground segmentation result as an example while documenting the lane-class regression rather than treating DeepLabV3 as a universal improvement.

**Headline result:** Mean foreground IoU increased from 0.249 (U-Net) to 0.305 (DeepLabV3); lane IoU decreased from 0.160 to 0.138.

**What this does not prove:** Architecture and initialization both changed. The limited validation split does not isolate either cause or establish independent test accuracy, and predicted road labels are not proof of safe free space.

## Research materials

**[Visual Gallery](Visuals.md) · [Capability Report (PDF excerpt, 11 pages)](Report_Excerpt.pdf)**

The capability report reproduces selected original V1 report pages; shared methodology and limitations may overlap other excerpts.

## Supporting evidence

- [Experimental results](../../Experimental_Results.md#semantic-segmentation) — measured development comparisons.
- [Class-level segmentation IoU and comparison](../../Experimental_Results.md#semantic-segmentation)
- [Project development log](../../V1_project_log.md)
- [Source code](../../../../src/) · [Configurations](../../../../configs/)

[Full V1 Technical Report (46 pages)](../../DriveScene_V1_FinalReport.pdf) · [V1 Home](../../../../README.md)
