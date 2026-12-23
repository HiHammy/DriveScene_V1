# DriveScene V1 — Visual gallery

[V1 Home](../../README.md) · [Full V1 Technical Report (46 pages)](DriveScene_V1_FinalReport.pdf) · [Full Experimental Results](Experimental_Results.md)

## Three core perception capabilities

These concept illustrations explain each task at a glance.

- **Capability Overview** — Research question, methodology, decisions, key findings, limitations and the corresponding technical report excerpt.
- **Visual Gallery** — Actual archived screenshots, comparisons and measured results (also accessible by clicking the concept illustration).

<table>
<tr>
<td align="center" width="33%"><a href="gallery/object-detection/Visuals.md"><img src="assets/v1-object-detection-concept.jpg" width="280" alt="Illustrative class-labeled bounding boxes around vehicles and a pedestrian in a daylight camera view."></a><br><b>Object Detection</b><br><i>One frame · class-labeled boxes</i><br><a href="gallery/object-detection/README.md">Capability Overview</a> · <a href="gallery/object-detection/Visuals.md">Visual Gallery</a></td>
<td align="center" width="33%"><a href="gallery/multi-object-tracking/Visuals.md"><img src="assets/v1-tracking-identity-cover.jpg" width="280" alt="Illustrative top-down view showing the same two vehicle IDs across three consecutive observations."></a><br><b>Multi-Object Tracking</b><br><i>Across time · same IDs</i><br><a href="gallery/multi-object-tracking/README.md">Capability Overview</a> · <a href="gallery/multi-object-tracking/Visuals.md">Visual Gallery</a></td>
<td align="center" width="33%"><a href="gallery/road-lane-segmentation/Visuals.md"><img src="assets/v1-road-lane-segmentation-concept.jpg" width="280" alt="Illustrative semantic regions showing blue main drivable area, purple alternative drivable area and yellow lane markings."></a><br><b>Road and Lane Semantic Segmentation</b><br><i>One image · pixel-level classes</i><br><a href="gallery/road-lane-segmentation/README.md">Capability Overview</a> · <a href="gallery/road-lane-segmentation/Visuals.md">Visual Gallery</a></td>
</tr>
</table>

## Understanding the pipeline

![Diagram of the V1 camera input, object detection, tracking, segmentation and evaluation](assets/perception-architecture.png)

The top branch detects objects and evaluates tracking; the lower branch evaluates pixel-level road and lane segmentation. All three outputs are assessed separately. The concept covers and the banner in the main README are illustrations, not experimental results.

Dataset: [BDD100K](https://bdd-data.berkeley.edu/).
