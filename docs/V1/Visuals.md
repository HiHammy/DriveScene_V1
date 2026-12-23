# DriveScene V1 — Visual gallery

[Project overview](../../README.md) · [Technical report](DriveScene_V1_FinalReport.pdf) · [Detailed experimental results](Experimental_Results.md)

## Three core perception capabilities

These concept illustrations explain each task at a glance. **They are not experimental results.** Select a cover or **Visual Gallery** to see how V1 implemented the task and view the actual archived outputs. Select **Experimental Results** for the measured development-benchmark comparisons.

<table>
<tr>
<td align="center" width="33%"><a href="gallery/object-detection.md"><img src="assets/v1-object-detection-concept.jpg" width="280" alt="Illustrative class-labeled bounding boxes around vehicles and a pedestrian in a daylight camera view."></a><br><b>Object Detection</b><br><a href="gallery/object-detection.md">Visual Gallery</a> · <a href="Experimental_Results.md#object-detection-benchmark">Experimental Results</a></td>
<td align="center" width="33%"><a href="gallery/multi-object-tracking.md"><img src="assets/v1-multi-object-tracking-concept.jpg" width="280" alt="Illustrative two-time camera comparison showing the same vehicle identities before and after motion."></a><br><b>Multi-Object Tracking</b><br><a href="gallery/multi-object-tracking.md">Visual Gallery</a> · <a href="Experimental_Results.md#tracking-failure-investigation">Experimental Results</a></td>
<td align="center" width="33%"><a href="gallery/road-lane-segmentation.md"><img src="assets/v1-road-lane-segmentation-concept.jpg" width="280" alt="Illustrative semantic regions showing blue main drivable area, purple alternative drivable area and yellow lane markings."></a><br><b>Road and Lane Semantic Segmentation</b><br><a href="gallery/road-lane-segmentation.md">Visual Gallery</a> · <a href="Experimental_Results.md#semantic-segmentation">Experimental Results</a></td>
</tr>
</table>

## Understanding the pipeline

![Diagram of the V1 camera input, object detection, tracking, segmentation and evaluation](assets/perception-architecture.png)

The top branch detects objects and evaluates tracking; the lower branch evaluates pixel-level road and lane segmentation. All three outputs are assessed separately. The concept covers and the banner in the main README are illustrations, not experimental results.

Dataset: [BDD100K](https://bdd-data.berkeley.edu/).
