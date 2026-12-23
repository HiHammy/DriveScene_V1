# Object Detection — Capability Overview

[![Illustrative class-labeled boxes around vehicles and a pedestrian.](../../assets/v1-object-detection-concept.jpg)](Visuals.md)

*Concept illustration — Recognizing object classes and bounding boxes in a single camera frame, not linking identities over time. Not a measured research output.*

[All visual galleries](../../Visuals.md) · [Project overview](../../../../README.md)

**Research question:** Compare camera-based object detectors and confidence thresholds on the BDD100K development benchmark.

**What we tried:** YOLOv8m, YOLO11m and RT-DETR-L, with confidence sweeps and analysis by time of day, class and object size.

**Decision:** Carry YOLOv8m into the tracking investigation after the detector comparison.

**Headline result:** At confidence 0.20, YOLOv8m achieved F1 = 0.750, versus YOLO11m at 0.747. RT-DETR-L achieved F1 = 0.679 at confidence 0.40. These are selected-threshold development results.

**What this does not prove:** The small detector ranking difference does not establish superiority on an independent test set, nor was controlled real-time inference performance benchmarked.

## Visual demonstrations

[Open screenshots and original research examples](Visuals.md).

## Evidence and navigation

- [Technical report (PDF)](../../DriveScene_V1_FinalReport.pdf)
- [Experimental results](../../Experimental_Results.md#object-detection-benchmark) — measured development comparisons.
- [Detector benchmark plots](../../../../results/benchmark/plots/) · [Archived predictions](../../../../results/yolov8m_conf_015/yolo_predictions.csv)
- [Project development log](../../V1_project_log.md)
- [Source code](../../../../src/) · [Configurations](../../../../configs/)
