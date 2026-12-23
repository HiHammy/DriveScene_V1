# Object Detection — Visual Gallery

![Illustrative class-labeled boxes around vehicles and a pedestrian.](../../assets/v1-object-detection-concept.jpg)

*Concept illustration — Recognizing object classes and bounding boxes in a single camera frame, not linking identities over time. Not a measured research output.*

[Capability Overview](README.md) · [All visual galleries](../../Visuals.md) · [Technical report](../../DriveScene_V1_FinalReport.pdf) · [Experimental results](../../Experimental_Results.md#object-detection-benchmark)

## How to read this gallery

Compare YOLOv8, YOLO11 and RT-DETR on BDD100K development data by evaluating confidence thresholds, precision, recall, F1 and matched bounding-box overlap. YOLOv8m was the detector carried into the tracking investigation. [Read the experimental results and comparisons](../../Experimental_Results.md#object-detection-benchmark).

## Actual archived research examples

![Raw YOLOv8m detections with class labels and confidence scores](../../assets/object-detection.jpg)

The detector estimates a class and bounding box for each object in a single camera frame. Teal boxes identify vehicles; yellow boxes identify people. The decimal is the model's confidence score, not a guarantee that the detection is correct.

Source: BDD100K validation image b2edfbf5-e0fc7810.jpg; saved [YOLOv8m predictions](../../../../results/yolov8m_conf_015/yolo_predictions.csv), filtered for display at confidence ≥ 0.20. Boxes and confidence values come directly from the archived CSV; no new inference was run.
