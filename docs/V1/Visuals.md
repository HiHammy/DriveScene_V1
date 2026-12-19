# DriveScene V1 — Visual gallery

[Project overview](../../README.md) · [Technical report](DriveScene_V1_FinalReport.pdf) · [Detailed experimental results](Experimental_Results.md)

These are actual archived research outputs. They illustrate the tasks but are not representative performance estimates.

## Object detection

![Raw YOLOv8m detections with class labels and confidence scores](assets/object-detection.jpg)

The detector estimates a class and bounding box for each object in a single camera frame. Teal boxes identify vehicles; yellow boxes identify people. The decimal is the model's confidence score, not a guarantee that the detection is correct.

Source: BDD100K validation image b2edfbf5-e0fc7810.jpg; saved [YOLOv8m predictions](../../results/yolov8m_conf_015/yolo_predictions.csv), filtered for display at confidence ≥ 0.20. Boxes and confidence values come directly from the archived CSV; no new inference was run.

## Multi-object tracking

![YOLO and ByteTrack model predictions showing object IDs](assets/object-tracking.jpg)

ByteTrack attempts to assign persistent identities to detections across a sequence. Here, ID 71 labels the silver car directly ahead; 0.91 is its displayed confidence. A single frame illustrates the labels, not identity persistence or tracking accuracy.

Source: archived documentary comparison video, C:/Users/Michael/DriveScene-Video/public/comparison.mp4, displayed frame 91 of 202 (model-prediction half). The original side-by-side video compares human annotations with model output. See the [documentary](https://www.youtube.com/watch?v=-aNRKurDHWU) and [tracking results](../../results/benchmark/raw_vs_tracked_overall.csv).

## Road and lane semantic segmentation

![DeepLabV3 pixel-level predictions over the camera image](assets/road-lane-segmentation.jpg)

Each pixel is assigned a semantic class, rather than enclosing objects in rectangles. Blue marks the predicted main drivable area, purple marks alternative drivable area and yellow marks lane-marking pixels. These are estimated labels, not verified free space.

### Original comparison

![Original image, human annotation, and DeepLabV3 prediction from left to right](assets/segmentation-comparison.jpg)

Left: camera image. Middle: human-annotated ground truth. Right: DeepLabV3 prediction. The mask matches the broad road layout but the yellow lane markings are imperfect.

Source: archived documentary asset C:/Users/Michael/DriveScene-Video/public/continuation-assets/segmentation_success_deeplabv3.jpg. The single image above is a crop of the prediction panel; the original comparison is retained here.

See the [quantitative segmentation results](Experimental_Results.md#semantic-segmentation) for class-level IoU and limitations.

## Understanding the pipeline

![Diagram of the V1 camera input, object detection, tracking, segmentation and evaluation](assets/perception-architecture.png)

The top branch detects objects and evaluates tracking; the lower branch evaluates pixel-level road and lane segmentation. All three outputs are assessed separately. The banner in the main README is an illustration, not an experimental result.

Dataset: [BDD100K](https://bdd-data.berkeley.edu/).
