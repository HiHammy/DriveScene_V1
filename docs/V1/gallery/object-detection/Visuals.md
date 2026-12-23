# Object Detection — Visual Gallery

![Illustrative class-labeled boxes around vehicles and a pedestrian.](../../assets/v1-object-detection-concept.jpg)

*Concept illustration — Recognizing object classes and bounding boxes in a single camera frame, not linking identities over time. Not a measured research output.*

**[Capability Overview](README.md) · [Capability Report (PDF excerpt)](Report_Excerpt.pdf)**

## How to read this gallery

Compare YOLOv8, YOLO11 and RT-DETR on BDD100K development data by evaluating confidence thresholds, precision, recall, F1 and matched bounding-box overlap. YOLOv8m was the detector carried into the tracking investigation. [Read the experimental results and comparisons](../../Experimental_Results.md#object-detection-benchmark).

## Actual archived research examples

![Raw YOLOv8m detections with class labels and confidence scores](../../assets/object-detection.jpg)

The detector estimates a class and bounding box for each object in a single camera frame. Teal boxes identify vehicles; yellow boxes identify people. The decimal is the model's confidence score, not a guarantee that the detection is correct.

Source: BDD100K validation image b2edfbf5-e0fc7810.jpg; saved [YOLOv8m predictions](../../../../results/yolov8m_conf_015/yolo_predictions.csv), filtered for display at confidence ≥ 0.20. Boxes and confidence values come directly from the archived CSV; no new inference was run.

## Additional detector outputs across driving conditions

These overlays were rendered from the original saved YOLOv8m raw prediction CSV and matching BDD100K validation images. Confidence ≥ 0.20; the six benchmark road-user classes are displayed. They are actual archived model predictions, not new inference, human annotations, or independently scored examples. Cases were selected to illustrate different conditions, not ranked by performance.

### Urban street — mixed road users

Look for the car, person and motorcycle boxes; confidence values are individual detector scores. BDD100K validation image b1ff4656-ebcfeb35.jpg; 4 retained displayed boxes.

[![Urban street — mixed road users](../../assets/gallery/object-detection/detect-urban-day.jpg)](../../assets/gallery/object-detection/detect-urban-day.jpg)

### Daylight highway

Compare large nearby vehicles with small distant detections. BDD100K validation image b205eb4d-f84aaa1a.jpg; 11 retained displayed boxes.

[![Daylight highway](../../assets/gallery/object-detection/detect-highway-day.jpg)](../../assets/gallery/object-detection/detect-highway-day.jpg)

### Residential street

A low-confidence box over the ego vehicle hood illustrates why a visible prediction is not automatically correct. BDD100K validation image b1dce572-c6a8cb5e.jpg; 13 retained displayed boxes.

[![Residential street](../../assets/gallery/object-detection/detect-residential-day.jpg)](../../assets/gallery/object-detection/detect-residential-day.jpg)

### Nighttime city street

Darkness reduces visual detail; a large box near the bottom is a potential false detection. BDD100K validation image b1ceb32e-3f481b43.jpg; 8 retained displayed boxes.

[![Nighttime city street](../../assets/gallery/object-detection/detect-city-night.jpg)](../../assets/gallery/object-detection/detect-city-night.jpg)

### Rain at night

Headlights, reflections and windshield droplets make recognition difficult. BDD100K validation image b23f7012-32d284ce.jpg; 8 retained displayed boxes.

[![Rain at night](../../assets/gallery/object-detection/detect-rain-night.jpg)](../../assets/gallery/object-detection/detect-rain-night.jpg)

### Highway — snowy metadata cohort

Roadside snow is visible; foreground and distant boxes show different object scales. BDD100K validation image b5cd3939-4a911068.jpg; 15 retained displayed boxes.

[![Highway — snowy metadata cohort](../../assets/gallery/object-detection/detect-snowy-highway.jpg)](../../assets/gallery/object-detection/detect-snowy-highway.jpg)

### Dawn or dusk

Glare and backlighting challenge detection; the large bus receives a different class label. BDD100K validation image b394dd7a-db2b62a1.jpg; 4 retained displayed boxes.

[![Dawn or dusk](../../assets/gallery/object-detection/detect-dawn-dusk.jpg)](../../assets/gallery/object-detection/detect-dawn-dusk.jpg)

### Parking-lot scene

Many vehicle candidates appear in one frame, with varied box sizes and confidences. BDD100K validation image b2b70230-bad4ff6e.jpg; 20 retained displayed boxes.

[![Parking-lot scene](../../assets/gallery/object-detection/detect-parking-lot.jpg)](../../assets/gallery/object-detection/detect-parking-lot.jpg)

[View image IDs and displayed-box provenance](../../assets/gallery/object-detection/detection-gallery-provenance.json).

## Measured detector comparisons

Web viewing copies of the original benchmark PDFs. The eight individual illustrations above are from a separate saved validation-image prediction sample; the aggregate benchmark figures are not calculated from those eight selected images.

### Overall detector comparison

Precision, recall and F1 at the selected confidence thresholds on the 12-sequence development benchmark. The YOLOv8m and YOLO11m F1 scores are very close.

[![Overall detector comparison](../../assets/gallery/object-detection/plot-01_overall_detector_metrics.png)](../../assets/gallery/object-detection/plot-01_overall_detector_metrics.png)

### Confidence-threshold sweep

The best measured F1 depends on the confidence cutoff. Thresholds were selected on the same development benchmark, not independently held out.

[![Confidence-threshold sweep](../../assets/gallery/object-detection/plot-02_confidence_threshold_sweep.png)](../../assets/gallery/object-detection/plot-02_confidence_threshold_sweep.png)

### Performance by time of day

All three detectors show lower F1 at night on this benchmark.

[![Performance by time of day](../../assets/gallery/object-detection/plot-03_timeofday_f1.png)](../../assets/gallery/object-detection/plot-03_timeofday_f1.png)

### Performance by object class

Compare the six road-user classes; bicycle and motorcycle support is limited.

[![Performance by object class](../../assets/gallery/object-detection/plot-04_class_level_f1.png)](../../assets/gallery/object-detection/plot-04_class_level_f1.png)

### Recall by annotated box size

Small image-space objects were harder to recover. Box size is not a metric distance estimate.

[![Recall by annotated box size](../../assets/gallery/object-detection/plot-05_object_size_recall.png)](../../assets/gallery/object-detection/plot-05_object_size_recall.png)

[Original benchmark plots and numerical results](../../Experimental_Results.md#object-detection-benchmark) · [V1 Home](../../../../README.md)
