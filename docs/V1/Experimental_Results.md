# DriveScene V1 — Experimental results

[Project overview](../../README.md) · [Technical report](DriveScene_V1_FinalReport.pdf) · [Project log](V1_project_log.md)

The detailed benchmark tables, plots and scope below were retained from the previous README. These are development-benchmark results, not a final independent test or a safety certification.

## Experimental Scope

| Metric | Value |
|---|---:|
| Driving sequences evaluated | 12 |
| Total benchmark source frames | 2,329 |
| Frames with ground-truth objects | 2,316 |
| Labeled object instances | 27,922 |
| Object categories | 6 |
| Detector architectures compared | 3 |
| Segmentation architectures evaluated | 2 |
| Segmentation training images | 160 |
| Segmentation validation images | 40 |

Dataset: BDD100K.

## Selected Experimental Results

### Object Detection Benchmark

| Model | Confidence | Precision | Recall | F1 | Mean matched IoU |
|---|---:|---:|---:|---:|---:|
| YOLOv8m | 0.20 | 0.796 | 0.709 | 0.750 | 0.828 |
| YOLO11m | 0.20 | 0.807 | 0.695 | 0.747 | 0.831 |
| RT-DETR-L | 0.40 | 0.819 | 0.580 | 0.679 | 0.840 |

Results correspond to selected confidence thresholds
on the project's development benchmark.

[View detector benchmark plots](../../results/benchmark/plots/)

### Tracking Failure Investigation

| Configuration | Precision | Recall | F1 |
|---|---:|---:|---:|
| Raw YOLOv8m | 0.749 | 0.736 | 0.743 |
| Default ByteTrack output | 0.885 | 0.498 | 0.637 |

The tracking system improved detection precision
but substantially reduced recall.

This motivated further investigation into tracker
activation, confidence thresholds, and detection
survival across challenging driving conditions.

[View tracking comparison results](../../results/benchmark/raw_vs_tracked_overall.csv)

### Semantic Segmentation

| Class | U-Net | DeepLabV3 |
|---|---:|---:|
| Background IoU | 0.874 | 0.909 |
| Main drivable area IoU | 0.431 | 0.562 |
| Alternative drivable area IoU | 0.156 | 0.216 |
| Lane IoU | 0.160 | 0.138 |
| Mean foreground IoU | 0.249 | 0.305 |

DeepLabV3 achieved stronger overall foreground
segmentation performance, although lane segmentation
remained a significant challenge.

Architecture and initialization both changed between
these experiments, so the improvement cannot be
attributed exclusively to transfer learning.

## Benchmark Visualizations

- [Overall detector metrics](../../results/benchmark/plots/01_overall_detector_metrics.pdf)
- [Confidence threshold sweep](../../results/benchmark/plots/02_confidence_threshold_sweep.pdf)
- [Time-of-day performance](../../results/benchmark/plots/03_timeofday_f1.pdf)
- [Class-level F1 scores](../../results/benchmark/plots/04_class_level_f1.pdf)
- [Object-size recall](../../results/benchmark/plots/05_object_size_recall.pdf)
- [Raw YOLO versus ByteTrack](../../results/benchmark/plots/06_raw_yolo_vs_bytetrack.pdf)

## Limitations

DriveScene V1 is an experimental perception project,
not a complete autonomous driving system.

- No vehicle control or trajectory planning.
- No metric depth or velocity estimation.
- No controlled real-time inference benchmark.
- Limited segmentation training dataset.
- No independent final test benchmark.
- Continued performance degradation under
  challenging lighting and small-object conditions.

## Technologies

Python | PyTorch | OpenCV | Ultralytics |
YOLOv8 | YOLO11 | RT-DETR | ByteTrack |
U-Net | DeepLabV3 | BDD100K

## Dataset Acknowledgment

This research uses the BDD100K driving dataset.

Official dataset website: https://bdd-data.berkeley.edu/

## Related material

- [Original project specification](DriveScene_v1_Assignment.pdf)
- [V2 roadmap (historical)](v2_roadmap.md)
- [Raw data (numerical data, plot inputs and results)](../../results/)
