<div align="center">
<table>
<tr>
<th>📄 FINAL PROJECT PAPER</th>
<th>🎥 PROJECT VIDEO DEMO</th>
</tr>
<tr>
<td align="center"><a href="docs/V1/DriveScene_V1_FinalReport.pdf"><b>👉 VIEW FULL REPORT (PDF) 👈</b></a></td>
<td align="center"><a href="https://www.youtube.com/watch?v=-aNRKurDHWU"><b>▶️ WATCH ON YOUTUBE ▶️</b></a></td>
</tr>
</table>
</div>

# DriveScene V1
### Autonomous Driving Perception and Failure Analysis

**Michael Arrant**

## Project Overview

DriveScene V1 is an independent computer vision
research and engineering project investigating the
performance, limitations, and failure modes of
autonomous driving perception systems.

Rather than simply demonstrating pretrained models,
this project focuses on quantitative evaluation,
controlled experimentation, failure diagnosis, and
model improvement using real-world driving data.

The project investigates three fundamental
perception problems:

- Object detection
- Multi-object tracking
- Road and lane semantic segmentation

## Project Documentary

### Why Self-Driving AI Is Harder Than You Think

[![Watch the DriveScene V1 documentary](https://img.youtube.com/vi/-aNRKurDHWU/hqdefault.jpg)](https://www.youtube.com/watch?v=-aNRKurDHWU)

The documentary presents the experimental methodology,
technical challenges, results, and engineering
decisions behind DriveScene V1.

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

## Perception Architecture

    Driving Images / Video
              |
              +-- Object Detection
              |       YOLOv8 / YOLO11 / RT-DETR
              |              |
              |       Multi-Object Tracking
              |            ByteTrack
              |
              +-- Semantic Segmentation
                      U-Net / DeepLabV3
              |
              v
    Quantitative Evaluation
              |
    Failure Analysis and Experimentation

## Technical Investigations

### 1. Object Detection

- Evaluation of pretrained object detectors.
- Confidence threshold optimization.
- Precision, recall, F1-score, and IoU analysis.
- Performance across lighting and weather conditions.
- Class-level and object-size performance analysis.
- Investigation of missed and incorrect detections.

### 2. Multi-Object Tracking

- Integration of YOLO and ByteTrack.
- Comparison of raw and tracked detections.
- Investigation of detection loss during tracking.
- Track confirmation and activation experiments.
- Tracker confidence threshold tuning.
- Identity-switch analysis.
- Image resolution experiments.

### 3. Semantic Segmentation

- Dataset and segmentation-mask preparation.
- U-Net implementation and training from scratch.
- Investigation of background-class collapse.
- Class-weighted loss and foreground Dice loss.
- Transfer learning using DeepLabV3.
- Comparison of class-level segmentation performance.

## Selected Experimental Results

### Object Detection Benchmark

| Model | Confidence | Precision | Recall | F1 | Mean matched IoU |
|---|---:|---:|---:|---:|---:|
| YOLOv8m | 0.20 | 0.796 | 0.709 | 0.750 | 0.828 |
| YOLO11m | 0.20 | 0.807 | 0.695 | 0.747 | 0.831 |
| RT-DETR-L | 0.40 | 0.819 | 0.580 | 0.679 | 0.840 |

Results correspond to selected confidence thresholds
on the project's development benchmark.

[View detector benchmark plots](results/benchmark/plots/)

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

[View tracking comparison results](results/benchmark/raw_vs_tracked_overall.csv)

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

- [Overall detector metrics](results/benchmark/plots/01_overall_detector_metrics.pdf)
- [Confidence threshold sweep](results/benchmark/plots/02_confidence_threshold_sweep.pdf)
- [Time-of-day performance](results/benchmark/plots/03_timeofday_f1.pdf)
- [Class-level F1 scores](results/benchmark/plots/04_class_level_f1.pdf)
- [Object-size recall](results/benchmark/plots/05_object_size_recall.pdf)
- [Raw YOLO versus ByteTrack](results/benchmark/plots/06_raw_yolo_vs_bytetrack.pdf)

## Repository Structure

    DriveScene_V1/
    |-- configs/          Tracker configurations
    |-- data/manifests/   Dataset selection manifests
    |-- docs/V1/          Technical report and documentation
    |-- results/         Experimental results and plots
    |-- src/             Training, inference and evaluation
    |-- requirements.txt
    +-- README.md

## Getting Started

Clone the repository:

    git clone https://github.com/HiHammy/DriveScene_V1.git
    cd DriveScene_V1

Create a Python virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

The original datasets must be obtained separately
from their official sources. Dataset manifests,
experimental scripts, and evaluation results are
included in this repository.

Consult the technical report and project development
log for the experimental methodology and setup.

## Documentation

- [Final Technical Report](docs/V1/DriveScene_V1_FinalReport.pdf)
- [Original Project Specification](docs/V1/DriveScene_v1_Assignment.pdf)
- [Engineering Development Log](docs/V1/V1_project_log.md)
- [DriveScene V2 Roadmap](docs/V1/v2_roadmap.md)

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

## Future Work: DriveScene V2

DriveScene V2 builds upon the findings of V1,
extending the project toward more advanced scene
understanding, including:

- Transformer-based semantic segmentation.
- Improved lane representation.
- Monocular depth estimation.
- Camera calibration and geometric projection.
- Three-dimensional spatial understanding.

## Technologies

Python | PyTorch | OpenCV | Ultralytics |
YOLOv8 | YOLO11 | RT-DETR | ByteTrack |
U-Net | DeepLabV3 | BDD100K

## Dataset Acknowledgment

This research uses the BDD100K driving dataset.

Official dataset website: https://bdd-data.berkeley.edu/

## Author

Michael Arrant

Independent engineering project focused on computer
vision, machine learning, autonomous systems,
and experimental validation.
