# DriveScene V1 - 2026

![Illustration of camera-based driving perception with vehicle and pedestrian detection, tracking, and road segmentation](docs/V1/assets/banner.jpg)

Independent computer vision research by **Michael Arrant**. DriveScene V1 investigates how camera-based perception detects objects, follows them over time and identifies road and lane regions using BDD100K driving data. The emphasis is on measuring performance, understanding failure cases and evaluating improvements — **not a road-ready driving system**.

## Explore DriveScene V1

- **[Visual Gallery & Research Overviews](docs/V1/Visuals.md)** — Explore the three core perception capabilities, research methods, experimental results and visual demonstrations.
- **[Project Video Overview](https://www.youtube.com/watch?v=-aNRKurDHWU)** — Watch a walkthrough of the perception pipeline and research findings.
- **[Full Technical Report (PDF)](docs/V1/DriveScene_V1_FinalReport.pdf)** — Review the detailed methodology, quantitative evaluation and engineering limitations.

## Project overview

Three core computer vision capabilities:

## Object Detection

[Capability Overview](docs/V1/gallery/object-detection/README.md) · [Visual Gallery](docs/V1/gallery/object-detection/Visuals.md)

Recognize vehicles, pedestrians and other objects in a camera image. Each bounding box shows where the model believes an object is, its predicted class and confidence score.

![Actual V1 YOLOv8m detection output with boxes and confidence scores](docs/V1/assets/object-detection.jpg)

## Multi-Object Tracking

[Capability Overview](docs/V1/gallery/multi-object-tracking/README.md) · [Visual Gallery](docs/V1/gallery/multi-object-tracking/Visuals.md)

Follow detected objects over successive frames, assigning an ID to each object. In this example, ID 71 is the silver car ahead; tracking aims to retain that identity as the scene changes.

![Actual V1 YOLO and ByteTrack output with track identities](docs/V1/assets/object-tracking.jpg)

## Road and Lane Semantic Segmentation

[Capability Overview](docs/V1/gallery/road-lane-segmentation/README.md) · [Visual Gallery](docs/V1/gallery/road-lane-segmentation/Visuals.md)

Classify individual image pixels to estimate the layout of the road. In the DeepLabV3 prediction below, blue marks the main drivable area, purple marks alternative drivable area and yellow marks lane markings. The colored areas are model estimates, not verified safe driving space.

![Actual V1 DeepLabV3 road and lane segmentation prediction](docs/V1/assets/road-lane-segmentation.jpg)

[Explore the visual gallery and original comparisons](docs/V1/Visuals.md).

## Perception architecture

![DriveScene V1 camera perception architecture: detector comparison, YOLOv8m and ByteTrack tracking, U-Net and DeepLabV3 segmentation, and evaluation](docs/V1/assets/perception-architecture.png)

## Technical investigations

- **Object detection:** Compared YOLOv8, YOLO11 and RT-DETR; examined confidence thresholds, lighting, weather, object size and detection errors.
- **Multi-object tracking:** Investigated detections lost during tracking, activation rules, confidence settings, identity switches and image resolution.
- **Semantic segmentation:** Prepared training masks, investigated U-Net background collapse and loss functions, and compared U-Net with pretrained DeepLabV3.

## Selected experimental results

| Research area | Main finding |
|---|---|
| Object detection | YOLOv8m reached F1 = 0.750 at confidence 0.20 on the development benchmark, narrowly ahead of YOLO11m (0.747). |
| Multi-object tracking | Default ByteTrack increased precision from 0.749 to 0.885 but reduced recall from 0.736 to 0.498. |
| Road and lane segmentation | DeepLabV3 improved mean foreground IoU from 0.249 to 0.305 versus U-Net, but lane IoU decreased from 0.160 to 0.138. |

F1 balances precision and recall. IoU measures overlap with the reference annotation. These are measured development-benchmark results; the segmentation comparison changed both architecture and initialization.

[Detailed results, benchmark plots and experimental scope](docs/V1/Experimental_Results.md)

## Documentation

| Research material | Where to find it |
|---|---|
| Technical report | [Final report (PDF)](docs/V1/DriveScene_V1_FinalReport.pdf) |
| Visual demonstrations | [Gallery](docs/V1/Visuals.md) · [Documentary](https://www.youtube.com/watch?v=-aNRKurDHWU) |
| Historical project log | [Development log](docs/V1/V1_project_log.md) |
| Experimental results and plots | [Results guide](docs/V1/Experimental_Results.md) |
| Source code and configurations | [Source code](src/) · [Configurations](configs/) |
| Raw data (numerical data, plot inputs and results) | [Results](results/) · [Dataset manifests](data/manifests/) |
| Original project specification | [Assignment (PDF)](docs/V1/DriveScene_v1_Assignment.pdf) |

## Getting started

Clone the repository and install the dependencies:

```bash
git clone https://github.com/MichaelArrant/DriveScene_V1.git
cd DriveScene_V1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Obtain the original BDD100K datasets separately from the [official dataset website](https://bdd-data.berkeley.edu/). The repository includes dataset selection manifests, experimental scripts and evaluation results, but not the full datasets or every original model checkpoint.

Consult the [technical report](docs/V1/DriveScene_V1_FinalReport.pdf) and [development log](docs/V1/V1_project_log.md) for the original experimental methodology and setup. The commands above install dependencies; they do not by themselves reproduce all historical experiments.
