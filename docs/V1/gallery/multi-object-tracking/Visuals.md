# Multi-Object Tracking — Visual Gallery

**Earlier frame (left) → Later frame (right)**

![Illustrative earlier and later road-camera frames with matching ID 12 and ID 24.](../../assets/v1-multi-object-tracking-concept.jpg)

*Concept illustration — Left: earlier frame. Right: later frame. The same vehicles retain the same IDs (12 and 24) as their positions change. This illustrates association across time, rather than independent detection in just one frame. Not a measured research output.*

[Capability Overview](README.md) · [All visual galleries](../../Visuals.md) · [Technical report](../../DriveScene_V1_FinalReport.pdf) · [Experimental results](../../Experimental_Results.md#tracking-failure-investigation)

## How to read this gallery

Use YOLOv8m detections with ByteTrack to associate detections across frames. Compare raw detector outputs with tracker outputs, then investigate detection survival, track activation, confidence settings and identity errors. [Read the experimental results and comparisons](../../Experimental_Results.md#tracking-failure-investigation).

## Actual archived research examples

![YOLO and ByteTrack model predictions showing object IDs](../../assets/object-tracking.jpg)

ByteTrack attempts to assign persistent identities to detections across a sequence. Here, ID 71 labels the silver car directly ahead; 0.91 is its displayed confidence. A single frame illustrates the labels, not identity persistence or tracking accuracy.

Source: archived documentary comparison video, C:/Users/Michael/DriveScene-Video/public/comparison.mp4, displayed frame 91 of 202 (model-prediction half). The original side-by-side video compares human annotations with model output. See the [documentary](https://www.youtube.com/watch?v=-aNRKurDHWU) and [tracking results](../../../../results/benchmark/raw_vs_tracked_overall.csv).
