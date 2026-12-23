# Multi-Object Tracking — Visual Gallery

**Earlier observations (t−2, t−1) → Current observation (t)**

![Illustrative top-down view of vehicles retaining IDs 17 and 24 across three successive observations.](../../assets/v1-multi-object-tracking-concept.jpg)

*Concept illustration — Faded vehicles represent earlier observations; solid vehicles represent the current observation. Each vehicle retains its ID (17 or 24) across time, illustrating temporal association rather than independent detections. This illustration is shared with DriveScene V2; actual V1 research outputs appear in the gallery.*

**[Capability Overview](README.md) · [Capability Report (PDF excerpt)](Report_Excerpt.pdf)**

## How to read this gallery

Use YOLOv8m detections with ByteTrack to associate detections across frames. Compare raw detector outputs with tracker outputs, then investigate detection survival, track activation, confidence settings and identity errors. [Read the experimental results and comparisons](../../Experimental_Results.md#tracking-failure-investigation).

## Actual archived research examples

![YOLO and ByteTrack model predictions showing object IDs](../../assets/object-tracking.jpg)

ByteTrack attempts to assign persistent identities to detections across a sequence. Here, ID 71 labels the silver car directly ahead; 0.91 is its displayed confidence. A single frame illustrates the labels, not identity persistence or tracking accuracy.

Source: archived documentary comparison video, C:/Users/Michael/DriveScene-Video/public/comparison.mp4, displayed frame 91 of 202 (model-prediction half). The original side-by-side video compares human annotations with model output. See the [documentary](https://www.youtube.com/watch?v=-aNRKurDHWU) and [tracking results](../../../../results/benchmark/raw_vs_tracked_overall.csv).

## Track ID 71 across frames

The preceding original frame 91 and these two additional sampled frames come from the prediction half of the saved 202-frame comparison.mp4. The ID label persists in all three shown observations. This is an illustrative identity example, not proof of every intermediate association or an aggregate tracking metric.

### Earlier observation — exported frame 86

The silver car ahead is labeled ID 71, with displayed detector confidence 0.90.

[![Earlier observation — exported frame 86](../../assets/gallery/multi-object-tracking/track-sequence-frame-086.jpg)](../../assets/gallery/multi-object-tracking/track-sequence-frame-086.jpg)

### Later observation — exported frame 96

The same silver car appears closer and retains ID 71, with displayed confidence 0.93.

[![Later observation — exported frame 96](../../assets/gallery/multi-object-tracking/track-sequence-frame-096.jpg)](../../assets/gallery/multi-object-tracking/track-sequence-frame-096.jpg)

## Additional tracking scenes

Original annotated documentary chapter stills. These are tracked outputs, not raw detector-only outputs.

### Daytime traffic

A saved documentary frame showing tracker IDs and confidence labels. Boxes can be incorrect even when IDs are assigned.

[![Daytime traffic](../../assets/gallery/multi-object-tracking/track-day.jpg)](../../assets/gallery/multi-object-tracking/track-day.jpg)

### Rainy nighttime traffic

Track labels are sparse and visual contrast is weak. Absence of a box is not proof that the road is clear.

[![Rainy nighttime traffic](../../assets/gallery/multi-object-tracking/track-rain.jpg)](../../assets/gallery/multi-object-tracking/track-rain.jpg)

### Highway traffic

A bright highway view shows IDs assigned to several road users; a single frame demonstrates output format rather than identity continuity.

[![Highway traffic](../../assets/gallery/multi-object-tracking/track-highway.jpg)](../../assets/gallery/multi-object-tracking/track-highway.jpg)

## Failure cases and configuration trade-offs

### Severe end-to-end miss — original report Figure 12

Left: human annotations and unmatched targets. Right: retained YOLOv8m + ByteTrack predictions. The end-to-end pipeline misses many supported targets; this does not isolate which stage caused each miss.

[![Severe end-to-end miss — original report Figure 12](../../assets/gallery/multi-object-tracking/track-severe-failure.jpg)](../../assets/gallery/multi-object-tracking/track-severe-failure.jpg)

### Dense traffic and pedestrian miss — original report Figure 13

The archived selected frame records 2 true positives, 2 false positives and 20 false negatives. The nearby pedestrian on the right is missed.

[![Dense traffic and pedestrian miss — original report Figure 13](../../assets/gallery/multi-object-tracking/track-dense-failure.jpg)](../../assets/gallery/multi-object-tracking/track-dense-failure.jpg)

### Small and distant image-space objects — original report Figure 14

The larger foreground vehicle is retained, while numerous smaller objects are missed. Do not interpret the image sizes as measured distance.

[![Small and distant image-space objects — original report Figure 14](../../assets/gallery/multi-object-tracking/track-small-object-failure.jpg)](../../assets/gallery/multi-object-tracking/track-small-object-failure.jpg)

### Default, immediate and tuned activation

Three original annotated output videos at the same exported frame position (81). Compare visible boxes and IDs; this is an illustrative configuration comparison, not a frame-derived benchmark. Exported video playback is not a runtime measurement.

[![Default, immediate and tuned activation](../../assets/gallery/multi-object-tracking/track-rain-variants.jpg)](../../assets/gallery/multi-object-tracking/track-rain-variants.jpg)

## Measured tracking-isolation comparison

### Raw detector versus default tracked output

On the benchmark, precision increased while recall and F1 decreased. These are box-matching detection metrics on the two output streams, not direct measures of ID consistency.

[![Raw detector versus default tracked output](../../assets/gallery/multi-object-tracking/plot-06_raw_yolo_vs_bytetrack.png)](../../assets/gallery/multi-object-tracking/plot-06_raw_yolo_vs_bytetrack.png)

[Original tracking results](../../Experimental_Results.md#tracking-failure-investigation) · [V1 Home](../../../../README.md)
