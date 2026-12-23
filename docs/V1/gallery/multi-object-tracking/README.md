# Multi-Object Tracking — Capability Overview

**Earlier frame (left) → Later frame (right)**

[![Illustrative earlier and later road-camera frames with matching ID 12 and ID 24.](../../assets/v1-multi-object-tracking-concept.jpg)](Visuals.md)

*Concept illustration — Left: earlier frame. Right: later frame. The same vehicles retain the same IDs (12 and 24) as their positions change. This illustrates association across time, rather than independent detection in just one frame. Not a measured research output.*

**Research question:** Can detections be associated across successive frames while retaining useful observations and persistent object identities?

**What we tried:** YOLOv8m detections with ByteTrack; raw-versus-tracked comparisons and investigation of track activation, confidence settings, lost detections and identity switches.

**Decision:** Treat the default tracking configuration as a precision–recall trade-off, not an unqualified improvement over detection alone, and investigate why detections are lost.

**Headline result:** Compared with raw YOLOv8m, default ByteTrack output increased precision from 0.749 to 0.885 but reduced recall from 0.736 to 0.498; F1 fell from 0.743 to 0.637.

**What this does not prove:** These box-matching statistics do not by themselves quantify identity persistence, and a single tracked still cannot establish tracking accuracy or operational reliability.

## Research materials

**[Visual Gallery](Visuals.md) · [Capability Report (PDF excerpt, 16 pages)](Report_Excerpt.pdf)**

The capability report reproduces selected original V1 report pages; shared methodology and limitations may overlap other excerpts.

## Supporting evidence

- [Experimental results](../../Experimental_Results.md#tracking-failure-investigation) — measured development comparisons.
- [Raw versus tracked results](../../../../results/benchmark/raw_vs_tracked_overall.csv) · [Comparison plot](../../../../results/benchmark/plots/06_raw_yolo_vs_bytetrack.pdf)
- [Project development log](../../V1_project_log.md)
- [Source code](../../../../src/) · [Configurations](../../../../configs/)

[Full V1 Technical Report (46 pages)](../../DriveScene_V1_FinalReport.pdf) · [V1 Home](../../../../README.md)
