# Multi-Object Tracking — Capability Overview

**Earlier observations (t−2, t−1) → Current observation (t)**

[![Illustrative top-down view of vehicles retaining IDs 17 and 24 across three successive observations.](../../assets/v1-multi-object-tracking-concept.jpg)](Visuals.md)

*Concept illustration — Faded vehicles represent earlier observations; solid vehicles represent the current observation. Each vehicle retains its ID (17 or 24) across time, illustrating temporal association rather than independent detections. This illustration is shared with DriveScene V2; actual V1 research outputs appear in the gallery.*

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
