# DriveScene V2 Roadmap

## Document Purpose

This document defines the planned scope, experiments, evaluation strategy, and deliverables for DriveScene V2.

DriveScene V1 focuses on:

- object detection
- multi-object tracking
- detector comparison
- confidence-threshold analysis
- scenario analysis
- class analysis
- object-size analysis
- failure analysis
- reproducible evaluation

DriveScene V2 will extend the system from:

> What objects are present, and can they be tracked?

toward:

> Where are the objects relative to the camera, how are they moving, and which objects may require attention?

The primary V2 addition will be per-object depth and distance estimation.

---

# 1. V2 Main Objective

The main goal of DriveScene V2 is to build a more complete camera-based driving perception pipeline that can:

1. Detect road users.
2. Maintain object identities across frames.
3. Estimate relative or approximate metric distance.
4. Estimate whether objects are approaching or moving away.
5. Determine which objects overlap the likely driving path.
6. Produce interpretable risk-related measurements.
7. Evaluate failures honestly across difficult conditions.

The primary V2 research question is:

> Can a monocular camera perception pipeline detect, track, estimate distance, and analyze the relative motion of surrounding road users under diverse driving conditions?

---

# 2. Core V2 Scope

The recommended V2 core scope contains four major additions:

1. Object depth and distance estimation
2. Improved multi-object tracking
3. Approach-rate and time-to-collision estimation
4. Lane or drivable-area context

These features build directly on the completed DriveScene V1 pipeline.

---

# 3. Priority 1: Object Depth and Distance Estimation

## 3.1 Motivation

DriveScene V1 knows:

- the detected object class
- the object's bounding-box location
- the object's bounding-box size
- the detection confidence
- the object's track ID
- how long the object has been tracked
- how the object moves in image coordinates

DriveScene V1 does not know:

- the object's true physical distance
- whether a small box represents a distant object
- whether the object is rapidly approaching
- whether the object is physically close but visually small
- whether a detected object poses an immediate spatial concern

Bounding-box size alone is not a distance measurement.

A small bounding box often represents a distant object, but this is not guaranteed. A physically small nearby object can also occupy a small image area.

---

## 3.2 Relative Depth

The first depth milestone should be relative depth.

Relative depth answers questions such as:

- Which object is closer?
- Which object is farther away?
- Is this pedestrian closer than the parked truck?
- Is the tracked car moving toward or away from the camera?

Relative depth does not necessarily produce meters.

Example output:

```text
Track 14 | car        | depth: near
Track 22 | pedestrian | depth: medium
Track 31 | truck      | depth: far