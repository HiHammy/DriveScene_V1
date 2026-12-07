DriveScene Topics to Revisit

Purpose

This file records technical topics that came up during the DriveScene tracking work but are not required to finish the current version of the project.

The goal is to avoid losing these topics while also avoiding getting stuck in theory before completing the system.

Topics to Study Later

Kalman filter intuition and basic equations

Motion-state covariance and uncertainty

Detection-to-track association costs

Hungarian / linear assignment algorithms

ByteTrack track lifecycle:

new

active

lost

removed

ByteTrack threshold behavior:

track_high_thresh

track_low_thresh

new_track_thresh

match_thresh

track_buffer

Ultralytics tracking implementation details, only where needed

How Deeply Do I Need to Understand This?

Enough for DriveScene V1

For the current project, I should be able to explain:

YOLO produces detections for each frame.

ByteTrack links detections across frames and assigns persistent IDs.

A motion model predicts where existing objects should appear next.

A matching step pairs predicted tracks with new detections.

Thresholds decide which detections can begin or continue tracks.

Aggressive thresholds can improve precision while hurting recall.

I do not need to derive the Kalman filter, implement the Hungarian algorithm from scratch, or understand every line of Ultralytics before completing V1.

Important Before Deeper Tracker Modification

Before substantially changing ByteTrack or building a custom tracker, I should understand:

what state the tracker predicts

what covariance represents

how IoU or other association costs are computed

how one-to-one assignment works

why tracks become lost or removed

how threshold changes affect precision, recall, and ID switches

Important for DriveScene V2

These topics become more important if V2 includes:

custom temporal recovery of missed detections

modified track association

motion prediction

occlusion handling

multi-camera fusion

shared world coordinates

custom tracking algorithms

Project Plan

DriveScene V1

Complete and document the current single-camera perception benchmark:

diagnose recall loss

tune or improve the tracker

compare detectors

evaluate by class and object size

inspect failure cases

expand the benchmark after the pipeline is stable

produce final results and documentation

DriveScene V2

Build a larger and more original perception system after V1 is complete:

custom temporal perception improvements

depth and bird's-eye-view representation

multi-camera fusion

persistent scene or world model

motion prediction

simplified offline planning

Role of ChatGPT

ChatGPT can help write code, explain algorithms, and inspect results, but I should still understand enough to:

explain what each major system component does

justify experimental choices

recognize when a result is suspicious

interpret precision, recall, F1, and tracking metrics

defend the project in an interview or technical discussion

The goal is not to memorize every implementation detail. The goal is to understand the system well enough to reason about it and verify that the code is doing what I claim.

Future Review Questions

When revisiting these topics, I should be able to answer:

What does the Kalman filter predict in an object tracker?

What does covariance represent?

How is a new detection compared with an existing track?

Why is global one-to-one assignment better than greedy matching?

What causes a track to become lost or removed?

Why can ByteTrack increase precision while reducing recall?

Which tracker thresholds matter most for difficult low-confidence scenes?

When would a custom tracking algorithm be justified?

Current Decision

Continue DriveScene V1 now.

Return to these topics after the current system is complete, or earlier if tracker modification requires deeper understanding.

Another seprate topic make sure you understand the terminal commands and how we're appling it
CAT, GREP, MKDIR

Also make sure you study ultralidics
