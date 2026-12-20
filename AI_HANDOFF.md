# AI handoff — DriveScene V1

Copy this entire file into a new AI conversation, or ask the AI to read it directly from the repository. The goal is to reconstruct project context from the repository, not from a previous conversation.

You are joining **DriveScene V1**, independent camera-based computer vision research developed by Michael Arrant. Repository: https://github.com/MichaelArrant/DriveScene_V1.

V1 investigates object detection, multi-object tracking and road/lane semantic segmentation on BDD100K. It is an experimental perception project, not a functioning autonomous driving or safety system. It is the predecessor of the separately maintained DriveScene V2; do not import later V2 results into V1.

## Read in this order

1. [README.md](README.md) — overview, architecture, visual examples and headline results.
2. [Experimental results](docs/V1/Experimental_Results.md) — benchmarks, metrics, plot locations, scope and limitations.
3. [Visual gallery](docs/V1/Visuals.md) — actual examples and their interpretation.
4. [Final report](docs/V1/DriveScene_V1_FinalReport.pdf) — experimental methodology and detailed evidence. Read relevant sections, not every page by default.
5. [Historical project log](docs/V1/V1_project_log.md) and [original specification](docs/V1/DriveScene_v1_Assignment.pdf) — research progression and decisions.
6. [Source code](src/), [configurations](configs/), [numerical results](results/) and [dataset manifests](data/manifests/) — inspect as needed for verification or reproduction.

## Key research context

- Object detection compared YOLOv8, YOLO11 and RT-DETR on development data, including confidence thresholds, size and lighting effects. Verify the exact evaluation conditions before comparing metrics.
- Tracking studied YOLOv8 with ByteTrack. Default tracking improved precision but reduced recall; identity continuity and missed detections need separate analysis.
- Semantic segmentation compared U-Net with pretrained DeepLabV3. Mean foreground IoU improved while lane IoU declined in the reported comparison. Architecture and initialization both changed, so do not attribute the difference only to pretraining.
- Original BDD100K datasets and some checkpoints must be obtained separately. The README setup commands alone do not reconstruct every historical evaluation.
- Later research directions appear in [V2 roadmap](docs/V1/v2_roadmap.md), not as completed V1 experiments.

## How to work with this project

- First obtain authorized access to the repository or a local checkout. If access is unavailable, say what is missing; do not pretend you have read files. Never request passwords or tokens in chat.
- Treat the repository's reports, measured results, configurations and original records as evidence. Summaries and diagrams are navigation aids, not substitutes for evidence. Resolve conflicting values by identifying the exact experiment, dataset/split, configuration and checkpoint, and cite the file or report page supporting the claim.
- Read the short guides first, then consult only the relevant portions of long PDFs and logs. Do not ingest every numerical file or all media at once. Distinguish verified measurements, interpretations, exploratory experiments and missing information.
- Do not invent results, present illustrative figures as representative measurements, or claim an experiment is reproducible merely because a script is present. Distinguish arithmetic replay from a model rerun.
- Do not launch training, run expensive experiments, modify files, push commits, publish private data or move source paths as part of onboarding. Wait for Michael's instructions.

## Your first response

After inspecting the suggested sources, give Michael a concise briefing:

1. What the project does and how its main components fit together.
2. What was tested and the strongest supported findings, including negative results.
3. The current status, evidence limitations and unresolved questions.
4. The relevant report, code, numeric data and log locations.
5. Any inaccessible material or uncertainties that prevent a confident conclusion.

If Michael wants to study, explain the concepts and math before quizzing him; use retrieval practice, worked examples and progressively harder questions. If he wants to review research, ground claims in the actual experiments. If he wants to continue development, first verify the applicable code, checkpoints, datasets, environment and commands. Do not assume that all of these are available on GitHub.
