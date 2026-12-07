# DriveScene Project Log

## 2026-06-07

Created initial DriveScene project folder structure.

Tesla footage collection is temporarily blocked because the car / USB footage is not currently available.

Created the initial `clips.csv` manifest header at:

```text
data/manifests/clips.csv
```

Added a placeholder folder for the public dataset path:

```text
data/bdd100k_sample/
```

Current project priority:

1. Build the public-dataset side of the data pipeline.
2. Add a small BDD100K sample/subset.
3. Build manifest and frame-extraction scripts.
4. Add Tesla clips later when the car / USB footage is available.

Important rule:

Do not start model work yet. No YOLO, ByteTrack, MiDaS, or segmentation models until the data pipeline exists.

## 2026-06-07 Late Session

Completed BDD100K public dataset foundation.

Downloaded and extracted BDD100K 100K image validation split:
- 10,000 validation images extracted
- 10,000 validation label JSON files extracted
- 10,000 image/label pairs matched successfully

Created a 200-sample working subset:
- `data/bdd100k_sample/images/val`
- `data/bdd100k_sample/labels/detection`
- `data/manifests/bdd100k_sample_manifest.csv`

Fixed the label parser after discovering that BDD100K labels store objects under:

```text
frames[0].objects


## Tomorrow’s first step

Run:

```bash
open results/label_sanity_check

## 2026-06-16

Manually inspected the 12 generated BDD100K label sanity-check images in:

```text
results/label_sanity_check/


## Next real step

Now we **do not jump straight into YOLO** until we fix the Python environment.

Your earlier OpenCV install upgraded NumPy globally and may have broken TensorFlow compatibility. So the next step is:

> Create a clean virtual environment just for DriveScene.

That keeps this project separate from your homework / TensorFlow setup.

## 2026-06-16 YOLO Baseline Inference

Completed the first YOLO baseline inference pass on the 200-image BDD100K working sample.

### What was completed

Created and ran:

```text
src/run_yolo_baseline.py
```

This script loads the BDD100K sample manifest, runs a pretrained YOLOv8n object detector on each raw image, saves the predicted bounding boxes to a CSV file, and writes annotated example images for visual inspection.

Input:

```text
data/manifests/bdd100k_sample_manifest.csv
data/bdd100k_sample/images/val/
```

Output:

```text
results/yolo_baseline/yolo_predictions.csv
results/yolo_baseline/annotated/
```

Run summary:

```text
Images processed: 200
Predictions saved: 1307
Images with at least one prediction: 190 / 200
Images with zero predictions: 10
Average predictions per image: 6.54
```

Top predicted classes:

```text
car: 979
person: 138
traffic light: 90
truck: 62
bus: 21
motorcycle: 5
```

The model also predicted a few strange/non-driving classes such as handbag, fire hydrant, bird, clock, kite, and backpack. These will need to be filtered or handled during evaluation.

### Important interpretation

This step proves that YOLO inference works on the BDD100K working sample.

It does not prove that YOLO is accurate.

At this stage, the system has only produced predictions. We have not yet compared those predictions against the BDD100K ground-truth labels.

### Visual observations

The annotated YOLO outputs show that the model generally detects obvious cars, trucks, buses, people, and some traffic lights.

However, the outputs also show realistic failure conditions:

* low-light scenes
* blurry frames
* small distant objects
* partially occluded vehicles
* weak traffic-light/sign detection
* occasional strange false-positive classes

These issues are useful because the project is focused on robustness and failure analysis, not just creating a polished demo.

### Key issue discovered

YOLO and BDD100K do not use identical class names.

Example mapping needed:

```text
BDD car             -> YOLO car
BDD truck           -> YOLO truck
BDD bus             -> YOLO bus
BDD person          -> YOLO person
BDD bike            -> YOLO bicycle
BDD motor           -> YOLO motorcycle
BDD traffic light   -> YOLO traffic light
```

Classes such as BDD traffic sign, lane markings, and drivable-area labels should not be blindly compared against YOLO predictions yet, because the pretrained YOLO model does not have a matching generic class for every BDD category.

### Next steps

1. Define a clean class-mapping layer between BDD100K ground-truth labels and YOLO prediction classes.
2. Write an evaluation script that compares YOLO predictions against BDD ground truth.
3. Compute first baseline metrics:

   * IoU
   * true positives
   * false positives
   * false negatives
   * precision
   * recall
   * missed-object counts
4. Break results down by scenario:

   * daytime
   * night
   * dawn/dusk
   * clear
   * rainy
   * city street
   * highway
5. Start a failure log for examples where YOLO misses obvious objects or hallucinated wrong classes.

### Engineering note

Using YOLO through a library is acceptable, but the project cannot become a black-box library demo. We need to understand what YOLO is doing at a high level, why it fails, and how its predictions are evaluated against ground truth.


## 2026-06-16 YOLO Baseline Evaluation

Completed the first YOLO-vs-BDD100K ground-truth evaluation.

Ran:

```bash
python src/evaluate_yolo_baseline.py

Model: YOLOv8n pretrained
Dataset: 200-image BDD100K validation sample
IoU threshold: 0.5
Prediction confidence threshold: 0.25
Evaluated classes: bicycle, bus, car, motorcycle, person, traffic light, truck

True positives: 933
False positives: 364
False negatives: 2170
Precision: 0.719
Recall: 0.301
F1: 0.424

car precision: 0.774
car recall: 0.379

person precision: 0.696
person recall: 0.270

traffic light precision: 0.456
traffic light recall: 0.070

truck precision: 0.371
truck recall: 0.247


## Next step

Do **not** train yet.

Next we inspect:

```bash
head -10 results/yolo_baseline/evaluation/failure_candidates.csv
cat results/yolo_baseline/evaluation/scenario_metrics.csv
cat results/yolo_baseline/evaluation/class_metrics.csv

## 2026-06-16 YOLO Baseline, Confidence Ablation, and Model-Size Ablation

Completed the first full object-detection evaluation loop for the DriveScene project.

This included:

* Running YOLOv8n on the 200-image BDD100K validation sample
* Evaluating predictions against BDD100K ground-truth labels
* Computing IoU-based true positives, false positives, and false negatives
* Computing precision, recall, and F1 score
* Running a confidence-threshold ablation
* Running a model-size ablation from YOLOv8n to YOLOv8s
* Breaking down performance by time of day, weather, and scene type
* Generating failure-candidate images for later manual review

### Evaluation setup

Dataset:

```text
BDD100K validation sample
Number of images: 200
Ground truth: BDD100K detection labels
```

Evaluated classes:

```text
bicycle, bus, car, motorcycle, person, traffic light, truck
```

Ignored for now:

```text
lane markings
drivable-area labels
traffic signs
unmapped YOLO/COCO classes
```

Evaluation rule:

```text
A prediction counts as correct only if:
1. The predicted class matches the mapped BDD100K class
2. The predicted box has IoU >= 0.5 with a ground-truth box
```

### Baseline result: YOLOv8n, confidence 0.25

Command:

```bash
python src/run_yolo_baseline.py --device cpu --conf 0.25 --out-dir results/yolo_baseline

python src/evaluate_yolo_baseline.py \
  --predictions results/yolo_baseline/yolo_predictions.csv \
  --out-dir results/yolo_baseline/evaluation
```

Result:

```text
Model: YOLOv8n
Confidence threshold: 0.25
IoU threshold: 0.5

True positives: 933
False positives: 364
False negatives: 2170

Precision: 0.719
Recall: 0.301
F1: 0.424
```

Initial interpretation:

YOLOv8n had decent precision but poor recall. When it predicted an object, it was often correct, but it missed many labeled objects.

The weakest class was traffic light detection:

```text
traffic light precision: 0.456
traffic light recall: 0.070
```

This means the baseline found only about 7% of the labeled traffic lights.

### Confidence-threshold ablation

The first controlled experiment changed only the YOLO confidence threshold while keeping the model fixed as YOLOv8n.

| Model   | Confidence | Predictions | Precision | Recall |    F1 |
| ------- | ---------: | ----------: | --------: | -----: | ----: |
| YOLOv8n |       0.25 |        1307 |     0.719 |  0.301 | 0.424 |
| YOLOv8n |       0.15 |        2084 |     0.540 |  0.359 | 0.431 |
| YOLOv8n |       0.10 |        2905 |     0.431 |  0.398 | 0.414 |

Conclusion:

Lowering the confidence threshold increased recall, but it also created many more false positives. The best YOLOv8n F1 score happened at confidence 0.15, but the improvement over the original baseline was small.

```text
YOLOv8n conf 0.25 F1: 0.424
YOLOv8n conf 0.15 F1: 0.431
YOLOv8n conf 0.10 F1: 0.414
```

Engineering interpretation:

The low recall problem is not only a confidence-threshold issue. Lowering confidence helps slightly, but the nano model still misses too many objects.

### Model-size ablation: YOLOv8n vs YOLOv8s

The next experiment changed the model size from YOLOv8n to YOLOv8s.

| Model   | Confidence | Predictions | Precision | Recall |    F1 |
| ------- | ---------: | ----------: | --------: | -----: | ----: |
| YOLOv8n |       0.25 |        1307 |     0.719 |  0.301 | 0.424 |
| YOLOv8n |       0.15 |        2084 |     0.540 |  0.359 | 0.431 |
| YOLOv8s |       0.25 |        1680 |     0.725 |  0.388 | 0.506 |
| YOLOv8s |       0.15 |        2411 |     0.591 |  0.452 | 0.512 |

Best current run:

```text
Model: YOLOv8s
Confidence threshold: 0.15
IoU threshold: 0.5

True positives: 1402
False positives: 970
False negatives: 1701

Precision: 0.591
Recall: 0.452
F1: 0.512
```

Important conclusion:

Increasing model size helped much more than only lowering confidence.

YOLOv8s at confidence 0.25 improved recall while keeping precision high:

```text
YOLOv8n conf 0.25:
Precision: 0.719
Recall: 0.301
F1: 0.424

YOLOv8s conf 0.25:
Precision: 0.725
Recall: 0.388
F1: 0.506
```

This means the larger model was genuinely finding more correct objects, not just producing more noisy boxes.

### Best current class-level result: YOLOv8s, confidence 0.15

```text
class_name       TP     FP     FN     precision     recall     F1

bicycle           6      8     11       0.429        0.353    0.387
bus              17     32     23       0.347        0.425    0.382
car            1060    543    941       0.661        0.530    0.588
motorcycle        4      3      3       0.571        0.571    0.571
person          149    119    207       0.556        0.419    0.478
traffic light   118    198    471       0.373        0.200    0.261
truck            48     67     45       0.417        0.516    0.462
```

Key class-level observations:

* Cars are the strongest major class so far.
* Trucks improved substantially with YOLOv8s.
* People improved but still have many misses.
* Traffic lights remain the weakest important class.
* Traffic-light recall improved from 0.070 to 0.200, but this is still poor.

### Scenario breakdown: YOLOv8s, confidence 0.15

Time-of-day results:

| Time of day | Images | Precision | Recall |    F1 |
| ----------- | -----: | --------: | -----: | ----: |
| Dawn/dusk   |     16 |     0.633 |  0.463 | 0.535 |
| Daytime     |    111 |     0.618 |  0.500 | 0.553 |
| Night       |     73 |     0.521 |  0.358 | 0.424 |

Important finding:

Night scenes are clearly worse than daytime scenes.

```text
Daytime F1: 0.553
Night F1:   0.424
```

This supports a real autonomy-style failure mode:

```text
The detector performs worse in low-light conditions.
```

Weather results:

| Weather       | Images | Precision | Recall |    F1 |
| ------------- | -----: | --------: | -----: | ----: |
| Clear         |    106 |     0.582 |  0.414 | 0.484 |
| Overcast      |     28 |     0.646 |  0.469 | 0.544 |
| Partly cloudy |      9 |     0.560 |  0.457 | 0.503 |
| Rainy         |      8 |     0.532 |  0.404 | 0.459 |
| Snowy         |     22 |     0.632 |  0.470 | 0.539 |
| Undefined     |     27 |     0.564 |  0.560 | 0.562 |

Weather conclusions are preliminary because some categories have very small sample counts.

Scene results:

| Scene       | Images | Precision | Recall |    F1 |
| ----------- | -----: | --------: | -----: | ----: |
| City street |    134 |     0.586 |  0.445 | 0.506 |
| Highway     |     39 |     0.592 |  0.428 | 0.497 |
| Parking lot |      2 |     0.718 |  0.500 | 0.589 |
| Residential |     25 |     0.599 |  0.511 | 0.552 |

Scene conclusions are also preliminary. Parking lot has only 2 images, so that result should not be treated as reliable yet.

### Worst failure candidates

The current failure-candidate ranking comes from:

```bash
head -20 results/yolov8s_conf_015/evaluation/failure_candidates.csv
```

The top failure image was:

```text
sample_id: bcf55067-920ad457
weather: clear
scene: residential
time_of_day: daytime

ground-truth objects: 45
predicted objects: 19
true positives: 11
false positives: 8
false negatives: 34
precision: 0.579
recall: 0.244
failure_score: 76
```

Several of the worst failures are dense scenes with many labeled objects. This suggests that missed objects, especially small or distant objects, are a major source of poor recall.

### Current engineering conclusion

The project now has a real baseline evaluation pipeline:

```text
BDD100K images
→ BDD100K ground-truth labels
→ YOLO predictions
→ IoU matching
→ precision / recall / F1
→ scenario breakdown
→ failure-candidate list
```

The main conclusions so far are:

1. YOLOv8n is a useful but weak baseline.
2. Lowering the confidence threshold increases recall but also increases false positives.
3. YOLOv8s improves performance much more than confidence tuning alone.
4. YOLOv8s at confidence 0.15 has the best current F1 score.
5. Night scenes perform worse than daytime scenes.
6. Traffic lights remain the weakest important driving class.
7. The next step is visual failure analysis, not training.

### Current best model setting

For best F1:

```text
YOLOv8s, confidence threshold 0.15
```

For cleaner visual predictions:

```text
YOLOv8s, confidence threshold 0.25
```

### Next step

Do not train yet.

Next step is manual failure review.

Open the best run’s annotated images:

```bash
open results/yolov8s_conf_015/annotated
```

Inspect the worst failure candidates:

```bash
head -20 results/yolov8s_conf_015/evaluation/failure_candidates.csv
```

Then manually classify the failure types:

```text
small object
far object
night / low light
occlusion
dense scene
missed traffic light
false positive
class confusion
ground-truth labeling issue
```

The goal is to build a failure database before deciding whether to tune image size, try larger models, try different detectors, or fine-tune.

## 2026-06-17 Failure Case Rendering and Ground-Truth Comparison

Continued failure analysis for the best current YOLO run:

```text
Model: YOLOv8s
Confidence threshold: 0.15
Dataset: 200-image BDD100K validation sample
```

### Goal

The previous evaluation showed that YOLOv8s at confidence 0.15 had the best current overall F1 score, but the CSV metrics alone did not visually explain *why* certain images failed.

The goal of this step was to create visual failure-review artifacts showing:

```text
ground truth labels vs YOLO predictions
```

### Worst failure cases selected

Used the top-ranked images from:

```text
results/yolov8s_conf_015/evaluation/failure_candidates.csv
```

Initial failure-review batch:

```text
bcf55067-920ad457
c1557ff7-0103f652
bdd0049d-8c592c39
b7e98aaf-df117cd8
```

These were not the only failed images. They were the top 4 worst cases from the 200-image sample.

### Raw worst-case images copied

Created a small working folder:

```text
results/yolov8s_conf_015/worst_failures/
```

Copied the four raw image files into that folder for easier inspection.

### Ground-truth rendering

Generated a ground-truth visualization for the first failure case using the BDD100K label JSON.

Ground truth boxes were drawn in green.

Example output:

```text
results/yolov8s_conf_015/worst_failures_gt/bcf55067-920ad457_ground_truth.jpg
```

This showed that the image had many labeled objects, including small/far pedestrians, cars, and traffic lights.

### YOLO prediction rendering

Generated a YOLO prediction visualization from the saved prediction CSV.

Important: YOLO was not re-run for this image. The visualization was created from the already-saved predictions in:

```text
results/yolov8s_conf_015/yolo_predictions.csv
```

YOLO boxes were drawn in red.

### Reusable script created

Created a reusable rendering script:

```text
src/render_failure_case.py
```

This script takes a sample ID and generates:

```text
ground-truth image
YOLO prediction image
side-by-side comparison image
```

Example command:

```bash
python src/render_failure_case.py --sample-id bcf55067-920ad457
```

Output folder:

```text
results/yolov8s_conf_015/failure_rendered/
```

Example generated outputs:

```text
bcf55067-920ad457_ground_truth.jpg
bcf55067-920ad457_yolo_predictions.jpg
bcf55067-920ad457_comparison.jpg
```

The same script was then run for the other three selected worst cases.

### Failure summary card

Created a text summary for the first failure case to make the comparison easier to understand without manually counting boxes.

Example output:

```text
results/yolov8s_conf_015/failure_rendered/bcf55067-920ad457_summary.txt
```

For sample `bcf55067-920ad457`, the summary showed:

```text
GT objects:        45
YOLO predictions:  19
True positives:    11
False positives:   8
False negatives:   34
Precision:         0.579
Recall:            0.244
```

Missed objects included:

```text
person: 17
traffic light: 10
car: 7
```

### Key insight

The raw image looked reasonable at first glance, but the ground-truth overlay showed many small and difficult labeled objects.

This explains why the image was ranked as a major failure case:

```text
The detector missed many small, distant, or visually difficult objects,
especially pedestrians and traffic lights.
```

### Engineering takeaway

This step turned the evaluation from only numerical metrics into visual failure analysis.

The project now supports this workflow:

```text
failure_candidates.csv
→ select worst sample ID
→ render ground truth
→ render YOLO predictions
→ compare side by side
→ write failure summary
```

This makes the failure analysis more interpretable and useful for a future report or portfolio presentation.

### Next step

Improve `src/render_failure_case.py` so it also automatically writes the failure summary text file for each rendered sample.

Then use the script to review the top 10–20 failure cases and classify common failure types:

```text
small object
far object
night / low light
occlusion
dense scene
missed traffic light
false positive
class confusion
possible ground-truth metadata issue
```

## b803d91d-17b149ce

Failure tags:

- snowy scene
- dense city street
- missed traffic lights
- missed small/far cars
- missed pedestrians
- false positives

Observed failure:

- YOLO detected some major cars and pedestrians.
- It missed many small traffic lights and several vehicles.
- False positives appeared across cars, people, traffic lights, bus, and truck.

Main takeaway:

Even in daytime, dense snowy city scenes produce many misses. Traffic lights remain a repeated weak point.

## b2b70230-bad4ff6e

Failure tags:

* parking lot
* small/far objects
* missed traffic lights
* missed cars
* false positives

Observed failure:

* YOLO detected some cars but missed many labeled cars.
* Many traffic lights were labeled in ground truth but not detected by YOLO.
* Some predictions appear to confuse nearby vehicles or partial vehicles.

Main takeaway:

This case shows that even in daytime, distant traffic lights and parked/partial cars are difficult for the detector.

---

## b803d91d-17b149ce

Failure tags:

* snowy scene
* dense city street
* missed traffic lights
* missed cars
* missed pedestrians
* false positives

Observed failure:

* YOLO detected some major cars and pedestrians.
* It missed many traffic lights and several smaller vehicles.
* Snow, clutter, and dense objects make the scene harder.
* False positives appeared across multiple classes.

Main takeaway:

Even in daytime, dense snowy city scenes create many misses. Traffic lights remain a repeated weak point.

---

## bb97c366-2adf3cdc

Failure tags:

* overcast city street
* dense scene
* missed cars
* missed pedestrians
* missed bicycles
* missed traffic lights

Observed failure:

* YOLO detected some pedestrians and cars but missed many others.
* Bicycles were especially weak.
* The scene contains many small objects spread across the frame.
* The model struggles with mixed object types in dense urban traffic.

Main takeaway:

This is a dense urban mixed-object failure. The issue is not just night conditions; object density and small object scale also hurt performance.
# Pattern Summary After Initial Failure Review

Repeated failure modes observed:

- Traffic lights are repeatedly missed, especially when small, far away, or visually cluttered.
- Small/far cars are often missed, even in daytime.
- Dense urban scenes create many false negatives because there are many labeled objects.
- Night scenes reduce recall, especially for traffic lights and distant vehicles.
- Snow/overcast/lighting clutter can make daytime scenes difficult too.
- Some false positives appear around the hood, reflections, partial vehicles, and edge regions.

Current conclusion:

YOLOv8m improves overall performance compared with YOLOv8s and YOLOv8n, but the hardest cases remain difficult. The remaining failures are not random; they are concentrated around small objects, dense scenes, traffic lights, low-light conditions, and partial/occluded vehicles.

Next experiment direction:

Compare YOLOv8m against the previous YOLOv8s results and decide whether the next improvement should target model size, image resolution, or domain-specific fine-tuning.

## 2026-06-18 YOLOv8m Comparison and Failure Pattern Review

Tested YOLOv8m on the same 200-image BDD100K validation sample.

Best balanced result so far:

- Model: YOLOv8m
- Confidence threshold: 0.25
- Precision: 0.757
- Recall: 0.435
- F1: 0.552

Best raw F1 result so far:

- Model: YOLOv8m
- Confidence threshold: 0.15
- Precision: 0.623
- Recall: 0.498
- F1: 0.553

Main conclusion:

YOLOv8m outperformed YOLOv8n and YOLOv8s, but the hardest failure cases did not disappear. Several top failure images were shared between YOLOv8s and YOLOv8m, which suggests these scenes are genuinely difficult rather than just weak-model artifacts.

Repeated failure patterns:

- missed traffic lights
- missed small/far cars
- missed pedestrians in dense scenes
- night/low-light recall loss
- dense urban scenes producing many false negatives
- false positives around reflections, partial vehicles, and edge regions

Current interpretation:

Model size helps, but remaining failures are concentrated around small-object detection, traffic lights, dense scenes, and low-light conditions.

Next project direction:

Move beyond object detection and begin lane/drivable-area visualization using BDD100K labels.

## Road and Lane Mask Generation

We have **not run a segmentation model yet**.

What we did was convert BDD100K’s ground-truth labels into masks that a future segmentation model can train on.

Each image has a matching JSON label file containing the correct road information. The JSON already provides points in image coordinates:

* `x` = horizontal position
* `y` = vertical position
* `(0, 0)` = top-left of the image
* Drivable-area points form polygons
* Lane points form lines or polylines

The script creates a blank mask with the same width and height as the original image. Initially, every pixel is `0`.

It then:

1. Connects the drivable-area points and fills the polygon with `1`.
2. Fills alternative drivable areas with `2`.
3. Connects lane points and draws them with `3`.
4. Leaves everything else as `0`.

Mask classes:

* `0` = background
* `1` = main drivable area
* `2` = alternative or adjacent drivable area
* `3` = lane marking or road boundary

A mask is simply an image-sized grid where every pixel stores a class number instead of a normal RGB color.

The preview colors are only used so humans can understand the mask:

* Blue = main drivable area
* Purple = alternative drivable area
* Yellow = lanes
* No overlay = background

This process is standard for semantic segmentation. Polygon labels are commonly converted into pixel masks before training.

This differs from the earlier YOLO work:

* Object detection predicts boxes around cars, people, traffic lights, and other objects.
* Semantic segmentation assigns a class to individual pixels.

The current road masks do not label cars. Cars are part of the object-detection pipeline.

All 200 masks were generated and saved under:

`data/bdd100k_sample/masks/road/`

## Road Segmentation Training and Tiny Overfit Test

### Objective

The goal of this section is to train a U-Net that converts a normal driving image into a pixel-level road mask:

* `0` = background
* `1` = main drivable area
* `2` = alternative or adjacent drivable area
* `3` = lane marking or boundary

### Initial Baseline

A small U-Net was trained on 160 training images and evaluated on 40 validation images.

The initial model reached approximately 83.8% pixel accuracy, but visual inspection showed that it predicted background for every pixel. This happened because approximately 82.7% of the training pixels were background, allowing an all-background model to achieve misleadingly high accuracy.

### Weighted-Loss Attempt

Class weights were added to cross-entropy loss so mistakes on drivable areas, alternative areas, and lanes received larger penalties.

The model still predicted only background on validation images. This showed that weighted cross-entropy alone was not enough.

### Tiny Overfit Test

To verify that the model and training pipeline were functioning, the U-Net was trained repeatedly on only four images containing all four classes.

The tiny test used:

* Weighted cross-entropy loss
* Foreground Dice loss
* Adam optimizer
* Learning rate of `0.0005`
* 500 training updates

The model reached its strongest result at approximately epoch 430:

* Pixel accuracy: about `97.3%`
* Mean IoU: about `82.2%`
* Background IoU: `0.973`
* Main drivable IoU: `0.932`
* Alternative-area IoU: `0.935`
* Lane IoU: `0.450`

Training became unstable after this point, but the script saved the checkpoint with the lowest loss before the collapse.

### Conclusion

The tiny overfit test was successful. The model learned the approximate shapes and locations of the road regions and lane boundaries instead of predicting only background.

This confirms that the following components work:

* Image-mask pairing
* Dataset and DataLoader
* U-Net forward pass
* Loss calculation
* Backpropagation
* Optimizer weight updates
* Checkpoint saving and reloading
* Prediction visualization

The predictions are still imperfect, especially for thin lane markings, but the underlying pipeline is functional.

The next step is to apply the improved training strategy to all 160 training images using combined weighted cross-entropy and Dice loss, a lower learning rate, gradient clipping, early stopping, and per-class IoU evaluation.


## Full-Dataset Road Segmentation Baseline

The improved U-Net was trained on 160 images and evaluated on 40 unseen validation images.

Training used:

* Weighted cross-entropy loss
* Foreground Dice loss
* Adam optimizer
* Learning rate of `0.0005`
* Gradient clipping
* Per-class IoU evaluation
* Best-checkpoint saving

The model initially predicted mostly background, but gradually began learning the foreground classes.

Best result after 20 epochs:

* Background IoU: `0.866`
* Main drivable IoU: `0.363`
* Alternative-area IoU: `0.053`
* Lane IoU: `0.135`
* Overall mean IoU: `0.354`
* Foreground mean IoU: `0.183`

Validation visualizations showed that the model can identify the general road corridor and some lane structure on unseen images. However, predictions remain noisy and fragmented. The model frequently confuses main and alternative drivable areas, produces overly thick lane predictions, and performs poorly on nighttime scenes.

This is a legitimate working baseline because it produces meaningful predictions on unseen validation images, but the segmentation system is not complete yet.

The best checkpoint was saved at:

`models/road_segmentation_unet_full_best.pt`

The next step is to continue training from this checkpoint with a lower learning rate rather than restarting from random weights.

## Small U-Net Road Segmentation Baseline — Final Result

### Objective

Train a segmentation model that predicts four pixel classes from a driving image:

* `0` = background
* `1` = main drivable area
* `2` = alternative or adjacent drivable area
* `3` = lane marking or boundary

### Initial Failure

The first U-Net model predicted background for almost every pixel. This produced approximately `83.8%` pixel accuracy only because about `82.7%` of the dataset pixels were background.

This showed that pixel accuracy alone was misleading.

### Improvements Tried

The training process was improved by adding:

* Class-weighted cross-entropy loss
* Foreground Dice loss
* Lower learning rates
* Gradient clipping
* Per-class IoU metrics
* Learning-rate reduction
* Early stopping
* Best-checkpoint saving

A four-image overfit test confirmed that the Dataset, DataLoader, U-Net, loss calculation, backpropagation, optimizer, and checkpoint pipeline were functioning correctly.

### Full-Dataset Training

The model was trained using:

* 160 training images
* 40 unseen validation images
* A small U-Net trained from scratch

Best validation results:

* Background IoU: approximately `0.874`
* Main drivable IoU: approximately `0.431`
* Alternative-area IoU: approximately `0.156`
* Lane IoU: approximately `0.160`
* Foreground mean IoU: approximately `0.249`

### Visual Result

The final model learned meaningful road structure and no longer predicted only background. It identified some road corridors and lane boundaries on unseen images.

However, the predictions remained noisy:

* Main and alternative drivable areas were often confused.
* Lane predictions were too thick and fragmented.
* False foreground regions appeared on buildings, vehicles, sky, and other objects.
* Nighttime performance was especially poor.
* Additional training improved foreground IoU but also increased false-positive regions.

### Conclusion

The road-segmentation pipeline is working, but the small U-Net has likely reached the limit of what it can learn from only 160 training images while being trained from random initialization.

This model is preserved as the small U-Net baseline:

`models/road_segmentation_unet_small_baseline_final.pt`

The next experiment will use a stronger segmentation architecture with a pretrained encoder and compare it fairly against this baseline.

## Transition to a Pretrained DeepLabV3 Segmentation Model

### Why Change Models?

The small U-Net baseline confirmed that the complete road-segmentation pipeline was functioning correctly. It successfully loaded the BDD100K images and masks, completed backpropagation, learned meaningful road structure, and produced predictions on unseen validation images.

However, the final model remained limited by several problems:

* The model was trained from random initialization.
* Only 160 images were available for training.
* Main and alternative drivable areas were frequently confused.
* Lane predictions were thick and fragmented.
* False foreground regions appeared outside the road.
* Additional training improved foreground IoU only slightly while increasing visual noise.
* Nighttime scenes remained particularly difficult.

The small U-Net reached a best foreground mean IoU of approximately `0.249`. Its predictions demonstrated that the pipeline worked, but continuing to train the same architecture was unlikely to produce a major improvement.

### New Architecture

The next model is DeepLabV3 with a MobileNetV3-Large backbone.

This is a different CNN-based semantic-segmentation architecture from the small U-Net.

The model contains three main conceptual components:

1. **MobileNetV3-Large backbone**

   The backbone extracts useful visual features from the input image, including edges, textures, shapes, object structure, and scene context.

2. **DeepLabV3 segmentation system**

   DeepLabV3 uses dilated or atrous convolutions to examine a larger region of the image without excessively reducing spatial resolution.

3. **Atrous Spatial Pyramid Pooling**

   The model examines features at multiple effective scales. This may help recognize both large nearby road regions and smaller distant roadway or lane features.

### Pretrained Weights

The model begins with approximately 42.3 MB of pretrained weights instead of random parameters.

These weights are millions of numerical values learned during previous semantic-segmentation training. They encode useful general visual knowledge, but they do not directly represent the four DriveScene classes.

The original model predicts 21 classes. Its final classifier is therefore replaced with a new four-class output layer:

* `0` = background
* `1` = main drivable area
* `2` = alternative or adjacent drivable area
* `3` = lane marking or boundary

The new output layer must learn the DriveScene classes, while the rest of the model begins with previously learned visual features.

This process is known as transfer learning.

### Experimental Comparison

The comparison will preserve the following conditions:

* The same 160 training images
* The same 40 validation images
* The same segmentation masks
* The same four output classes
* The same image resolution
* The same class-weighted cross-entropy and Dice-loss approach
* The same per-class IoU and foreground mean-IoU metrics
* The same validation examples for visual comparison

The major changes are the network architecture and the use of pretrained weights.

Because both architecture and initialization are changing, this experiment does not isolate architecture alone. Instead, it evaluates whether a practical pretrained segmentation system can outperform the small U-Net baseline under the limited-data conditions of this project.

### Hypothesis

The pretrained DeepLabV3 model is expected to:

* Generalize better to unseen validation images
* Produce more coherent drivable-area predictions
* Reduce random foreground fragmentation
* Learn useful results with fewer project-specific examples
* Outperform the small U-Net foreground mean IoU of approximately `0.249`

Thin lane markings may remain challenging because the lane class represents only a small fraction of the total pixels.

The small U-Net will remain preserved as the from-scratch baseline for all future comparisons.


## DeepLabV3-MobileNetV3 Road Segmentation Result

### Experimental Setup

The small U-Net baseline was replaced with a pretrained DeepLabV3 model using a MobileNetV3-Large backbone.

The comparison preserved:

* The same 160 training images
* The same 40 validation images
* The same four segmentation classes
* The same image resolution
* The same weighted cross-entropy and foreground Dice loss
* The same validation split and evaluation metrics

Training occurred in two stages:

1. Train the DeepLabV3 segmentation head while freezing the pretrained backbone.
2. Unfreeze the complete model and fine-tune it using a lower learning rate.

The full 28-epoch experiment completed in under 30 minutes using Apple MPS.

### Quantitative Results

| Metric              | Small U-Net | DeepLabV3 |
| ------------------- | ----------: | --------: |
| Background IoU      |       0.874 |     0.909 |
| Drivable IoU        |       0.431 |     0.562 |
| Alternative IoU     |       0.156 |     0.216 |
| Lane IoU            |       0.160 |     0.138 |
| Foreground mean IoU |       0.249 |     0.305 |

DeepLabV3 improved foreground mean IoU from approximately `0.249` to `0.305`, representing an improvement of about 22% relative to the U-Net baseline.

The best checkpoint occurred at global epoch 24.

### Visual Evaluation

The DeepLabV3 predictions were visibly more coherent than the small U-Net predictions.

Observed improvements included:

* More continuous drivable-area regions
* Better alignment with the overall roadway
* Fewer false predictions on buildings and sky
* Better generalization across residential, urban, highway, and dusk scenes
* Reduced fragmentation compared with the small U-Net

Remaining weaknesses included:

* Lane predictions were too thick
* Main and alternative drivable regions were sometimes confused
* Thin lane markings remained difficult
* Dark nighttime scenes still produced fragmented or incorrect predictions

### Conclusion

DeepLabV3-MobileNetV3 is the new primary road-area segmentation model for DriveScene.

The pretrained architecture produced both a measurable metric improvement and a clear visual improvement over the small U-Net trained from scratch.

The small U-Net remains preserved as the baseline. A heavier segmentation backbone may be evaluated later as an optional architecture ablation, but the project will now proceed to additional autonomous-driving perception components rather than continuing indefinite segmentation-model tuning.


## BDD100K MOT Ground-Truth Availability Limitation

### Data Downloaded

The project downloaded the BDD100K MOT validation image archive:

`images20-track-val-1.zip`

Inspection of the archive confirmed that it contains ordered tracking-frame sequences under:

`bdd100k/images/track/val/<sequence_id>/`

Each sequence contains numbered image frames that can be processed sequentially by an object detector and tracker.

### Missing Ground Truth

The project does not currently have the corresponding BDD100K MOT ground-truth annotations.

The missing annotation package is normally referred to as:

`MOT 2020 Labels`

The expected annotations would be stored under a structure similar to:

`bdd100k/labels/box_track_20/val/`

These annotations provide:

* Ground-truth bounding boxes for each frame
* Object classes
* Persistent object identities across frames
* Occlusion and truncation information
* The information required to measure identity switches and tracking accuracy

The downloaded `Detection 2020 Labels` archive is not a substitute. Those labels primarily describe objects in individual BDD100K keyframes and do not provide persistent identities throughout the MOT frame sequences.

### Current Availability Problem

At the time of this project, the official BDD100K download portal provides the MOT image sequences but does not expose a working download for the MOT 2020 ground-truth labels.

An older direct archive location was also unavailable.

This is an external dataset-availability limitation rather than a DriveScene pipeline failure.

### Consequences

Without ground-truth tracking labels, DriveScene can still:

* Run YOLO detections on every frame
* Associate detections using ByteTrack
* Assign persistent predicted track IDs
* Produce annotated videos
* Export predicted tracks to CSV
* Inspect lost tracks, fragmented tracks, and apparent ID changes visually
* Test performance across daytime, nighttime, highway, and urban sequences

However, the project cannot yet make rigorous BDD100K benchmark claims involving:

* Ground-truth identity switches
* ID precision or recall
* IDF1
* MOTA
* HOTA
* Mostly-tracked or mostly-lost objects
* Official comparison against published BDD100K tracking results

Any BDD100K tracking results produced without annotations must therefore be described as qualitative tracking demonstrations rather than fully benchmarked tracking evaluation.

### Mitigation Plan

The project will not conceal or ignore this limitation.

The planned approach is:

1. Use the available BDD100K MOT sequences to develop and visually analyze the YOLO plus ByteTrack pipeline.
2. Continue searching for a verified copy of the official BDD100K MOT labels.
3. If the official labels remain unavailable, obtain tracking ground truth through one of the following:

   * Manually annotate a smaller DriveScene tracking subset with persistent IDs.
   * Use another autonomous-driving tracking benchmark with available official labels, such as the KITTI tracking training set.
4. Clearly separate qualitative BDD100K demonstrations from quantitative ground-truth evaluation in all reports and portfolio material.

### Current Status

BDD100K MOT images: available

BDD100K MOT ground-truth labels: unavailable

ByteTrack development: possible

Official BDD100K tracking evaluation: currently blocked

## BDD100K MOT Ground Truth — Resolution

The earlier BDD100K MOT ground-truth availability problem was resolved through a research mirror.

The original Berkeley download portal did not expose a working MOT 2020 Labels download, and an older mirror could not be reached. A converted COCO-format version of the BDD100K MOT validation annotations was subsequently obtained from the MASA research project.

Downloaded annotation file:

`data/bdd100k_source/downloads/bdd_box_track_val_cocofmt.json`

The file is approximately 112 MB and contains:

* 200 validation videos
* 39,973 ordered frame records
* 465,512 ground-truth annotations
* 8 tracked object categories

The included categories are:

* Pedestrian
* Rider
* Car
* Truck
* Bus
* Train
* Motorcycle
* Bicycle

Each image record contains:

* `video_id`
* `frame_id`
* `file_name`
* Image width and height
* A unique image identifier

Each annotation contains:

* `image_id`
* `category_id`
* `instance_id`
* Original Scalabel identifier
* Ground-truth bounding box
* Bounding-box area
* Crowd and ignore flags

The `instance_id` field provides the persistent object identity required to associate the same ground-truth object across multiple frames.

### Provenance

This file is not the original Berkeley MOT-label archive. It is a COCO-format conversion distributed by the MASA research project for BDD100K tracking evaluation.

Its organization is consistent with the official BDD100K conversion process, which converts the per-video `box_track_20` annotations into one COCO-style JSON file.

The converted annotations will be retained locally and will not be uploaded to GitHub.

### Updated Project Status

BDD100K MOT frame sequences: available

BDD100K MOT validation ground truth: available in converted COCO format

Persistent ground-truth identities: available

Qualitative ByteTrack evaluation: possible

Quantitative tracking evaluation: possible

Potential metrics include:

* False positives
* False negatives
* Identity switches
* IDF1
* MOTA
* HOTA
* Track fragmentation

Before calculating benchmark metrics, DriveScene will verify that the sequence names and frame filenames in the annotation JSON exactly match the downloaded MOT image archive.


## YOLO and ByteTrack Tracking Pipeline

### Purpose

The tracking stage extends the earlier still-image object-detection work to ordered frame sequences.

The goal is no longer only to detect objects in one image. The system must also determine whether an object seen in a new frame is the same physical object that appeared in previous frames.

### YOLO Responsibility

YOLOv8m processes each frame and produces object detections.

For each detected object, YOLO provides:

* Object class
* Detection confidence
* Bounding-box coordinates

Example:

`car | confidence 0.87 | bounding box [x1, y1, x2, y2]`

The object class and confidence displayed in the annotated tracking video come from YOLO.

YOLO is a convolutional neural-network object detector. It identifies what the object is and where it appears in the current frame.

### ByteTrack Responsibility

ByteTrack receives YOLO detections from consecutive frames and attempts to associate them over time.

For example:

* Frame 1: YOLO detects a car and ByteTrack assigns `Track ID 12`.
* Frame 2: YOLO detects a nearby car box and ByteTrack determines that it is probably the same object.
* Frame 3: the car moves again, but ByteTrack continues using `Track ID 12`.

ByteTrack is responsible for the persistent track ID.

For a displayed label such as:

`car 0.87 ID 12`

the components come from:

* `car` — YOLO
* `0.87` — YOLO confidence
* `ID 12` — ByteTrack

ByteTrack does not determine whether an object is a car, truck, pedestrian, or bicycle. YOLO performs that classification.

### How ByteTrack Works Conceptually

ByteTrack maintains a set of active tracks and compares new detections against them.

It approximately performs the following steps:

1. Predict where an existing tracked object is likely to appear in the next frame.
2. Compare new YOLO bounding boxes against existing tracks.
3. Match detections to tracks using location, motion, and bounding-box overlap.
4. Retain lower-confidence detections when they help preserve a partially hidden or difficult track.
5. Assign a new track ID when a detection cannot be matched to an existing object.
6. Remove a track after the object has been missing for too many frames.

ByteTrack is primarily a tracking and association algorithm rather than another image-classification neural network.

### Library Implementation

DriveScene does not implement the full ByteTrack algorithm from scratch.

The project uses the ByteTrack implementation included with the Ultralytics library.

The tracking call is made through:

```python
results = model.track(
    source=frame,
    persist=True,
    tracker="bytetrack.yaml",
)
```

Important arguments include:

* `tracker="bytetrack.yaml"` — selects ByteTrack
* `persist=True` — preserves tracking state between consecutive frames
* `boxes.id` — returns the predicted persistent track IDs

Ultralytics also required the `lap` package for assignment and matching calculations. This dependency was installed automatically during the first smoke test.

### DriveScene Code Responsibility

Although the underlying YOLO and ByteTrack algorithms come from Ultralytics, DriveScene code manages the complete pipeline.

The project code:

* Reads BDD100K frames in chronological order
* Sends each frame to YOLO and ByteTrack
* Preserves tracker state across frames
* Extracts object classes, confidence values, boxes, and IDs
* Writes predicted tracks to CSV
* Draws detections and track IDs onto each frame
* Combines the annotated frames into an MP4
* Prepares predictions for comparison with BDD100K ground truth

### Ground Truth Versus Prediction

The BDD100K ground truth stores human-created values such as:

* Ground-truth object class
* Ground-truth bounding box
* Persistent `instance_id`
* Frame and video identifiers

The raw JPG frames do not contain visible boxes. The boxes exist as numerical coordinates in the annotation JSON and must be rendered onto the images by DriveScene.

The annotated ByteTrack MP4 contains model predictions, not ground truth.

The comparison is therefore:

* Human ground-truth boxes and persistent IDs
* YOLO-predicted boxes and classes
* ByteTrack-predicted persistent IDs

A predicted track ID does not need to have the same number as the ground-truth `instance_id`.

For example:

`Predicted Track ID 5` may correspond to `Ground-Truth Instance ID 17`.

The evaluation process determines the best correspondence between predicted and ground-truth tracks. The important requirement is that ByteTrack keeps its chosen predicted ID consistent for the same physical object across frames.

### Initial Smoke-Test Result

The first ByteTrack smoke test processed:

* 30 frames
* 1280 × 720 resolution
* 5 frames per second
* YOLOv8m detections
* ByteTrack association
* Confidence threshold of 0.15

The run produced:

* 350 tracked detection rows
* 31 unique predicted track IDs
* An annotated MP4
* A CSV containing frame positions, track IDs, classes, confidence values, and bounding boxes

This confirmed that the YOLO plus ByteTrack prediction pipeline is functioning.

## Full MOT Tracking Evaluation — YOLOv8m + ByteTrack

### Purpose

This experiment extended the DriveScene tracking pipeline from a 30-frame smoke test to the full 202-frame BDD100K MOT sequence.

The goal was to evaluate how well YOLOv8m plus ByteTrack performed against human-labeled BDD100K tracking ground truth.

Sequence evaluated:

`b251064f-8d92db81`

### Pipeline Tested

The tracking pipeline consisted of three stages:

1. **YOLOv8m object detection**

   YOLOv8m processed each video frame and predicted object class, confidence, and bounding-box coordinates.

2. **ByteTrack association**

   ByteTrack used YOLO detections across consecutive frames to assign persistent predicted track IDs.

3. **Ground-truth comparison**

   The predicted tracks were compared against BDD100K MOT ground-truth boxes and persistent `instance_id` values from the converted COCO-format annotation JSON.

The raw BDD100K frames do not contain visible boxes. Ground-truth boxes exist as numerical coordinates in:

`data/bdd100k_source/downloads/bdd_box_track_val_cocofmt.json`

DriveScene rendered those annotations into a ground-truth video and also exported them to CSV for evaluation.

### Files Produced

Baseline prediction output:

`results/tracking/b251064f-8d92db81_full/bytetrack_annotated.mp4`

`results/tracking/b251064f-8d92db81_full/bytetrack_predictions.csv`

Rendered ground-truth output:

`results/tracking/b251064f-8d92db81_full/ground_truth_annotated.mp4`

`results/tracking/b251064f-8d92db81_full/ground_truth_tracks.csv`

Visual comparison output:

`results/tracking/b251064f-8d92db81_full/ground_truth_vs_predictions.mp4`

Evaluation outputs:

`results/tracking/b251064f-8d92db81_full/tracking_eval_summary.csv`

`results/tracking/b251064f-8d92db81_full/tracking_eval_frame_summary.csv`

`results/tracking/b251064f-8d92db81_full/tracking_eval_matches.csv`

`results/tracking/b251064f-8d92db81_full/tracking_eval_track_summary.csv`

### Evaluation Method

The evaluator compared prediction boxes against ground-truth boxes frame by frame.

A predicted detection counted as a true positive only if:

1. The predicted class matched the mapped BDD100K class.
2. The predicted box had IoU greater than or equal to `0.50` with a ground-truth box.
3. The ground-truth object was not in an ignored class.

The `rider` ground-truth class was ignored because pretrained YOLO COCO models do not directly predict a separate `rider` class.

Predicted track IDs did not need to numerically match BDD100K `instance_id` values. The evaluator matched boxes first, then analyzed whether the same ground-truth object was consistently associated with the same predicted ByteTrack ID over time.

### Baseline Settings

* Model: YOLOv8m
* Tracker: ByteTrack
* Sequence length: 202 frames
* Frame resolution: 1280 × 720
* Prediction confidence threshold: 0.15
* IoU match threshold: 0.50
* Ignored ground-truth class: rider

### Baseline Results

The baseline full-sequence run produced:

* Predicted detection rows: 1996
* Unique predicted ByteTrack IDs: 151
* Ground-truth object rows: 4221
* Unique ground-truth track IDs: 144

Evaluation results:

* True positives: 1781
* False positives: 215
* False negatives: 2440
* Precision: 0.8923
* Recall: 0.4219
* F1: 0.5729
* Mean matched IoU: 0.7609
* Ground-truth tracks: 144
* Matched ground-truth tracks: 100
* Total ID switches: 227
* Mean track coverage: 0.3459
* Mean track consistency: 0.7502

### Interpretation

The detector was precise when it predicted an object. Precision was approximately `89%`, meaning most predicted boxes corresponded to real ground-truth objects.

However, recall was low at approximately `42%`. This means the system missed many human-labeled objects.

The matched box quality was good. Mean matched IoU was approximately `0.76`, meaning that when YOLO found an object, its box usually overlapped the human annotation well.

Tracking quality was limited by missed detections. ByteTrack can only maintain an object identity when YOLO detects the object consistently. Missed detections caused low track coverage and contributed to ID switches.

### Confidence-Threshold Ablation

A confidence-threshold ablation was run to test whether low recall was caused by the YOLO confidence threshold being too strict.

The following thresholds were tested:

* `conf = 0.15`
* `conf = 0.10`
* `conf = 0.05`

Each run produced the same number of prediction rows:

* 1996 predicted detection rows
* 151 unique predicted track IDs

The evaluation metrics were also identical across all three runs.

A `diff` check confirmed that the baseline prediction CSV and the `conf = 0.05` prediction CSV were identical.

### Confidence-Ablation Conclusion

Lowering the YOLO confidence threshold did not improve recall on this sequence.

This suggests that the main recall limitation is not the confidence threshold. The more likely issue is that YOLOv8m is not detecting many BDD100K-labeled objects at all, especially objects that are small, distant, partially occluded, or domain-specific.

### Current Engineering Conclusion

The YOLOv8m plus ByteTrack pipeline is functioning end to end:

`BDD100K frames → YOLO detections → ByteTrack IDs → prediction CSV/video → ground-truth rendering → numerical evaluation`

The current model produces high-precision detections and good box overlap when objects are found, but it misses many ground-truth objects. Tracking performance is therefore constrained more by detection recall than by ByteTrack alone.

### Next Planned Step

The next step is failure analysis.

DriveScene should identify frames with the most false negatives, render the missed ground-truth objects, and classify the failure modes.

Expected failure categories include:

* small objects
* distant objects
* partial occlusion
* dense traffic scenes
* missed pedestrians
* missed trucks or buses
* night or low-light frames
* possible label/model class mismatch


### Difference From Previous Session

The previous session produced qualitative tracking artifacts: YOLO plus ByteTrack prediction videos, rendered ground-truth videos, and side-by-side visual comparisons. Those outputs showed what the tracking system looked like, but they did not yet quantify performance.

This session converted the visual comparison into a numerical tracking evaluation. DriveScene compared the prediction CSV against the ground-truth CSV frame by frame, calculated detection metrics, measured track-level behavior, and ran a confidence-threshold ablation.

In short:

- Previous session: proved the tracking visualization pipeline worked.
- Current session: measured how well the tracking pipeline matched human ground truth.

## MOT Failure Analysis — Worst False-Negative Frames

After completing the full 202-frame YOLOv8m + ByteTrack evaluation, DriveScene generated visual failure-analysis artifacts for the worst false-negative frames.

The script used existing evaluation outputs and did not rerun YOLO:

- `ground_truth_tracks.csv`
- `bytetrack_predictions.csv`
- `tracking_eval_matches.csv`
- `tracking_eval_frame_summary.csv`

Created script:

`src/render_mot_failure_cases.py`

Output folder:

`results/tracking/b251064f-8d92db81_full/failure_analysis/`

The script selected the 12 frames with the highest false-negative counts and rendered:

- Ground truth vs prediction comparison images
- Missed-ground-truth-only images
- `failure_summary.csv`
- `missed_objects.csv`

Worst rendered frames included:

- Frame 51: 22 false negatives
- Frame 52: 22 false negatives
- Frame 47: 21 false negatives
- Frame 55: 20 false negatives
- Frame 38: 20 false negatives
- Frame 53: 20 false negatives

Missed objects across the rendered failure set:

- Cars: 138
- Pedestrians: 74
- Buses: 16
- Trucks: 11

### Interpretation

The false negatives are not random. The worst failures occur in dense urban scenes with many small, distant, partially occluded, or visually cluttered objects.

YOLOv8m detects some major nearby objects, but it misses many BDD100K-labeled objects spread across the road, sidewalks, and distant traffic areas.

The dominant failure categories are:

- Small or distant cars
- Pedestrians
- Dense urban traffic
- Partially occluded vehicles
- Buses and trucks in cluttered scenes

### Engineering Conclusion

The low recall observed in the full tracking evaluation is mainly caused by missed detections, not ByteTrack alone.

ByteTrack can only maintain object identities for detections that YOLO provides. When YOLO misses objects, those objects cannot be tracked, which reduces track coverage and contributes to identity fragmentation.

This failure analysis supports the current project conclusion:

`Detection recall is the main bottleneck in the YOLOv8m + ByteTrack tracking pipeline.`

### Next Planned Step

Review the rendered failure images manually and classify the missed-object patterns into a small failure database.

Potential next experiments include:

- Larger YOLO model comparison
- Higher input-resolution detection
- Domain-specific fine-tuning
- Per-class failure analysis
- Filtering or separating very small BDD100K labels from main-object evaluation
MD

## Manual MOT Failure Analysis

**Date:** 2026-07-26

### Objective
Perform a manual review of the 12 highest-ranked tracking failure frames generated by the evaluation pipeline to identify recurring detection and tracking failure modes before making further improvements.

### Method
Reviewed all 12 `*_failure.jpg` images located in:

```
results/tracking/b251064f-8d92db81_full/failure_analysis/
```

When necessary, compared surrounding frames using the annotated tracking video to determine whether failures originated from the detector (YOLO) or the tracker (ByteTrack).

### Observations

#### YOLO (Detection)
- Small and distant objects were the most common missed detections.
- Crowded scenes containing many vehicles and pedestrians exhibited significantly lower detection recall.
- Numerous pedestrians and vehicles were missed in the highest-ranked failure frames.
- Detection performance appeared noticeably better on less congested road scenes.
- The dominant limitation of the current pipeline appears to be object detection recall rather than localization accuracy.

#### ByteTrack (Tracking)
- Track fragmentation was observed, where objects disappeared and were later reinitialized as new tracks.
- Track persistence degraded during busy scenes with many simultaneous objects.
- Many tracking failures appeared to follow missed detections from YOLO, suggesting the tracker frequently lost objects because detections were unavailable rather than due to association errors alone.

### Conclusions

The manual review indicates that the primary bottleneck in the current perception pipeline is **object detection recall**, particularly for:
- Small and distant objects
- Dense traffic scenes
- Crowded pedestrian environments

Since ByteTrack depends on consistent detections from YOLO, many tracking failures are likely a downstream consequence of missed detections rather than deficiencies in the tracking algorithm itself.

### Next Steps

Based on these observations, the next experiment will focus on improving detection performance by evaluating changes such as higher input resolution and other detector-focused modifications before tuning the tracking algorithm.

✓ Build baseline
✓ Evaluate
✓ Failure analysis
✓ Manual review

→ Understand every evaluation metric mathematically
→ Improve YOLO
→ Re-evaluate
→ Tune ByteTrack
→ Final comparison


## Experiment 1: Image Resolution Ablation

### Objective

Determine whether increasing YOLOv8 inference resolution improves multi-object tracking performance, particularly for the small and distant vehicles identified during manual failure analysis.

### Method

Only one variable was modified:

- YOLO inference image size (`imgsz`)

All other parameters remained fixed:

- YOLOv8m detector
- ByteTrack tracker
- Confidence threshold: 0.15
- IoU threshold: 0.5
- Evaluation dataset: 202-frame BDD100K MOT sequence

Inference resolutions evaluated:

- 640 (baseline)
- 960
- 1280

### Results

| imgsz | Precision | Recall | F1 | Mean IoU | ID Switches |
|------:|----------:|--------:|---:|---------:|------------:|
| 640 | 0.8923 | 0.4219 | 0.5729 | 0.7609 | 227 |
| 960 | **0.9114** | 0.4873 | 0.6351 | 0.7653 | 274 |
| 1280 | 0.9023 | **0.5098** | **0.6515** | **0.7705** | 284 |

### Discussion

Increasing the inference resolution substantially improved object detection performance. The largest improvement was observed in recall, which increased from 42.2% to 51.0%. The higher-resolution models detected more small and distant objects, reducing false negatives and improving the overall F1 score.

Although increasing the resolution resulted in additional ID switches, precision remained above 90% for all experiments. Given that missed objects represent a more significant failure mode for autonomous driving perception than occasional track fragmentation, the higher-resolution configuration provides the best overall performance.

### Conclusion

The 1280-pixel inference resolution produced the strongest overall tracking performance and has been selected as the default configuration for future experiments.

# DriveScene v2 - Experiment Log

This document records all perception experiments performed during development. The goal is to document engineering decisions with quantitative evidence rather than anecdotal observations.

---

# Baseline Configuration

Date:
July 2026

Detector:
YOLOv8m (Ultralytics)

Tracker:
ByteTrack

Dataset:
BDD100K validation driving sequence

Evaluation:
Custom MOT evaluation against ground-truth annotations

Primary Metrics

- Precision
- Recall
- F1 Score
- Mean IoU
- ID Switches
- Track Coverage
- Track Consistency

---

# Experiment 1 — Baseline (640 Image Size)

Purpose

Establish the initial performance baseline before optimization.

Configuration

| Parameter | Value |
|-----------|------:|
| Model | YOLOv8m |
| Image Size | 640 |
| Confidence | 0.15 |
| Tracker | ByteTrack |

Results

| Metric | Value |
|--------|------:|
| Precision | 89.23% |
| Recall | 42.19% |
| F1 Score | 57.29% |

Observations

- Small and distant vehicles were frequently missed.
- Recall was considerably lower than desired.
- Precision was already relatively high.

Conclusion

This configuration serves as the baseline for all future experiments.

---

# Experiment 2 — Image Resolution Sweep

Purpose

Determine whether increasing detector input resolution improves perception performance.

Configurations

| Image Size |
|------------:|
| 640 |
| 960 |
| 1280 |

Results

| Image Size | Precision | Recall | F1 |
|------------:|----------:|--------:|------:|
| 640 | 89.23% | 42.19% | 57.29% |
| 960 | 91.14% | 48.73% | 63.51% |
| 1280 | 90.23% | 50.98% | **65.15%** |

Observations

Increasing image resolution consistently improved recall.

The largest improvement came from recovering small and distant objects that were previously missed at lower resolutions.

Although precision changed only slightly, the increase in recall produced a significant improvement in F1 score.

Final Selection

Image Size = **1280**

Reason

Highest overall F1 score while maintaining high precision.

---

# Experiment 3 — Confidence Threshold Sweep

Purpose

Measure the effect of detector confidence threshold on tracking performance.

Configuration

Image Size remained fixed at **1280**.

Confidence thresholds tested:

- 0.10
- 0.15
- 0.20
- 0.30

Results

| Confidence | Precision | Recall | F1 |
|-----------:|----------:|--------:|------:|
| 0.10 | 90.23% | 50.98% | **65.15%** |
| 0.15 | 90.23% | 50.98% | **65.15%** |
| 0.20 | 90.23% | 50.98% | **65.15%** |
| 0.30 | 90.60% | 50.44% | 64.80% |

Investigation

Initially it appeared that changing detector confidence had no effect.

Inspection of ByteTrack configuration revealed:

```

track_high_thresh = 0.25
track_low_thresh = 0.10
new_track_thresh = 0.25

```

Because ByteTrack internally accepts detections down to 0.10, detector thresholds between 0.10 and 0.20 produced effectively identical tracking outputs.

Raising detector confidence to 0.30 removed detections before ByteTrack could associate them.

Observations

0.30 slightly reduced false positives.

However, it also reduced recall.

Overall F1 score decreased.

Final Selection

Confidence = **0.15**

Reason

Maintains maximum recall while remaining compatible with ByteTrack's internal association thresholds.

---

# Current Best Configuration

| Parameter | Value |
|-----------|------:|
| Detector | YOLOv8m |
| Tracker | ByteTrack |
| Image Size | 1280 |
| Confidence | 0.15 |

Performance

| Metric | Value |
|--------|------:|
| Precision | **90.23%** |
| Recall | **50.98%** |
| F1 Score | **65.15%** |
| Mean IoU | **77.05%** |
| ID Switches | 284 |

---

# Lessons Learned

Increasing detector resolution produced the largest improvement observed so far.

Detector confidence threshold had significantly less impact than expected because ByteTrack's internal thresholds dominate association behavior.

The primary remaining weakness is recall, particularly for:

- Small vehicles
- Distant vehicles
- Pedestrians
- Occluded objects
- Dense traffic

Future work should focus on detector architecture rather than additional threshold tuning.

---

# Planned Experiments

- [x] Resolution sweep
- [x] Confidence sweep
- [ ] Tracker ON vs OFF
- [ ] Detector comparison (YOLO11)
- [ ] Detector comparison (RT-DETR)
- [ ] Lane segmentation
- [ ] Depth/risk heuristic
- [ ] Personal dataset evaluation
- [ ] Failure database

## Candidate 2 — YOLO11m

Configuration:

- Detector: YOLO11m
- Tracker: ByteTrack
- Image size: 1280
- Confidence: 0.15
- Frames: 202

| Metric | YOLOv8m | YOLO11m |
|---|---:|---:|
| Precision | **0.9023** | 0.8936 |
| Recall | **0.5098** | 0.5034 |
| F1 | **0.6515** | 0.6440 |
| Mean IoU | 0.7705 | 0.7705 |
| ID switches | **284** | 299 |
| Matched GT tracks | 110 | **111** |

### Conclusion

YOLO11m did not outperform YOLOv8m on the evaluated sequence. It produced fewer true positives, more false positives, more false negatives, and more ID switches. YOLOv8m remains the current best detector baseline.

# Experiment 4: RT-DETR-L Detector Evaluation

**Date:** 2026-07-26

## Objective

Evaluate whether a transformer-based object detector (RT-DETR-L) improves
multi-object tracking performance compared to the current YOLO-based pipeline.

Unlike the previous YOLOv8m vs. YOLO11m comparison, this experiment evaluates a
fundamentally different detector architecture.

---

# Motivation

Recent literature and benchmark results frequently report that RT-DETR provides:

- Better global scene understanding through transformer attention
- Improved performance in crowded and highly occluded scenes
- NMS-free inference
- Higher recall on many object detection benchmarks
- More stable object localization

If these advantages transfer to our tracking pipeline, RT-DETR could improve
overall tracking quality.

---

# Experimental Setup

Detector:
- RT-DETR-L

Tracker:
- ByteTrack

Evaluation Dataset:
- BDD100K validation sequence
- 202 frames

Settings:

- Image size: 1280
- Confidence threshold: 0.15
- IoU threshold: 0.50

No detector-specific tuning was performed.

The purpose of this experiment was to compare detectors under identical
conditions.

---

# Results

| Metric | RT-DETR-L |
|---------|----------:|
| True Positives | 2050 |
| False Positives | 608 |
| False Negatives | 2171 |
| Precision | 0.7713 |
| Recall | 0.4857 |
| F1 | 0.5960 |
| Mean IoU | 0.7736 |
| Ground Truth Tracks | 144 |
| Matched GT Tracks | 112 |
| ID Switches | 362 |
| Mean Track Coverage | 0.3942 |
| Mean Track Consistency | 0.6701 |

---

# Comparison with Previous Experiments

| Metric | YOLOv8m | YOLO11m | RT-DETR-L |
|---------|---------:|---------:|----------:|
| Precision | **0.9023** | 0.8936 | 0.7713 |
| Recall | **0.5098** | 0.5034 | 0.4857 |
| F1 | **0.6515** | 0.6440 | 0.5960 |
| Mean IoU | 0.7705 | 0.7705 | **0.7736** |
| Matched GT Tracks | 110 | **111** | **112** |
| ID Switches | **284** | 299 | 362 |

---

# Observations

Several expected advantages of RT-DETR were **not observed** on this benchmark.

Positive observations:

- Slightly higher localization accuracy (highest mean IoU).
- Matched the greatest number of unique ground-truth tracks.

Negative observations:

- Significantly lower precision.
- Lower recall.
- Lowest overall F1 score.
- Largest number of ID switches.
- Lowest track consistency.

Although RT-DETR localized detected objects slightly more accurately, these
advantages were outweighed by increased false positives and poorer tracking
stability.

---

# Interpretation

This experiment demonstrates an important principle:

Published benchmark trends do not necessarily transfer directly to a different
dataset, tracking algorithm, or deployment pipeline.

This project evaluates complete **tracking system performance**, not detector
performance in isolation.

The results therefore indicate that, **within this specific pipeline**, RT-DETR-L
does not outperform YOLOv8m.

These findings should not be interpreted as evidence that RT-DETR is generally
inferior. Rather, they indicate that its expected architectural advantages were
not realized on this dataset using the current ByteTrack-based pipeline.

---

# Decision

YOLOv8m remains the baseline detector for subsequent experiments.

Reasons:

- Highest F1 score
- Highest precision
- Highest recall
- Lowest ID-switch count
- More stable tracking performance

RT-DETR-L will remain part of the benchmark results but will not be used as the
primary detector moving forward.

---

# Next Research Question

This experiment suggests a more important question than simply identifying the
best detector.

Instead of asking:

> Which detector performs best on one sequence?

The project will now investigate:

> Which detector generalizes best across diverse autonomous driving scenarios?

Future experiments will benchmark YOLOv8m, YOLO11m, and RT-DETR-L across multiple
BDD100K sequences representing different environmental conditions, including:

- Daytime urban driving
- Highway driving
- Dense traffic
- Night driving
- Residential streets
- Rain and adverse weather (where available)

The detector evaluation will therefore transition from a **single-sequence
comparison** to a **multi-scene benchmark**, providing stronger evidence for
detector selection and improving the scientific rigor of the project.


mkdir -p docs

cat > docs/benchmark_progress.md <<'MD'
# DriveScene Multi-Scenario Tracking Benchmark

**Last updated:** July 27, 2026  
**Status:** YOLOv8m baseline completed across 12 BDD100K tracking sequences

---

## 1. Project Objective

The original evaluation compared multiple detectors on a single BDD100K sequence.

The project has now been expanded to answer a stronger question:

> How consistently does an object-detection and tracking pipeline perform across different driving environments, weather conditions, and lighting conditions?

The benchmark currently evaluates:

- Object detection quality
- Multi-object tracking quality
- Performance variation across driving scenarios
- Failure modes such as low recall, difficult lighting, occlusion, and small objects

---

## 2. Current Pipeline

### Detector and tracker

- Detector: YOLOv8m
- Tracker: ByteTrack
- Inference image size: 1280
- Detection confidence threshold: 0.15
- IoU setting: 0.50
- Evaluation IoU threshold: 0.50
- Processing device: Apple Metal Performance Shaders (`mps`)
- Output video frame rate: 5 FPS

### Evaluated object classes

- Pedestrian
- Rider
- Car
- Truck
- Bus
- Train
- Motorcycle
- Bicycle

The evaluator currently ignores the BDD100K `rider` ground-truth class because COCO-based YOLO models do not provide a direct rider class.

---

## 3. Benchmark Dataset

BDD100K tracking validation annotations contain:

- 200 video sequences
- 39,973 images
- 465,512 object annotations

Metadata was matched to every tracking sequence using:

- Weather
- Scene type
- Time of day

A reproducible random seed of `42` was used to select the initial benchmark.

### Selected benchmark scenarios

| Category | Number of clips |
|---|---:|
| Rainy | 2 |
| Snowy | 2 |
| Night | 2 |
| Highway daytime | 2 |
| Residential daytime | 2 |
| City daytime | 2 |
| **Total** | **12** |

### Dataset size

- Extracted frames: 2,329
- Selected sequences: 12
- Extracted image storage: approximately 0.28 GiB
- Ground-truth boxes: 28,054
- Missing metadata records: 0
- Missing ground-truth sequences: 0

Only the selected sequence folders were extracted from the 4.6 GB tracking archive. The complete archive was not unpacked.

---

## 4. Selected Sequences

| Category | Sequence | Conditions | Frames |
|---|---|---|---:|
| Rainy | `b2036451-aa924fd1` | Rainy, residential, dawn/dusk | 202 |
| Rainy | `b20eae11-149766ce` | Rainy, city street, night | 203 |
| Snowy | `b204a5c1-05981158` | Snowy, city street, daytime | 102 |
| Snowy | `b237db93-fab44bf2` | Snowy, highway, daytime | 203 |
| Night | `b2505382-549785d3` | Clear, city street, night | 202 |
| Night | `b1e62c91-eca210a9` | Clear, residential, night | 203 |
| Highway | `b1f4491b-cf446195` | Overcast, highway, daytime | 202 |
| Highway | `b1ea0ae4-4f770228` | Partly cloudy, highway, daytime | 202 |
| Residential | `b1e3e9f5-92377424` | Clear, residential, daytime | 203 |
| Residential | `b20b69d2-650e674d` | Clear, residential, daytime | 202 |
| City | `b22f385b-5d7e5202` | Overcast, city street, daytime | 202 |
| City | `b2331b83-a28e6b57` | Clear, city street, daytime | 203 |

All extracted frame counts were verified against the tracking archive.

---

## 5. YOLOv8m Results

### Aggregate detection results

The aggregate values below are micro-averaged by summing detections across all 12 clips.

| Metric | Result |
|---|---:|
| True positives | 13,904 |
| False positives | 1,800 |
| False negatives | 14,018 |
| Precision | 0.8854 |
| Recall | 0.4980 |
| F1 | 0.6374 |
| Total ID switches | 1,265 |

### Per-sequence results

| Sequence | Precision | Recall | F1 | Mean IoU | ID switches |
|---|---:|---:|---:|---:|---:|
| `b2036451-aa924fd1` | 0.9013 | 0.6551 | 0.7587 | 0.7737 | 154 |
| `b20eae11-149766ce` | 0.8635 | 0.1649 | 0.2769 | 0.7523 | 48 |
| `b204a5c1-05981158` | 0.8779 | 0.6983 | 0.7778 | 0.8588 | 21 |
| `b237db93-fab44bf2` | 0.7192 | 0.4023 | 0.5160 | 0.7404 | 8 |
| `b2505382-549785d3` | 0.9006 | 0.1869 | 0.3095 | 0.7865 | 17 |
| `b1e62c91-eca210a9` | 0.9036 | 0.4139 | 0.5677 | 0.7490 | 95 |
| `b1f4491b-cf446195` | 0.8861 | 0.3298 | 0.4806 | 0.7877 | 250 |
| `b1ea0ae4-4f770228` | 0.9296 | 0.6680 | 0.7774 | 0.7637 | 85 |
| `b1e3e9f5-92377424` | 0.8926 | 0.6265 | 0.7362 | 0.7937 | 118 |
| `b20b69d2-650e674d` | 0.8826 | 0.6270 | 0.7331 | 0.7495 | 222 |
| `b22f385b-5d7e5202` | 0.9341 | 0.6556 | 0.7705 | 0.8898 | 31 |
| `b2331b83-a28e6b57` | 0.8615 | 0.4188 | 0.5636 | 0.7748 | 216 |

---

## 6. Initial Findings

### Recall remains the primary bottleneck

YOLOv8m achieved an aggregate precision of approximately 88.5%, but recall was only approximately 49.8%.

This means the model is generally accurate when it produces a detection, but it fails to detect a substantial portion of the labeled objects.

### Nighttime performance is difficult

The two explicitly selected night clips produced:

- F1 of 0.3095
- F1 of 0.5677

The rainy city-at-night sequence was especially difficult:

- Precision: 0.8635
- Recall: 0.1649
- F1: 0.2769

The low recall suggests that lighting and object visibility are major contributors to missed detections.

### Scenario labels do not explain everything

Sequences within the same broad scenario sometimes produced substantially different results.

Examples:

- Rainy F1: 0.7587 versus 0.2769
- Snowy F1: 0.7778 versus 0.5160
- Highway F1: 0.4806 versus 0.7774
- City daytime F1: 0.7705 versus 0.5636

This suggests that additional factors are important:

- Object size
- Traffic density
- Occlusion
- Distance from the camera
- Contrast and lighting
- Number and duration of ground-truth tracks

### ID-switch counts require normalization

Raw ID-switch counts cannot be compared fairly without considering the number of tracks, detections, and frames in each sequence.

Future analysis should report normalized tracking metrics such as:

- ID switches per matched ground-truth track
- ID switches per 1,000 ground-truth boxes
- Track coverage
- Track consistency

---

## 7. Storage Status

After completing the YOLOv8m benchmark:

- YOLOv8m run outputs: 169 MB
- YOLOv8m evaluation outputs: 1.4 MB
- Available disk space: approximately 14 GiB

The current benchmark remains within the project's storage constraint.

---

## 8. Generated Files

### Metadata and selection

- `results/benchmark/tracking_sequence_metadata.csv`
- `results/benchmark/benchmark_selection.csv`
- `results/benchmark/extraction_manifest.csv`

### Ground truth

- `results/benchmark/ground_truth/<sequence>/ground_truth_tracks.csv`

### YOLOv8m predictions

- `results/benchmark/runs/yolov8m/<sequence>/bytetrack_predictions.csv`
- `results/benchmark/runs/yolov8m/<sequence>/bytetrack_annotated.mp4`

### YOLOv8m evaluations

- `results/benchmark/evaluations/yolov8m/<sequence>/tracking_eval_summary.csv`
- `results/benchmark/evaluations/yolov8m/<sequence>/tracking_eval_frame_summary.csv`
- `results/benchmark/evaluations/yolov8m/<sequence>/tracking_eval_matches.csv`
- `results/benchmark/evaluations/yolov8m/<sequence>/tracking_eval_track_summary.csv`

### Run status

- `results/benchmark/yolov8m_run_status.csv`

---

## 9. Next Steps

1. Create a combined benchmark summary CSV from all 12 evaluation folders.
2. Add normalized ID-switch measurements.
3. Run YOLO11m on the same 12 sequences using identical settings.
4. Run RT-DETR-L on the same 12 sequences using identical evaluation settings.
5. Compare models overall and by scenario.
6. Inspect the strongest and weakest sequences visually.
7. Expand the benchmark from 12 to approximately 24 sequences after validating the complete comparison workflow.
8. Document common failure modes, including small objects, distant objects, poor lighting, dense scenes, and occlusion.

---

## 10. Current Conclusion

The multi-sequence benchmark confirms that performance measured on one driving clip does not reliably represent performance across different environments.

YOLOv8m currently provides strong precision but inconsistent recall. Its performance varies substantially across sequences, with particularly poor recall in several nighttime and difficult high-density scenes.

The 12-sequence benchmark should be treated as a preliminary study. Expanding to 24 or more clips will reduce the influence of individual outlier sequences and provide stronger scenario-level conclusions.
MD

cat >> docs/project_log.md <<'MD'

## 2026-07-27 Raw YOLO vs ByteTrack Recall Isolation

### Question

The 12-sequence YOLOv8m + ByteTrack benchmark produced:

- Precision: 0.8854
- Recall: 0.4980
- F1: 0.6374

The main diagnostic question was:

> Is recall low because YOLO fails to detect objects, or because ByteTrack rejects detections that YOLO originally produced?

### Important Pipeline Discovery

The existing tracking runner uses:

```python
model.track(...)

cat >> docs/project_log.md <<'MD'

## 2026-07-27 Detection vs Tracking Isolation Complete

### Purpose

The benchmark originally evaluated YOLOv8m detections after ByteTrack processing. This mixed two separate questions:

1. Can YOLO detect the object?
2. Can ByteTrack maintain a reliable identity for the object?

Raw YOLO inference was therefore evaluated separately across the same 12 BDD100K sequences.

### Twelve-Sequence Results

| Pipeline | Precision | Recall | F1 | Mean IoU |
|---|---:|---:|---:|---:|
| Raw YOLOv8m | 0.7493 | 0.7363 | 0.7427 | 0.8237 |
| YOLOv8m + ByteTrack | 0.8854 | 0.4980 | 0.6374 | 0.7846 |

Across all 12 sequences:

- Raw YOLO true positives: 20,560
- Raw YOLO false positives: 6,880
- Raw YOLO false negatives: 7,362
- ByteTrack true positives: 13,904
- ByteTrack false positives: 1,800
- ByteTrack false negatives: 14,018
- Correct detections removed by ByteTrack: 6,656
- False detections removed by ByteTrack: 5,080
- Raw true-positive survival rate after ByteTrack: 67.63%

### Main Finding

Default ByteTrack substantially increased precision by filtering detections, but it also removed too many valid YOLO detections. This reduced overall recall by approximately 23.8 percentage points and reduced F1 by approximately 10.5 percentage points.

The effect was especially severe on the rainy-night sequence:

- Raw YOLO recall: 0.5127
- Default ByteTrack recall: 0.1649
- Immediate-activation diagnostic recall: 0.4034

Source-code inspection confirmed that newly created tracks are normally unconfirmed and hidden from output until successfully matched again. Difficult scenes produce weaker and less temporally consistent detections, causing many valid detections to fail track confirmation.

Immediate activation recovered substantial recall but caused:

- many false positives
- severe track fragmentation
- 392 ID switches
- poor track consistency

It is therefore useful as a diagnostic but not as the final configuration.

### Engineering Decision

Freeze the ByteTrack investigation for DriveScene V1.

For final evaluation:

- Raw detector outputs will be used for detection precision, recall, F1, and IoU.
- ByteTrack outputs will be used for identity stability, ID switches, track coverage, and consistency.
- Further tracker redesign is deferred to DriveScene V2.

### Next Phase

Run the same raw-detection benchmark using:

1. YOLO11m
2. RT-DETR-L

Then compare all three detectors across identical sequences, settings, ground truth, and evaluation logic.

Final DriveScene V1 work will include:

- detector comparison
- scenario-level analysis
- class and object-size analysis
- failure examples
- plots and summary tables
- final README/report
- demo material
MD


cat >> docs/project_log.md <<'MD'

## 2026-07-28 Three-Detector Benchmark and Confidence Sweep

### Objective

After separating raw object detection from ByteTrack tracking, three detectors were evaluated on the same 12 BDD100K driving sequences:

1. YOLOv8m
2. YOLO11m
3. RT-DETR-L

All models used:

- the same 12 sequences
- 2,316 total frames
- image size 1280
- IoU evaluation threshold 0.50
- identical class mapping
- identical ground truth
- ignored BDD100K `rider` labels
- the same evaluation implementation

Raw detector outputs were used for detection precision, recall, F1, and matched IoU.

### Results at a Shared Confidence Threshold of 0.15

| Detector | Precision | Recall | F1 | Mean IoU | Predictions |
|---|---:|---:|---:|---:|---:|
| YOLOv8m | 0.7493 | 0.7363 | 0.7427 | 0.8237 | 27,440 |
| YOLO11m | 0.7652 | 0.7239 | 0.7440 | 0.8260 | 26,415 |
| RT-DETR-L | 0.3288 | 0.8076 | 0.4673 | 0.8173 | 68,579 |

Per-sequence F1 wins:

- YOLOv8m: 6
- YOLO11m: 6
- RT-DETR-L: 0

### Interpretation at Confidence 0.15

YOLOv8m and YOLO11m were effectively tied.

YOLO11m produced:

- slightly higher precision
- slightly higher matched IoU
- fewer predictions
- slightly lower recall

YOLOv8m produced:

- slightly higher recall
- nearly identical overall F1
- six of the twelve sequence wins

The aggregate F1 difference between YOLO11m and YOLOv8m was only 0.0013.

RT-DETR-L produced the highest recall, but confidence 0.15 was too permissive for its confidence-score distribution. It generated more than twice as many predictions as either YOLO model, causing a severe false-positive problem.

This showed that applying one shared confidence threshold does not necessarily place different detector architectures at comparable operating points.

### RT-DETR Frame-Read Correction

During the original RT-DETR-L benchmark, frames 23 through 25 of sequence:

cat >> docs/project_log.md <<'MD'

## Multi-scenario detector analysis

### Purpose

After separating raw object detection from ByteTrack, three detectors were evaluated across the same curated 12-sequence BDD100K benchmark:

- YOLOv8m
- YOLO11m
- RT-DETR-L

Raw detector outputs were used for detection precision, recall, F1, and matched-box IoU. ByteTrack results remain reserved for tracking-specific measurements such as ID switches and track consistency.

Each detector was evaluated at its best aggregate-F1 confidence threshold measured on this benchmark:

| Detector | Confidence threshold |
|---|---:|
| YOLOv8m | 0.20 |
| YOLO11m | 0.20 |
| RT-DETR-L | 0.40 |

Because these thresholds were selected and evaluated using the same 12 sequences, they should be described as benchmark-tuned operating points rather than independently validated thresholds.

### Overall tuned detector comparison

| Detector | Precision | Recall | F1 | Mean matched IoU |
|---|---:|---:|---:|---:|
| YOLOv8m | 0.7964 | 0.7092 | **0.7503** | 0.8282 |
| YOLO11m | **0.8073** | 0.6954 | 0.7471 | 0.8309 |
| RT-DETR-L | 0.8193 | 0.5796 | 0.6789 | **0.8403** |

YOLOv8m produced the strongest aggregate F1 score and recall. YOLO11m was extremely close and produced slightly higher precision. RT-DETR-L often produced accurate bounding boxes when it detected an object, but its lower recall reduced its overall F1 score.

---

### Scenario-level findings

The detectors were compared by weather, scene type, and time of day using pooled true positives, false positives, and false negatives.

#### Weather

- YOLOv8m had the highest F1 for clear and overcast conditions.
- YOLO11m had the highest F1 for partly cloudy, rainy, and snowy conditions.
- Several differences between YOLOv8m and YOLO11m were extremely small:
  - Rainy: 0.6899 versus 0.6900
  - Snowy: 0.7178 versus 0.7198
  - Partly cloudy: 0.8610 versus 0.8627
- RT-DETR-L did not achieve the highest F1 in any weather category.

#### Scene type

| Scene | Best detector | Best F1 |
|---|---|---:|
| City street | YOLOv8m | 0.7037 |
| Highway | YOLOv8m | 0.7268 |
| Residential | YOLO11m | 0.7990 |

YOLOv8m and YOLO11m were again very close on highways and residential scenes.

#### Time of day

| Time of day | YOLOv8m F1 | YOLO11m F1 | RT-DETR-L F1 |
|---|---:|---:|---:|
| Dawn/dusk | 0.7876 | **0.8109** | 0.7511 |
| Daytime | **0.7720** | 0.7690 | 0.7040 |
| Night | **0.6201** | 0.5983 | 0.4931 |

Nighttime was the most difficult condition for all three detectors. YOLOv8m produced the strongest nighttime performance, but its F1 still dropped substantially compared with daytime.

This supports the earlier failure analysis: difficult nighttime scenes weaken detector recall before tracking begins.

#### Scenario limitations

The benchmark contains only 12 curated sequences. Some categories have limited representation:

- Dawn/dusk: 1 sequence
- Partly cloudy: 1 sequence
- Rainy: 2 sequences
- Snowy: 2 sequences
- Night: 3 sequences

These results demonstrate useful trends within the selected benchmark but should not be presented as universal statistical conclusions.

Scenario outputs:

- `results/benchmark/detector_scenario_inputs.csv`
- `results/benchmark/detector_scenario_analysis.csv`

---

### Class-level findings

Class performance was recomputed independently using IoU-based matching at each detector's tuned threshold.

| Class | Ground-truth objects | Best detector | Best F1 |
|---|---:|---|---:|
| Car | 23,230 | YOLO11m | 0.7908 |
| Pedestrian | 2,542 | YOLOv8m | 0.6920 |
| Truck | 1,330 | YOLOv8m | 0.3976 |
| Bus | 692 | RT-DETR-L | 0.5593 |
| Bicycle | 48 | RT-DETR-L | 0.3077 |
| Motorcycle | 80 | YOLO11m | 0.8252 |

#### Important observations

- YOLOv8m and YOLO11m were effectively tied on cars:
  - YOLO11m F1: 0.7908
  - YOLOv8m F1: 0.7902
- YOLOv8m had the strongest pedestrian performance with an F1 of 0.6920.
- Truck detection was weak for all three detectors. YOLOv8m was best, but its F1 was only 0.3976.
- RT-DETR-L narrowly won the bus category and produced the highest bicycle F1.
- YOLO11m performed best on motorcycles.
- Bicycle and motorcycle results must be interpreted cautiously because they contain only 48 and 80 ground-truth objects.
- RT-DETR-L frequently achieved the highest matched-box IoU, reinforcing that its localization was strong when it successfully detected an object.

Cars represent approximately 83% of all evaluated ground-truth objects. Therefore, aggregate detector scores are heavily influenced by car performance. The class analysis exposes weaknesses that the overall F1 score alone would hide.

The detector prediction class `person` was mapped to the BDD100K ground-truth class `pedestrian`. Ground-truth `rider` objects were excluded because the tested detectors do not provide a directly equivalent output class.

Class outputs:

- `results/benchmark/detector_class_analysis_by_sequence.csv`
- `results/benchmark/detector_class_analysis_overall.csv`
- `results/benchmark/detector_only_class_predictions.csv`

---

### Object-size findings

Ground-truth objects were separated using COCO-style pixel-area thresholds:

- Small: area below 32 × 32 pixels
- Medium: area from 32 × 32 to below 96 × 96 pixels
- Large: area of at least 96 × 96 pixels

Recall was used as the primary size metric because false-positive detections do not have a true ground-truth object size.

| Size | Ground-truth objects | YOLOv8m recall | YOLO11m recall | RT-DETR-L recall |
|---|---:|---:|---:|---:|
| Small | 9,740 | **0.5388** | 0.5272 | 0.4276 |
| Medium | 13,069 | **0.7680** | 0.7522 | 0.6287 |
| Large | 5,113 | **0.8832** | 0.8705 | 0.7438 |

YOLOv8m achieved the highest recall in all three size groups.

Detection performance improved sharply with object size. For YOLOv8m, recall increased from 53.9% for small objects to 88.3% for large objects.

This quantitatively confirms the earlier manual failure review: small and distant vehicles and pedestrians are a major remaining weakness.

RT-DETR-L again produced slightly higher matched-box IoU in each size category, but it missed substantially more objects.

Size outputs:

- `results/benchmark/detector_size_analysis_by_sequence.csv`
- `results/benchmark/detector_size_analysis_overall.csv`

---

### Current detector conclusion

YOLOv8m is the selected detector for DriveScene V1 because it produced the strongest aggregate F1 score, the strongest recall across every object-size category, the best pedestrian and truck results, and the best nighttime performance.

YOLO11m remains extremely competitive and produced slightly cleaner detections in several categories. RT-DETR-L generally localized detected objects accurately but missed too many objects at its tuned operating threshold.

The largest remaining detection weaknesses are:

1. Small and distant objects
2. Nighttime scenes
3. Truck detection
4. Less-common road-user classes with limited benchmark representation

MD

cat >> docs/project_log.md <<'MD'

---

## DriveScene V1 Completion Checklist

### 1. Create final plots

- [ ] Overall tuned detector comparison
- [ ] Precision, recall, and F1 comparison
- [ ] Daytime versus nighttime performance
- [ ] Class-level F1 comparison
- [ ] Small, medium, and large object recall
- [ ] Tracking identity metrics summary

### 2. Create curated failure and success visuals

- [ ] Strong daytime detection example
- [ ] Nighttime detection failure
- [ ] Small or distant-object failure
- [ ] Pedestrian failure example
- [ ] Truck or class-confusion failure
- [ ] ByteTrack identity or track-loss example
- [ ] Side-by-side ground truth and prediction images

### 3. Audit benchmark completeness

- [ ] Confirm all 12 benchmark sequences were evaluated
- [ ] Confirm expected frame counts for every detector
- [ ] Check for skipped or unreadable frames
- [ ] Verify aggregate totals against per-sequence totals
- [ ] Confirm confidence thresholds used in final results
- [ ] Confirm class mappings and ignored classes
- [ ] Confirm all final CSV files are reproducible

### 4. Write the final project report

- [ ] Problem statement and project motivation
- [ ] Dataset and 12-sequence benchmark design
- [ ] Evaluation metrics and matching method
- [ ] Raw detector versus ByteTrack investigation
- [ ] Three-detector comparison
- [ ] Confidence-threshold analysis
- [ ] Scenario analysis
- [ ] Class analysis
- [ ] Object-size analysis
- [ ] Failure analysis
- [ ] Limitations
- [ ] Final detector decision
- [ ] V2 recommendations

### 5. Finish the README

- [ ] Clear project overview
- [ ] Repository structure
- [ ] Installation instructions
- [ ] Commands for running the main pipeline
- [ ] Commands for reproducing the benchmark
- [ ] Key results table
- [ ] Selected plots and visuals
- [ ] Known limitations
- [ ] Link to the final report and demo

### 6. Create the final demo

- [ ] Select a short representative sequence
- [ ] Show ground truth and predictions
- [ ] Show ByteTrack output
- [ ] Include at least one difficult failure case
- [ ] Add captions or narration explaining the results
- [ ] Export a portfolio-ready demo video

### 7. Clean the repository

- [ ] Review `.gitignore`
- [ ] Exclude datasets and downloaded archives
- [ ] Exclude model weights
- [ ] Exclude large raw prediction directories
- [ ] Exclude temporary evaluation outputs
- [ ] Keep source code, configs, documentation, summary CSVs, and curated visuals
- [ ] Remove obsolete diagnostic scripts only when no longer useful
- [ ] Confirm a fresh setup can follow the README

### 8. Finalize version control

- [ ] Review all modified and untracked files
- [ ] Stage only intended project files
- [ ] Make the final DriveScene V1 commit
- [ ] Push the completed repository
- [ ] Verify the repository displays correctly online

### V1 completion definition

DriveScene V1 is complete when the benchmark has been audited, final plots and failure visuals have been generated, the report and README are complete, a short demonstration is available, and the cleaned repository has been committed and pushed.

MD
