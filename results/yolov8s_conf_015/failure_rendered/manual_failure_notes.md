# Manual Failure Notes — YOLOv8s conf 0.15

## Purpose

These notes summarize visual failure patterns from the worst-ranked YOLOv8s confidence 0.15 cases.
Green boxes are BDD100K ground truth.
Red boxes are YOLO predictions.

---

## bcf55067-920ad457

Failure tags:

* dense urban scene
* small objects
* far objects
* missed pedestrians
* missed traffic lights
* possible metadata issue

Observed failure:

* Ground truth contains many pedestrians, cars, and traffic lights.
* YOLO detected some obvious nearby objects but missed many small/far labels.
* Several traffic lights were missed.
* Several pedestrians on sidewalks/crosswalk areas were missed.
* Some YOLO predictions appear questionable or poorly localized.

Main takeaway:

YOLO struggles in dense city scenes with many small pedestrians and traffic lights. The image visually looks reasonable, but the label density is high.

---

## c1557ff7-0103f652

Failure tags:

* night / low light
* far objects
* missed traffic lights
* missed cars
* low recall

Observed failure:

* YOLO made relatively few predictions compared with the number of ground-truth labels.
* Many distant cars were missed.
* Many small traffic lights were missed.
* The scene is dark, and several labeled objects are small or far away.

Main takeaway:

This is a strong example of low-light recall failure. YOLO is not hallucinating heavily here; it is mostly failing by missing objects.

---

## bdd0049d-8c592c39

Failure tags:

* daytime dense scene
* small objects
* missed traffic lights
* missed pedestrians
* false positives
* class confusion

Observed failure:

* Even in daytime, YOLO missed many objects.
* The scene contains many pedestrians, vehicles, and traffic lights.
* YOLO detected some major objects but missed smaller/farther labels.
* There are also several false positives, including extra person/car/traffic-light detections.

Main takeaway:

This shows the issue is not only darkness. Dense urban scenes with many objects are difficult even in good lighting.

---

## b7e98aaf-df117cd8

Failure tags:

* night / low light
* missed cars
* missed traffic lights
* false positives
* edge/reflection artifacts

Observed failure:

* YOLO detected some cars but missed many others.
* Several traffic lights were missed.
* Some YOLO boxes appear around dark/edge regions or partial vehicles.
* The model appears sensitive to reflections, partial objects, and poor visibility.

Main takeaway:

Night scenes create both missed detections and questionable false positives. Cars are easier than traffic lights, but many car labels are still missed.

---

# Early Pattern Summary

Across the first four manually reviewed failures, the most common failure modes are:

* missed traffic lights
* missed small/far cars
* missed pedestrians in dense scenes
* low-light/night degradation
* false positives around reflections, edges, or partial objects
* dense urban scenes causing both misses and extra detections

Current hypothesis:

YOLOv8s at confidence 0.15 improves over YOLOv8n, but still struggles with small-object recall, especially traffic lights, pedestrians, and distant vehicles. Night scenes make this worse, but dense daytime scenes also create failures.

Next action:

Review more top-ranked failure cases and track whether these same patterns continue.
