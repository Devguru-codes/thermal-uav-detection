# Error gallery: yolo26s-p2_hitmonet20_date0_s0

What the best held-out-date model (YOLO26s with a P2 head, HIT-UAV plus every 20th MONET frame, fold date0, seed 0) misses and where it raises false alarms. Made by `eval/error_gallery.py` (Kaggle notebook `thermal-error-gallery`). Counts are in `summary.json`. They match `reports/scores_2026-12-05_mix2.json`: HIT test Person recall 0.689, 40.0 false alarms per 100 frames, 71.5 BIRDSAI person-on-animal alarms per 100 animal frames.

The operating threshold is 0.565: the lowest score at which HIT val precision is at least 0.9 (all classes, IoU 0.5), the same rule as `eval/score.py`. Errors are counted per class at IoU 0.5. A miss is a ground-truth box that is not ignored and has no match. A false alarm is a prediction with no match.

How to read a sheet: green = ground truth, red = prediction at or above the threshold, thick box = the error the tile is about. The first label line gives the class, the size (square root of the box area, in pixels) and s, the score. For a miss, s is the best same-class score on that object (`-` if there is none). For a false alarm, the line also gives its type: `background` (no ground truth near it), `loc/dup` (beside or on a same-class object) or `other class` (on an object of another class). The second line gives day or night, altitude and file name. Tiles are spread evenly over each category after sorting by size, so they cover the whole size range. They are not the worst cases.

HIT test here means the 1,215 frames from fold date0's three held-out capture dates. Almost all of its people (5,357 of 5,583) were filmed at 60–80 m, and 5,434 at night.

## HIT test (held-out dates): missed people by size

![hit_missed_people_by_size](hit_missed_people_by_size.png)

- Person <8px: 29 missed of 29
- Person 8-12px: 471 of 870 (54%)
- Person 12-16px: 566 of 2,033 (28%)
- Person 16+px: 671 of 2,651 (25%)

People under 12 px are missed most often, but most missed people (1,237 of 1,737) are 12 px or larger. Most tiles show clearly visible warm figures at 60 m at night, often standing next to other people or on a bright road. In 13 of the 24 tiles the model scored the person 0.30–0.56, just under the 0.565 threshold, so many misses are near misses rather than objects the model never saw. Five tiles have no Person prediction on the object at all.

## HIT test: missed people, day vs night

![hit_missed_people_day_night](hit_missed_people_day_night.png)

- day: 114 missed of 149 (77%)
- night: 1,623 of 5,434 (30%)
- by altitude: 60–80 m 1,580 of 5,357 (29%), 90–110 m 33 of 47 (70%), 120–130 m 124 of 179 (69%)

Daytime people are rare in this fold (149), and the model misses 77% of them. Every day tile is a small, compact warm blob seen from 110–130 m, so in this fold day and high altitude go together and cannot be told apart. Night misses are mostly 60 m frames like those on the size sheet: larger figures, often low-scored (0.00–0.20), in groups or by roads.

## HIT test: missed bicycles

![hit_missed_bicycles](hit_missed_bicycles.png)

- Bicycle: 1,091 missed of 1,477 (74%)

Almost all the missed bicycles stand parked in tight rows or racks, with overlapping boxes, in day and night frames from 90–130 m (half the tiles are day frames at 130 m). Often a neighbouring bicycle is found (red) while the one next to it is not. In 11 of the 18 tiles the object has no Bicycle prediction or a score of 0.09 or less.

## HIT test: missed cars and other vehicles

![hit_missed_vehicles](hit_missed_vehicles.png)

- Car: 740 missed of 2,412 (31%)
- OtherVehicle: 75 missed of 77 (97%)

The missed cars in these tiles are dark (cold) or partly hidden, by trees, other cars or the image edge, and most have no Car prediction on them at all. OtherVehicle is missed almost every time: the tiles show vans and small trucks that look like cars. In two tiles a red box covers the vehicle, which can only mean that a prediction of another class sits on it.

## HIT test: false alarms by predicted class

![hit_false_alarms_by_class](hit_false_alarms_by_class.png)

- Person: 229, Car: 154, Bicycle: 75, OtherVehicle: 28 (486 in 1,215 frames)
- by type: background 255, loc/dup 169, other class 62

About half the false alarms (255) have no labelled object near them. Several Person ones look like warm person-shaped blobs, and they could be people nobody labelled; we have not checked this. Most of the rest are second or badly placed boxes next to real objects (169). In the tiles these are Person boxes in groups of people and Bicycle boxes in racks. Car false alarms sit on building parts, rooftop equipment and partly labelled cars. Most OtherVehicle false alarms are on real cars (`other class`), the mirror image of the OtherVehicle misses.

## BIRDSAI dev: Person false alarms on animals

![birdsai_person_on_animal](birdsai_person_on_animal.png)

- Person on animal: 947 of the 1,176 Person false alarms (81%), in 1,325 frames that contain animals

Most Person false alarms on BIRDSAI land on animals: elephants, giraffes and smaller animals, 11–72 px across. The model is confident about them, scoring 0.59–0.82 in the tiles. Every one is a `background` false alarm, because people and animals never share a BIRDSAI dev frame. Single, upright animal shapes, such as a giraffe from the side or an elephant from behind, look like warm people to the model.

## BIRDSAI dev: missed people

![birdsai_missed_people](birdsai_missed_people.png)

- Person: 1,247 missed of 1,261 (99%); 16+px: 730 of 742

Size does not explain these misses, since nearly all large people are missed too. The tiles show people as faint, low-contrast grey shapes on noisy, striped backgrounds. That is quite unlike HIT-UAV's bright, sharp figures. Almost no tile has any Person prediction on the person (`s=-`, at most 0.00), so the model does not even rate them as weak candidates.

## MONET test: misses (all classes)

![monet_missed](monet_missed.png)

- Person: 1,065 missed of 2,238 (48%); 8-12px: 753 of 1,510 (50%), 12-16px: 264 of 607 (43%)
- Car: 227 missed of 958 (24%)
- false alarms: 61 in 724 frames (Person 49, Car 12; 42 of them loc/dup)

MONET people are small (mostly 8–16 px), and the model misses about half of them at every size in that range. In many tiles the missed person stands next to people it did find, or against a bright, saturated background. One missed person has a 0.71 Person box on it. In a crowd, greedy matching gives that box to a neighbour, so one box ends up covering two people. Two of the three missed cars in the sheet scored 0.53, just under the threshold.
