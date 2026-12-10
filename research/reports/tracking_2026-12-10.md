# Track confirmation vs Person false alarms

Model `/kaggle/input/notebooks/devgurucodes/thermal-yolo26s-p2-hitmonet20-date0-s0/runs/yolo26s-p2_hitmonet20_date0_s0/weights/best.pt`, ByteTrack (bytetrack.yaml defaults), detector conf 0.1, imgsz 640, IoU 0.5. Rule `N of M`: alert once a track scored >= t in N of its last M frames, then stays on while the track lives. `detector only` = every Person detection >= t, no tracker.
FA/min assumes {'monet': 30.0, 'birdsai': 30.0} fps (not documented by either dataset). A false alert is a track confirmation whose box matches no GT person; FP boxes count every unmatched alert box per frame.

## monet (all sequences)

Frames used per sequence (used / available): dirtroad_02:labels 3443/3443, runway_11:labels 3781/3781

| rule | t | recall | FP boxes/100f | false alerts/min | false alerts/100f | GT tracks alerted | median time-to-alert (frames) |
|---|---|---|---|---|---|---|---|
| detector only | 0.25 | 0.675 | 19.6 | - | - | - | - |
| 1 of 2 | 0.25 | 0.503 | 8.8 | 25.91 | 1.440 | 89/100 | 6.0 |
| 3 of 6 | 0.25 | 0.422 | 5.8 | 12.21 | 0.678 | 84/100 | 15.0 |
| 5 of 10 | 0.25 | 0.363 | 4.4 | 7.48 | 0.415 | 81/100 | 18.0 |
| 10 of 20 | 0.25 | 0.254 | 2.7 | 3.74 | 0.208 | 78/100 | 25.5 |
| detector only | 0.40 | 0.627 | 11.6 | - | - | - | - |
| 1 of 2 | 0.40 | 0.500 | 8.2 | 22.43 | 1.246 | 89/100 | 6.0 |
| 3 of 6 | 0.40 | 0.417 | 5.4 | 11.21 | 0.623 | 83/100 | 15.0 |
| 5 of 10 | 0.40 | 0.359 | 4.2 | 6.23 | 0.346 | 81/100 | 18.0 |
| 10 of 20 | 0.40 | 0.252 | 2.7 | 3.74 | 0.208 | 78/100 | 26.0 |
| detector only | 0.50 | 0.579 | 8.4 | - | - | - | - |
| 1 of 2 | 0.50 | 0.490 | 7.3 | 17.19 | 0.955 | 89/100 | 7.0 |
| 3 of 6 | 0.50 | 0.408 | 5.1 | 9.72 | 0.540 | 83/100 | 16.0 |
| 5 of 10 | 0.50 | 0.350 | 3.9 | 5.73 | 0.318 | 81/100 | 19.0 |
| 10 of 20 | 0.50 | 0.243 | 2.5 | 3.74 | 0.208 | 77/100 | 27.0 |
| detector only | 0.60 | 0.494 | 5.5 | - | - | - | - |
| 1 of 2 | 0.60 | 0.465 | 6.0 | 13.21 | 0.734 | 86/100 | 8.0 |
| 3 of 6 | 0.60 | 0.379 | 4.2 | 6.73 | 0.374 | 81/100 | 16.0 |
| 5 of 10 | 0.60 | 0.317 | 3.1 | 4.24 | 0.235 | 78/100 | 20.0 |
| 10 of 20 | 0.60 | 0.212 | 1.7 | 2.24 | 0.125 | 68/100 | 28.0 |

### monet per sequence, t = 0.40

**dirtroad_02:labels**

| rule | t | recall | FP boxes/100f | false alerts/min | false alerts/100f | GT tracks alerted | median time-to-alert (frames) |
|---|---|---|---|---|---|---|---|
| detector only | 0.40 | 0.597 | 13.4 | - | - | - | - |
| 1 of 2 | 0.40 | 0.477 | 8.5 | 28.23 | 1.568 | 55/65 | 5.0 |
| 3 of 6 | 0.40 | 0.397 | 4.8 | 10.98 | 0.610 | 51/65 | 15.0 |
| 5 of 10 | 0.40 | 0.344 | 3.5 | 6.80 | 0.378 | 49/65 | 17.0 |
| 10 of 20 | 0.40 | 0.247 | 2.1 | 3.14 | 0.174 | 46/65 | 26.5 |

**runway_11:labels**

| rule | t | recall | FP boxes/100f | false alerts/min | false alerts/100f | GT tracks alerted | median time-to-alert (frames) |
|---|---|---|---|---|---|---|---|
| detector only | 0.40 | 0.662 | 9.9 | - | - | - | - |
| 1 of 2 | 0.40 | 0.526 | 8.0 | 17.14 | 0.952 | 34/35 | 10.5 |
| 3 of 6 | 0.40 | 0.440 | 6.0 | 11.43 | 0.635 | 32/35 | 16.0 |
| 5 of 10 | 0.40 | 0.376 | 4.7 | 5.71 | 0.317 | 32/35 | 18.0 |
| 10 of 20 | 0.40 | 0.258 | 3.2 | 4.28 | 0.238 | 32/35 | 25.0 |

## birdsai (all sequences)

Frames used per sequence (used / available): 0000000364_0000000000 (people) 1500/7957, 0000000363_0000000000 (people) 1500/2785, 0000000354_0000000000 (people) 1500/1752, 0000000367_0000000000 (animals only) 1500/5448, 0000000067_0000000041 (animals only) 975/975, 0000000062_0000000000 (animals only) 449/449

| rule | t | recall | FP boxes/100f | false alerts/min | false alerts/100f | false alerts on animals/min | GT tracks alerted | median time-to-alert (frames) |
|---|---|---|---|---|---|---|---|---|
| detector only | 0.25 | 0.023 | 154.0 | - | - | - | - | - |
| 1 of 2 | 0.25 | 0.017 | 135.3 | 171.17 | 9.510 | 73.22 | 4/9 | 626.0 |
| 3 of 6 | 0.25 | 0.007 | 115.4 | 109.35 | 6.075 | 50.19 | 4/9 | 1295.5 |
| 5 of 10 | 0.25 | 0.003 | 104.7 | 48.73 | 2.707 | 39.28 | 3/9 | 1337.0 |
| 10 of 20 | 0.25 | 0.001 | 90.6 | 32.97 | 1.832 | 27.88 | 1/9 | 1424.0 |
| detector only | 0.40 | 0.019 | 115.5 | - | - | - | - | - |
| 1 of 2 | 0.40 | 0.016 | 128.9 | 144.26 | 8.015 | 63.28 | 4/9 | 626.0 |
| 3 of 6 | 0.40 | 0.006 | 108.8 | 84.86 | 4.714 | 43.40 | 4/9 | 1295.5 |
| 5 of 10 | 0.40 | 0.003 | 98.1 | 38.55 | 2.142 | 32.25 | 3/9 | 1337.0 |
| 10 of 20 | 0.40 | 0.001 | 85.0 | 28.61 | 1.589 | 24.49 | 1/9 | 1424.0 |
| detector only | 0.50 | 0.015 | 90.1 | - | - | - | - | - |
| 1 of 2 | 0.50 | 0.014 | 117.8 | 107.41 | 5.967 | 52.86 | 4/9 | 627.5 |
| 3 of 6 | 0.50 | 0.005 | 98.2 | 61.83 | 3.435 | 34.91 | 3/9 | 1329.0 |
| 5 of 10 | 0.50 | 0.003 | 86.9 | 32.25 | 1.791 | 27.16 | 3/9 | 1337.0 |
| 10 of 20 | 0.50 | 0.000 | 76.1 | 25.70 | 1.428 | 22.06 | 0/9 | - |
| detector only | 0.60 | 0.008 | 59.5 | - | - | - | - | - |
| 1 of 2 | 0.60 | 0.010 | 99.8 | 67.40 | 3.745 | 40.49 | 4/9 | 1304.0 |
| 3 of 6 | 0.60 | 0.003 | 83.7 | 40.01 | 2.223 | 27.40 | 3/9 | 1329.0 |
| 5 of 10 | 0.60 | 0.001 | 76.4 | 25.70 | 1.428 | 22.79 | 2/9 | 1337.5 |
| 10 of 20 | 0.60 | 0.000 | 61.1 | 19.15 | 1.064 | 16.49 | 0/9 | - |

### birdsai per sequence, t = 0.40

**0000000364_0000000000 (people)**

| rule | t | recall | FP boxes/100f | false alerts/min | false alerts/100f | false alerts on animals/min | GT tracks alerted | median time-to-alert (frames) |
|---|---|---|---|---|---|---|---|---|
| detector only | 0.40 | 0.001 | 3.0 | - | - | - | - | - |
| 1 of 2 | 0.40 | 0.005 | 2.6 | 19.20 | 1.067 | 0.00 | 1/1 | 9.0 |
| 3 of 6 | 0.40 | 0.001 | 0.7 | 3.60 | 0.200 | 0.00 | 1/1 | 9.0 |
| 5 of 10 | 0.40 | 0.000 | 0.2 | 1.20 | 0.067 | 0.00 | 0/1 | - |
| 10 of 20 | 0.40 | 0.000 | 0.0 | 0.00 | 0.000 | 0.00 | 0/1 | - |

**0000000363_0000000000 (people)**

| rule | t | recall | FP boxes/100f | false alerts/min | false alerts/100f | false alerts on animals/min | GT tracks alerted | median time-to-alert (frames) |
|---|---|---|---|---|---|---|---|---|
| detector only | 0.40 | 0.038 | 16.1 | - | - | - | - | - |
| 1 of 2 | 0.40 | 0.031 | 12.0 | 97.20 | 5.400 | 0.00 | 3/3 | 1243.0 |
| 3 of 6 | 0.40 | 0.012 | 2.9 | 22.80 | 1.267 | 0.00 | 3/3 | 1301.0 |
| 5 of 10 | 0.40 | 0.006 | 1.0 | 2.40 | 0.133 | 0.00 | 3/3 | 1337.0 |
| 10 of 20 | 0.40 | 0.002 | 0.4 | 1.20 | 0.067 | 0.00 | 1/3 | 1424.0 |

**0000000354_0000000000 (people)**

| rule | t | recall | FP boxes/100f | false alerts/min | false alerts/100f | false alerts on animals/min | GT tracks alerted | median time-to-alert (frames) |
|---|---|---|---|---|---|---|---|---|
| detector only | 0.40 | 0.000 | 44.9 | - | - | - | - | - |
| 1 of 2 | 0.40 | 0.000 | 37.0 | 226.80 | 12.600 | 0.00 | 0/5 | - |
| 3 of 6 | 0.40 | 0.000 | 10.5 | 145.20 | 8.067 | 0.00 | 0/5 | - |
| 5 of 10 | 0.40 | 0.000 | 0.9 | 3.60 | 0.200 | 0.00 | 0/5 | - |
| 10 of 20 | 0.40 | 0.000 | 0.1 | 1.20 | 0.067 | 0.00 | 0/5 | - |

**0000000367_0000000000 (animals only)**

| rule | t | recall | FP boxes/100f | false alerts/min | false alerts/100f | false alerts on animals/min | GT tracks alerted | median time-to-alert (frames) |
|---|---|---|---|---|---|---|---|---|
| detector only | 0.40 | - | 388.5 | - | - | - | - | - |
| 1 of 2 | 0.40 | - | 496.4 | 230.40 | 12.800 | 180.00 | 0/0 | - |
| 3 of 6 | 0.40 | - | 450.5 | 154.80 | 8.600 | 123.60 | 0/0 | - |
| 5 of 10 | 0.40 | - | 421.5 | 116.40 | 6.467 | 92.40 | 0/0 | - |
| 10 of 20 | 0.40 | - | 375.5 | 94.80 | 5.267 | 76.80 | 0/0 | - |

**0000000067_0000000041 (animals only)**

| rule | t | recall | FP boxes/100f | false alerts/min | false alerts/100f | false alerts on animals/min | GT tracks alerted | median time-to-alert (frames) |
|---|---|---|---|---|---|---|---|---|
| detector only | 0.40 | - | 183.6 | - | - | - | - | - |
| 1 of 2 | 0.40 | - | 138.3 | 216.00 | 12.000 | 204.92 | 0/0 | - |
| 3 of 6 | 0.40 | - | 113.6 | 144.00 | 8.000 | 140.31 | 0/0 | - |
| 5 of 10 | 0.40 | - | 95.6 | 103.38 | 5.744 | 103.38 | 0/0 | - |
| 10 of 20 | 0.40 | - | 68.5 | 68.31 | 3.795 | 68.31 | 0/0 | - |

**0000000062_0000000000 (animals only)**

| rule | t | recall | FP boxes/100f | false alerts/min | false alerts/100f | false alerts on animals/min | GT tracks alerted | median time-to-alert (frames) |
|---|---|---|---|---|---|---|---|---|
| detector only | 0.40 | - | 0.0 | - | - | - | - | - |
| 1 of 2 | 0.40 | - | 0.0 | 0.00 | 0.000 | 0.00 | 0/0 | - |
| 3 of 6 | 0.40 | - | 0.0 | 0.00 | 0.000 | 0.00 | 0/0 | - |
| 5 of 10 | 0.40 | - | 0.0 | 0.00 | 0.000 | 0.00 | 0/0 | - |
| 10 of 20 | 0.40 | - | 0.0 | 0.00 | 0.000 | 0.00 | 0/0 | - |

Budget hit: False. Elapsed 10 min on 0.