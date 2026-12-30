# Results that are not in the paper

All numbers come from the stored results. Sets, classifiers and names are those of the paper. "Shifted" rooms have floor patterns and small-object colors that never occur in training.

## Main test by room class

Tuned linear classifier on standardized features, % correct of 1,000 rooms, 200 per class. Intervals: Wilson 95%. Random weights: mean and range over 10 networks.

| Features | All | Interval or range | Ball | Toy | Wall | Second robot | Clear floor |
|---|---|---|---|---|---|---|---|
| TRIBE v2 mini | 88.3 | 86.2 to 90.1 | 87.5 | 81.0 | 97.5 | 99.5 | 76.0 |
| V-JEPA 2 | 97.8 | 96.7 to 98.5 | 99.0 | 99.0 | 99.0 | 100.0 | 92.0 |
| Random weights | 93.8 | 90.1 to 95.5 | 97.0 | 90.9 | 97.6 | 100.0 | 83.4 |

## Follow-up test by room class

% correct of 1,000 rooms, 200 per class.

| Features | Normalization | Ball | Toy | Wall | Second robot | Clear floor |
|---|---|---|---|---|---|---|
| TRIBE v2 mini | standardized | 86.0 | 79.5 | 96.0 | 100.0 | 71.5 |
| V-JEPA 2 | standardized | 99.5 | 94.5 | 97.5 | 100.0 | 89.5 |
| TRIBE v2 mini | whitened | 99.0 | 91.5 | 98.5 | 100.0 | 87.0 |
| V-JEPA 2 | whitened | 98.5 | 95.5 | 93.0 | 100.0 | 83.0 |

## Few-shot test at every size

Main-test rooms, % correct, mean over 50 draws of examples (one draw at 300). Standardized features. Only the mean over 1, 2 and 5 was planned.

| Rooms per class | TRIBE v2 mini | V-JEPA 2 | Random weights, mean of 10 | TRIBE minus V-JEPA 2 |
|---|---|---|---|---|
| 1 | 41.6 | 39.3 | 41.9 | +2.3 [+0.4, +4.2] |
| 2 | 47.6 | 48.5 | 47.7 | -0.9 [-2.6, +0.6] |
| 5 | 52.7 | 63.0 | 58.8 | -10.3 [-11.9, -8.8] |
| 10 | 57.5 | 75.9 | 70.5 | -18.4 [-20.1, -16.7] |
| 20 | 64.8 | 85.1 | 79.1 | -20.3 [-22.0, -18.5] |
| 50 | 76.2 | 93.3 | 87.6 | -17.1 [-18.7, -15.4] |
| 100 | 82.4 | 95.9 | 91.0 | -13.5 [-15.1, -11.9] |
| 300 | 88.0 | 97.9 | 93.8 | -9.9 [-11.8, -8.1] |

Over 1, 2 and 5 examples, TRIBE v2 mini minus the mean of the random networks is -2.2 points [-3.3, -1.1] (descriptive).

## Few examples on development rooms

The runs from which the penalties of the few-shot test were taken: 300 shifted development rooms, mean over 20 draws. C was chosen on these same rooms, so the values are optimistic.

| Rooms per class | TRIBE v2 mini | C | V-JEPA 2 | C | Random weights, mean (range of 10) |
|---|---|---|---|---|---|
| 1 | 42.6 | 1e-4 | 39.3 | 1e-3 | 42.9 (41.7 to 43.4) |
| 2 | 48.1 | 1e-3 | 46.9 | 1e2 | 47.9 (47.3 to 48.8) |
| 5 | 53.5 | 1e-3 | 62.6 | 1e4 | 59.0 (57.6 to 60.2) |
| 10 | 60.2 | 1e-1 | 75.5 | 1e4 | 71.5 (70.4 to 72.7) |
| 20 | 66.4 | 1e0 | 85.0 | 1e4 | 79.8 (77.7 to 82.2) |
| 50 | 75.9 | 1e2 | 93.4 | 1e3 | 87.4 (84.9 to 89.5) |
| 100 | 82.5 | 1e3 | 96.3 | 1e1 | 91.2 (88.6 to 93.6) |
| 300 | 88.3 | 1e3 | 97.3 | 1e0 | 93.8 (88.3 to 95.7) |

## Distance, offset and size of balls and toys

R2 of a ridge regression from each feature set. Training: 5-fold cross-validation in 300 training rooms per class, at the best penalty. Shifted: 60 shifted development rooms per class. Size is the logarithm of the visible pixels before the picture is cropped. Random: median of 10 networks. A negative value is worse than predicting the mean.

| Object | Target | TRIBE, training | V-JEPA 2, training | Random, training | TRIBE, shifted | V-JEPA 2, shifted | Random, shifted |
|---|---|---|---|---|---|---|---|
| Ball | distance | 0.26 | 0.58 | 0.42 | -0.57 | 0.52 | 0.08 |
|  | offset | 0.00 | 0.24 | 0.10 | -0.07 | -0.01 | -0.21 |
|  | size | 0.26 | 0.50 | 0.41 | -1.06 | 0.31 | 0.07 |
| Toy | distance | 0.14 | 0.41 | 0.26 | -0.52 | 0.02 | -0.29 |
|  | offset | 0.07 | 0.13 | 0.09 | -0.34 | 0.07 | 0.12 |
|  | size | 0.12 | 0.42 | 0.24 | -0.44 | 0.12 | -0.52 |

The regression uses standardized features, and no other normalization was tried, so a lower value for TRIBE may also reflect the normalization. The table describes linear readability of a token-averaged vector and does not show that information is absent. With 60 to 300 rooms per class, single entries are noisy.

## Predicted cortex as a feature

Tuned linear classifier, standardized, on the 20,484 predicted cortical values: 96.0% on development rooms with training appearance and 86.3% on shifted development rooms. The encoder output gives 96.0% and 87.3%.

## Post hoc analysis on whitened features, more detail

With whitened TRIBE features and standardized V-JEPA 2 features, the difference on the 300 shifted development rooms is -0.3 points [-2.7, +1.7]. If the whitening is computed once on all training rooms, cross-validation chooses a larger C for V-JEPA 2, and the values are 97.3% for TRIBE and 92.0% for V-JEPA 2. For this reason the second analysis plan computes the normalization inside each fold.

## Side measures of the pilot

500 pilot test rooms, %. Few examples and 64 frames use the kNN classifier. The kNN scores with 16 frames, including those with few examples (20 draws), use eight clips for TRIBE and random weights and one repeated clip for V-JEPA 2, so those inputs are unequal. Abstention uses the lowest confidence limit that gave 95% correct answers on development rooms.

| Measure | TRIBE v2 mini | V-JEPA 2 | Random weights |
|---|---|---|---|
| MLP, lowest and highest of 5 seeds | 78.0 to 82.4 | 98.2 to 98.6 | 95.2 to 96.4 |
| MLP by class: ball | 78.8 | 100.0 | 99.0 |
| MLP by class: toy | 58.2 | 96.4 | 85.2 |
| MLP by class: wall | 94.8 | 100.0 | 100.0 |
| MLP by class: second robot | 100.0 | 100.0 | 100.0 |
| MLP by class: clear floor | 71.8 | 95.4 | 94.6 |
| MLP with abstention: rooms answered | 76.8 | 98.8 | 96.6 |
| MLP with abstention: correct when answered | 89.8 | 99.2 | 97.5 |
| kNN, 95% interval | 52.2 to 60.9 | 55.4 to 64.0 | 53.0 to 61.7 |
| kNN, 1 room per class | 39.1 | 35.3 | 35.4 |
| kNN, 5 rooms per class | 49.0 | 49.2 | 46.0 |
| kNN, 10 rooms per class | 51.2 | 52.6 | 50.4 |
| kNN, 64 frames | 56.4 | 58.0 | 59.0 |

The pilot project also ran two later tests, of the robot's movement and of roaming in larger rooms. They do not bear on the comparison of features and are documented in [microduck-brain-lab](https://github.com/Vivek0712/microduck-brain-lab).
