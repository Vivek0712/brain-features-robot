# Details settled beyond the analysis plans, corrections and later additions

Names follow the files. The [README](../README.md) maps them to the names in the paper. The analysis plans themselves are never edited.

## Settled in the code before the main test

- **Convergence of the linear classifier (E1).** A fit stops when a bound on the distance to the exact weights falls below 1e-3 of their length. The largest such bound over the 12 fits is 0.97e-3. Ties in cross-validation go to the smaller C.
- **Outcome labels.** `RULE.md` ends its list for E1 with "a small difference" or "undecided". The code uses the first if the interval excludes 0 and the second if it does not. For E3 and E4 the analysis plan gives only the positive labels. The code adds "does not help with few examples" and "less robust" for the reverse, and "no clear difference" for E4 if the interval includes 0.
- **An extra interval.** Beside the bootstrap over rooms that the analysis plan fixes, we report one that resamples groups of five rooms, because rooms with the same seed share some noise streams across the five classes. It gives [-11.3, -7.7] for the main comparison.
- **MLP checkpoints (E2).** As in the pilot, development rooms with training appearance choose the stopping step. Shifted development rooms choose the configuration only. Whitening is computed on the training rooms and leaves out directions with less than 1e-6 of the largest variance. One random network (`random0`) is used. The chosen learning rates are 3e-3 (TRIBE), 1e-4 (V-JEPA 2) and 3e-3 (random weights). All lie at an end of the grid, and the grid was not extended.
- **Few-shot draws (E3).** C is chosen with 20 draws that are separate from the 50 test draws. The size of 300 per class uses every training room, so it has a single draw. Standardization uses the drawn examples only. For several sizes the chosen C lies at an end of the grid.
- **Corruption level (E4).** The analysis plan left it open. It was set on two example pictures: Gaussian blur with a standard deviation of 2.5 pixels, the gain of the room, then pixel noise with a standard deviation of 40 gray levels.
- **Rooms.** All rooms are scored, including those in which a ball or toy has left the picture at the last frame. In the main test these are 2 of 200 rooms with a ball and 23 of 200 with a toy. In shifted development they are 0 of 60 and 3 of 60, and in the training rooms 0 of 300 and 24 of 300. This was not recorded for walls and robots.

## Corrections

- **Audit numbers in the first analysis plan.** `RULE.md` quotes 96.3, 99.0 and 97.3% for a tuned linear probe on development rooms. They came from an exploratory audit that took the best C on the development rooms themselves, and its scripts were not kept. The committed code, which chooses C inside the training rooms, gives 96.0, 98.3 and 97.3%. The paper uses the committed values.
- **Published count of directions.** The pilot report gave 4, 17 and 17 directions for 90% of the variance. They were computed on the first 1,000 training rooms, which held no clear floor. On all 1,500 rooms the raw features need 4 (TRIBE), 16 (V-JEPA 2) and 14 to 17 (random networks).
- **Kicks in the pilot runs with action.** Some kicks were counted when the ball was already rolling from a bump. Scored strictly, the robot that is told the right skill has 25 of 40 successful kicks where the count gives 29. The same scoring was used for every row.
- **File times of the pilot test.** The saved file of the runs with action carries an earlier file time than the saved test file, although those runs need the classifiers that the test program saves. The cause is copying: both files were made on a rented machine, and a slow copy of the test files finished five minutes after the other file had arrived. The command log shows that the test was scored first and once. The checksum of the saved classifiers is the same on both machines.
- **Section number in the second analysis plan.** `RULE-2.md` cites "Section 5.5" of the paper as it stood then. That is the paragraph "Post hoc analysis of whitened features", now in Section 5.4.

## Follow-up test (E5)

- The fitted classifiers for whitened features, the choices of normalization and the code were committed with `RULE-2.md`. The classifiers for standardized features are those of E1, unchanged.
- The post hoc analysis had already computed the cross-validation scores used to select the normalization, so the selection was known when the analysis plan was written.
- The analysis plan fixes an interval over rooms. The interval over groups of rooms with the same seed, [-2.3, +0.3], was computed later from the stored answers.

## Added after the main test

- The linear classifier on whitened features, on development rooms only.
- TRIBE against single configurations of the random network, and against the first configuration of V-JEPA 2, in E2.
- The drop of TRIBE against that of the random networks in E4.

The last two items use the answers stored when the test was scored. No new classifier was scored on the main-test rooms.
