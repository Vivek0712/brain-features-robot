# Rule for the new brain experiments

Written on 30 December 2026, before any new test room existed. Committed locally before scoring; no outside registry was used. Simulation only.

**Why.** The first experiment (`brain-lab/docs/RULE-1.md`) gave 80.7% for TRIBE v2 mini, 98.4% for its input V-JEPA 2 and 95.8% for the same transformer with random weights, using one small network and 1,500 steps. An audit then found, on development rooms only, that a tuned linear probe gives 96.3, 99.0 and 97.3. So the gap may come from the probe. The first result stays in the paper unchanged.

**Question.** Do features from a model trained to predict brain activity help a robot choose a skill, compared with the features that model takes in, once every feature set gets a fairly tuned reader?

**Fresh rooms.** Same generator as before, new seeds that overlap nothing. Shifted development: test looks, 60 per class, seeds from 100,000, for choosing settings only. Fresh test: test looks, 200 per class, seeds from 110,000, scored once. One look of 16 frames over 4 s, held, as in the main setting before. Corrupted copy of the fresh test: the first 100 per class with stronger pixel noise and blur, levels fixed on two example pictures before any score.

**Feature sets.** TRIBE output (1,152); V-JEPA 2 (1,024); TRIBE with random weights (1,152), 10 draws.

**E1, tuned linear reader (main).** Standardised features, L2 multinomial logistic regression, C from 9 values between 1e-4 and 1e4 chosen for each feature set by 5-fold cross-validation inside train, run to convergence.
Main estimand: paired accuracy difference, TRIBE minus V-JEPA 2, on the fresh test, 95% interval from 10,000 bootstrap draws over rooms.
Decision: "helps" if the interval is above 0 and the mean is at least 3 points. "Hurts" if it is below 0 and the mean is at most -3. "Practically equal" if the whole interval lies within +/-3. Otherwise "a small difference" or "undecided", said in those words.
Second: TRIBE minus the mean of the 10 random draws, resampling rooms and draws.

**E2, the first reader, trained fairly.** The first MLP, with standardised or whitened input; 1,500 steps or up to 30,000 with early stopping (patience 3,000); learning rate from 1e-4, 3e-4, 1e-3, 3e-3 chosen per feature set on shifted development with 2 seeds; 5 seeds for the final fit. Estimand: how much of the TRIBE minus V-JEPA 2 gap of the original recipe is left with the tuned recipe, both on the fresh test.

**E3, few examples.** 1, 2, 5, 10, 20, 50, 100, 300 per class, 50 draws, the same examples for every feature set, linear reader with C fixed per size on development. Estimand: mean paired difference TRIBE minus V-JEPA 2 averaged over 1, 2 and 5 examples, resampling rooms and draws. "Helps with few examples" if the interval is above 0.

**E4, corruption.** E1's fitted readers on the corrupted rooms. Estimand: the drop in accuracy of TRIBE minus the drop of V-JEPA 2, 95% interval. "More robust" if the drop is smaller and the interval excludes 0.

**Descriptive, development only, no claims of a test:** accuracy after the input projection and after each of the transformer's blocks, trained and random; predicted cortex as a feature; both sets cut to the same number of principal components; several measures of effective rank; ridge regression to distance, sideways offset and apparent size of ball and toy.

**Always.** The old 500 test rooms are not used for any new choice or claim. Scope of every claim: TRIBE v2 mini, video only, 8 identical time steps, simulated pictures. Everything is reported, whichever way it goes.
