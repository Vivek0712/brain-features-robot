# Rule 2: is the loss a matter of scaling?

Written on 30 December 2026, after the test of RULE.md was scored and after an unplanned check on 300 development rooms (paper, Section 5.5). Committed locally before any room of this test existed. RULE.md and its verdict ("hurts", with a linear reader on standardised features) stay as they are.

**Why.** RULE.md fixed one scaling, standardised features, for every feature set. On development rooms a linear reader on whitened features gave TRIBE v2 mini and V-JEPA 2 96.7% each. That check was unplanned and small.

**Rooms.** 1,000 new rooms, test looks, 200 per kind, seeds from 120,000. Same generator, look and features as before. Scored once.

**Reader.** L2 multinomial logistic regression, the nine values of C of RULE.md. For each feature set, scaling (standardised or whitened) and C are chosen together by the same 5-fold cross-validation inside the 1,500 training rooms, with the scaling computed inside each fold. Ties go to standardised, then to the smaller C. Whitening keeps directions whose variance is above 1e-6 of the largest, as before. No development or test room is used for a choice.

**Main estimand.** Paired accuracy difference, TRIBE minus V-JEPA 2, 95% interval from 10,000 bootstrap draws over rooms.
Words, checked in this order: "helps" if the interval is above 0 and the mean is at least 3 points; "hurts" if it is below 0 and the mean is at most -3; "practically equal" if the whole interval lies within +/-3; "a small difference" if the interval excludes 0; otherwise "undecided". V-JEPA 2 is near its ceiling, so "helps" is out of reach in practice.

**Second.** TRIBE minus the mean of the 10 random-weight draws, each with its own chosen scaling, resampling rooms and draws.

**Also reported, descriptive.** The readers of RULE.md, unchanged, on these rooms (does the first verdict repeat?), and all sets with whitening.

If the main word is "practically equal" or "a small difference", the paper says that the loss found under RULE.md came mostly from the scaling of the reader. If it is "hurts", the paper says that the loss stays when the scaling is chosen fairly. No third test of this question will be run for this paper.
