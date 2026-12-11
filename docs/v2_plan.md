# Model-selection v2: pre-declared plan

Written and committed **before** v2 was run (see git history: this file and the v1 results are
committed together under tag `v1-results`, before any v2 code exists).

## Why

v1 tuned and selected models with a single 5-fold cross-validation on the training set. That CV
turned out to be too noisy to choose between models:

* on the training folds, *random* targeting scored a mean CV Qini of 0.053 (Men's) and 0.044
  (Women's) for conversion, as high as or higher than most uplift models;
* the fold-to-fold standard deviation of the Qini coefficient was of the same size as the gaps
  between models.

This was visible from the training data alone. After the v1 test evaluation, the client chose
(on 2026-12-11) to fix the selection procedure once and report both versions.

## What changes (and nothing else)

1. **Repeated CV for the purchase (conversion) outcome:** 3 repeats × 5 folds (seeds 42, 43, 44)
   for both tuning and selection; the score is the mean Qini coefficient over all 15 folds.
   Visit and spend keep single 5-fold CV, to stay inside the 15-minute runtime budget.
2. **Selection per campaign:** the Men's and Women's models may be different families. In v1 one
   family was chosen by the average over both campaigns.
3. **Ensemble candidate:** the simple average of the predicted uplift of the six tuned uplift
   models (S, T, class transformation, uplift RF, X, DR; for spend: S, T, X, DR). Its CV score
   is computed from the members' out-of-fold predictions on the same folds. It competes with the
   six single models on equal terms.

Unchanged: features, the train/test split, the parameter grids, the response and random
baselines, the economics (margin 30%, discount 15%, send cost Rs 0.25), choosing the contact
share on training out-of-fold predictions, and every metric.

## How it is reported

* The test set is evaluated once for v2. The report and README say plainly that the test set
  has now been used twice (v1 and v2), so the v2 numbers are slightly optimistic. For a clean
  number, use a fresh campaign test.
* v1 and v2 results are shown side by side, whichever is better.
* Both are reproducible from the same code:
  `python run_pipeline.py --selection v1 --artifacts artifacts/v1` and
  `python run_pipeline.py` (v2, the default).
