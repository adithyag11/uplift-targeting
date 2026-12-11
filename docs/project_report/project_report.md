<div class="cover" markdown="1">

# Uplift-based campaign targeting

<p class="subtitle">Project report: predicting who buys <em>because of</em> a marketing email, and deciding who should get one</p>

<div class="meta" markdown="1">
Adithya Girish · 11 December 2026<br>
Code, data pipeline, app and results: <code>github.com/adithyag11/uplift-targeting</code><br>
Companion document: the 6-page business report for marketing managers (<code>docs/report/report.pdf</code>)
</div>

</div>

<div class="pagebreak"></div>

## Abstract

Marketing emails are usually targeted with response models, which rank customers by how likely
they are to buy. Those rankings put "sure things", who would buy anyway, at the top. Uplift
models instead estimate how much the email *changes* each customer's chance of buying. This
project builds, evaluates and packages uplift models on the Hillstrom MineThatData experiment:
64,000 customers randomly assigned to a Men's email, a Women's email or no email.

The randomised test shows both emails work: the Men's email raises the two-week purchase rate
from 0.57% to 1.25%, and the Women's email by 0.31 percentage points. Seven uplift models
(S-, T- and X-learners, class transformation, uplift random forest, DR-learner and an ensemble)
were tuned by cross-validation on a 70% training split and evaluated once on a 30% test split
with bootstrap intervals. For purchases, which only about 1% of customers make, no uplift model
ranked customers reliably better than a response model. For website visits the Women's email
shows a real targeting signal. A profit model with an agreed 30% margin, 15% coupon and ₹0.25
send cost shows the coupon, not the targeting, decides profitability. The recommended policy is
the Men's email to the whole list without a coupon, worth about $14,900 extra profit per 64,000
customers (95% interval $10,900 to $18,900).

The deliverable is a tested Python package (97% coverage), a one-command reproducible pipeline
(11 minutes on a laptop), four notebooks, a four-page Streamlit app, a target list, a
scalability check on 1.4 million Criteo rows, and two reports.

<div class="pagebreak"></div>

<div class="toc" markdown="1">

**Contents**

[TOC]

</div>

<div class="pagebreak"></div>

## 1. Introduction

### 1.1 The problem

A campaign email is worth sending only if it changes what the customer does. Every customer
falls into one of four groups: **persuadables** buy only if emailed; **sure things** buy either
way; **lost causes** never buy; **sleeping dogs** buy only if *not* emailed. Only persuadables
add sales. Sure things add cost, especially when the email carries a coupon, and sleeping dogs
lose sales.

A response model predicts P(buy | emailed) and cannot tell persuadables from sure things. An
uplift model estimates the *conditional average treatment effect*

<p style="text-align:center">τ(x) = P(buy | emailed, x) − P(buy | not emailed, x)</p>

for a customer with traits x. Because no customer is observed both emailed and not emailed,
τ(x) can only be learned from a randomised experiment, and evaluated on groups rather than
individuals.

### 1.2 Objectives

The project proposal (11 December 2026) set fifteen functional requirements, summarised here and
traced to the implementation in Appendix A:

1. Load and validate the data; explore it; check the randomisation; estimate each campaign's
   average effect with 95% intervals (FR-01 to FR-04).
2. Build baselines (random, response) and uplift models, including an advanced learner, and
   model spend as well as purchases (FR-05 to FR-07, FR-15).
3. Evaluate on a held-out test set with Qini curves, AUUC, the Qini coefficient, uplift@k and
   deciles (FR-09).
4. Turn predictions into a two-campaign policy and a profit simulator, explain the models, and
   package everything in a Streamlit app with a target-list export (FR-08, FR-10 to FR-13).
5. Re-run the best models on the Criteo 10% sample (FR-14).

Non-functional requirements: Python 3.11+, laptop only, fixed seeds, one-command rebuild in under
15 minutes, app pages under 3 seconds, a `src/` package with at least 70% test coverage, and no
test-set leakage.

## 2. Data

### 2.1 Hillstrom MineThatData experiment

Kevin Hillstrom's 2008 public dataset covers 64,000 customers of a US apparel retailer who bought
in the previous twelve months. In a randomised email test they were split into three arms:
21,307 received a Men's merchandise email, 21,387 a Women's merchandise email and 21,306 no email
(equal-split chi-square p = 0.90). Outcomes were tracked for two weeks.

<div class="left" markdown="1">

| Column | Type | Meaning |
| --- | --- | --- |
| `recency` | integer 1–12 | Months since last purchase |
| `history` | dollars | Spend in the past year (median $158, range $30 to $3,346) |
| `history_segment` | 7 bands | Banded version of `history` |
| `mens`, `womens` | 0/1 | Bought men's / women's merchandise in the past year |
| `zip_code` | Urban / Suburban / Rural | Postcode type (45% suburban, 40% urban, 15% rural) |
| `newbie` | 0/1 | First purchase within the past twelve months |
| `channel` | Phone / Web / Multichannel | Purchase channels used in the past year |
| `segment` | 3 arms | Treatment: Mens E-Mail, Womens E-Mail, No E-Mail |
| `visit`, `conversion` | 0/1 | Visited the website / bought within two weeks |
| `spend` | dollars | Amount spent within two weeks |

</div>

Outcomes are rare: 14.7% of customers visited, 0.9% bought (578 buyers in total), and buyers
spent $116 on average. This rarity drives most of what follows.

### 2.2 Validation and cleaning (FR-01)

`data.validate()` checks the schema, types, nulls, allowed values, non-negative amounts and
outcome consistency (a buyer must have visited, spend must be zero without a purchase). It
raises a single error listing every problem. Notebook 01 demonstrates it on a deliberately
corrupted copy. The raw file passed every check. Cleaning fixes one typo in the raw file
(*Surburban* → *Suburban*) and adds a stable `customer_id`.

### 2.3 Criteo uplift benchmark (FR-14)

For scalability, the 10% sample of Criteo's public uplift dataset (Diemert et al., 2018) was
used: 1,397,960 users, 12 anonymised features, 85% treated, 4.7% visit rate and 0.29% conversion
rate.

## 3. The experiment: balance and average effects

### 3.1 Randomisation check (FR-03)

For every pre-treatment feature, the standardised mean difference (SMD) between each email arm
and the control arm is at most 0.016 in absolute value. The usual warning threshold is 0.1.
ANOVA and chi-square tests across all three arms give p-values between 0.36 and 0.93. The arms
are balanced, so differences in outcomes can be attributed to the emails.

### 3.2 Average treatment effects (FR-04)

Differences in means with Welch 95% confidence intervals, on all 64,000 customers:

<div class="tight" markdown="1">

{{table:ate}}

</div>

<figure><img src="figures/ate_conversion.png"><figcaption>Figure 1. Effect of each email on the
purchase rate, in percentage points with 95% intervals.</figcaption></figure>

Both emails raise all three outcomes, and the Men's email beats the Women's on each. The
purchase effect of the Men's email (+0.68 points) more than doubles the base rate.

### 3.3 Effects within segments

Before any modelling, splitting the effect by customer group shows where heterogeneity might
exist. The Women's email works mainly on customers who bought women's items (+0.51 points) and
on new customers (+0.53 points), and barely on anyone else. The Men's email works across the
board: it has the larger point estimate in 17 of the 19 groups checked, and the two exceptions
are small groups with wide intervals. Little heterogeneity in the stronger campaign is the first
hint that targeting may add little on top of emailing everyone.

## 4. Method

### 4.1 Split and leakage control

`features.split()` makes one 70/30 split (44,800 training, 19,200 test customers), stratified on
arm × purchase, with seed 42. It is called once, in `pipeline.run()`. Every tuning and selection
step sees only the training rows; the test rows are used once, for the final evaluation. The ids
are saved to `artifacts/tables/split.csv`, and a test checks that the test predictions cover
exactly those ids. Features are one-hot encoded with fixed category levels, so training and test
matrices always have the same columns.

### 4.2 Models

Each campaign is modelled against the no-email arm separately (two binary treatments).

<div class="left" markdown="1">

| Model | Library | Idea |
| --- | --- | --- |
| Random | numpy | Random order; the Qini baseline of zero |
| Response | LightGBM / logistic | P(buy \| emailed), trained on emailed customers only |
| S-learner | scikit-uplift | One model with the treatment flag as a feature; uplift = f(x, 1) − f(x, 0) |
| T-learner | scikit-uplift | Separate models for treated and control; uplift = difference of predictions |
| Class transformation | scikit-uplift | Predict the transformed label z = y·t + (1−y)(1−t); uplift = 2·P(z=1) − 1 |
| Uplift random forest | CausalML | Trees split directly on treatment-effect divergence (KL) |
| X-learner | CausalML | Imputes individual effects from each arm's outcome model, then regresses them |
| DR-learner | CausalML | Doubly robust pseudo-outcomes with cross-fitting; known propensity |
| Ensemble | this project | Simple average of the six uplift models' predictions |

</div>

Base learners are LightGBM (three regularised configurations, from 150 trees with 7 leaves and at
least 300 rows per leaf, to 300 trees with 4 leaves and at least 800 rows per leaf) or
L2-regularised logistic regression (C = 0.1). Spend uplift (FR-15) uses the same learners as
regressors (S, T, X, DR).

### 4.3 Tuning and model selection

Every model is tuned by cross-validated Qini coefficient on the training set only, with folds
stratified on arm × outcome. Two selection procedures were run and both are reported:

* **v1:** a single 5-fold CV; one model family is chosen for both campaigns by the mean CV score.
  It chose the T-learner (logistic) for purchases.
* **v2:** after v1, the single CV was found to be too noisy to separate models: even random
  targeting scored a mean CV Qini of about 0.05. A revised procedure was written down and
  committed *before* it was run (`docs/v2_plan.md`, git tag `v1-results`): 3 repeats × 5 folds for
  purchases, a separate choice for each campaign, and the ensemble as an extra candidate. It chose
  the T-learner for the Men's email and the ensemble for the Women's email.

v2 is the pre-declared default and drives the app and the target list. Because the test set was
looked at for both versions, test results for v2 are slightly optimistic. Section 6.2 compares
the two.

Cross-validated Qini for purchases under v2 (mean ± standard deviation over 15 folds; the chosen
model is in bold). The fold-to-fold spread is larger than the gaps between models:

<div class="tight" markdown="1">

{{table:cv_conversion}}

</div>

### 4.4 Evaluation (FR-09)

On the test set the project reports, for every model, campaign and outcome:

* the **Qini curve**: incremental outcomes when the top share of customers is targeted, using the
  scikit-uplift definition;
* the **Qini coefficient**: area between the model's Qini curve and the random line, normalised so
  that 0 is random and 1 is perfect; and **AUUC**, the area under the uplift curve;
* **uplift@k** for k = 10%, 20%, 30%, and observed uplift by predicted decile;
* 95% intervals from 300 stratified bootstrap resamples. A **paired bootstrap** applies the same
  resamples to every model, so differences between models get their own intervals.

The metrics were verified against `sklift.metrics` to 1e-10. The bootstrap computes weighted metrics on
presorted scores, which is much faster than re-sorting every resample. A test checks that it
gives exactly the same result as the straightforward implementation.

### 4.5 Policy and profit (FR-08, FR-10)

For each customer and campaign c, expected incremental profit is

<p style="text-align:center">profit<sub>c</sub> = τ<sub>c</sub>(x) · AOV · margin − coupon · AOV · P(buy | emailed c, x) − send cost</p>

and the customer gets the campaign with the higher profit, if it is positive. The middle term
was added to the proposal's formula with the client's agreement: a coupon in the email is paid on
every emailed customer's purchase, including sure things. AOV is $115.27, the training buyers'
average order. The defaults, agreed as realistic for an Indian apparel retailer, are a 30% margin,
a 15% coupon and ₹0.25 per email (≈ $0.003).

The simulator ranks customers by each strategy's score and, for every contact share from 0% to
100%, measures *realised* incremental purchases and revenue on test customers: within the
targeted group, emailed customers are compared with un-emailed ones. The contact share for each
strategy is chosen on out-of-fold predictions for the *training* customers, then checked on test.

### 4.6 Explainability (FR-11)

SHAP values are computed for a LightGBM surrogate fitted to each chosen model's predicted uplift
(R² of 0.97 for the Women's and 0.999 for the Men's model). This gives one explanation method
for every model family, including the ensemble. Plain-language profiles compare the top decile
of predicted uplift ("persuadables") and customers with negative predicted uplift ("sleeping
dogs") with the whole population. For each profile, the *observed* effect in that group is
checked too.

## 5. Implementation

### 5.1 Architecture

<div class="flow">
<div>data.py<br><span>download, validate, clean</span></div><span>→</span>
<div>features.py<br><span>encode, one split</span></div><span>→</span>
<div>experiment.py<br><span>balance, ATE</span></div><span>→</span>
<div>tuning.py + models.py<br><span>CV on train only</span></div><span>→</span>
<div>evaluation.py<br><span>test metrics, bootstrap</span></div><span>→</span>
<div>policy.py + simulator.py<br><span>profit, share</span></div><span>→</span>
<div>explain.py<br><span>SHAP, profiles</span></div><span>→</span>
<div>artifacts/<br><span>tables, figures, models, target list</span></div>
</div>

`pipeline.run()` runs these steps in order and writes everything to `artifacts/`. The notebooks,
the app and the reports only *read* from `artifacts/` or call the package, so no logic is copied.
The package has 14 modules (about 1,100 statements). `plots.py` holds every chart, so the app,
the notebooks and the saved PNGs look the same. They use one categorical palette, checked for
colour-blind separation.

### 5.2 Reproducibility and performance

* All seeds derive from one constant (42), including the DR-learner's internal cross-fitting
  folds, which CausalML does not seed by default. A test confirms two fits give identical
  predictions.
* Versions are pinned in `requirements.txt`. scikit-learn is held at 1.7.2, because CausalML 0.18
  passes an argument that scikit-learn 1.8 removed.
* `make all` rebuilds every result from the raw CSV. The v2 pipeline takes about 11 minutes on an
  Apple Silicon laptop, and the Criteo check about 80 seconds. Re-running both v1 and v2 from
  scratch reproduced every table, the target list and the profit figures exactly. Only timing
  columns differ.

### 5.3 Streamlit app (FR-12, FR-13)

The app (`streamlit run app.py`) has four pages and loads each in about 2 seconds the first time
and well under a second afterwards. Margin, coupon, send cost, currency (US$ or ₹) and campaign
size are sidebar inputs shared by all pages.

<div class="two">
<figure class="shot"><img src="figures/app_overview.png"><figcaption>Figure 2a. Overview: the A/B
readout.</figcaption></figure>
<figure class="shot"><img src="figures/app_models.png"><figcaption>Figure 2b. Model comparison:
Qini curves and metrics for any campaign and outcome.</figcaption></figure>
</div>

<div class="two">
<figure class="shot"><img src="figures/app_simulator.png"><figcaption>Figure 2c. Targeting
simulator: profit by share emailed for each strategy, break-even, and the strategy table (the
page continues with the target-list export).</figcaption></figure>
<figure class="shot"><img src="figures/app_lookup.png"><figcaption>Figure 2d. Customer lookup:
predicted uplift and the recommended email for any customer profile.</figcaption></figure>
</div>

The exported target list has one row per customer with the recommended campaign, predicted
uplift, model outputs, expected profit and decile. With the default inputs, the list recommends
an email for 47,471 of 64,000 customers (29,150 Men's, 18,321 Women's).

## 6. Results

### 6.1 Uplift models on purchases

Test-set Qini coefficient (95% bootstrap interval) and AUUC; the v2 choice for each campaign is
in bold:

<div class="tight" markdown="1">

{{table:test_conversion}}

</div>

<figure><img src="figures/qini_conversion_womens.png"><figcaption>Figure 3. Qini curves for the
Women's email, purchases, all models (test set).</figcaption></figure>

Every interval for purchases is wide (about ±0.12) and overlaps zero for most models. For the
Women's email, the DR-learner (0.173) and S-learner (0.129) did best on test, but neither was
the cross-validation favourite. For the Men's email, the chosen T-learner scored below random.
uplift@k for the chosen models against the baselines:

<div class="tight" markdown="1">

{{table:upliftk}}

</div>

<div class="two">
<figure><img src="figures/deciles_conversion_mens.png"><figcaption>Figure 4a. Men's email:
observed vs predicted uplift by decile.</figcaption></figure>
<figure><img src="figures/deciles_conversion_womens.png"><figcaption>Figure 4b. Women's email:
observed vs predicted uplift by decile.</figcaption></figure>
</div>

The decile plots show the problem directly. For the Men's email, the decile the model rated
*lowest* had the largest observed effect (+2.2 points).

### 6.2 v1 against v2

| Purchases, test Qini | Men's email | Women's email |
| --- | --- | --- |
| v1: T-learner, both campaigns | −0.040 (−0.169 to 0.068) | 0.146 (0.025 to 0.277) |
| v2: T-learner (Men's) / ensemble (Women's) | −0.040 (−0.169 to 0.068) | 0.081 (−0.041 to 0.192) |

The more careful v2 procedure did worse on test for the Women's email, though well within the
noise. Neither version's CV ranking carried over to the test set. The honest conclusion is that
with about 400 buyers in the training data, no selection procedure can reliably pick a
purchase-uplift model here.

### 6.3 Visits and spend

Visits are 15 times more common than purchases, and the signal is clearer:

<div class="tight" markdown="1">

{{table:test_visit}}

</div>

<figure><img src="figures/qini_visit_womens.png"><figcaption>Figure 5. Qini curves for the
Women's email, website visits (test set).</figcaption></figure>

Spend uplift (FR-15) is the noisiest target, because a few large orders dominate:

<div class="tight" markdown="1">

{{table:test_spend}}

</div>

Paired bootstrap of the chosen models against the baselines (the same 300 resamples for both):

<div class="tight" markdown="1">

{{table:paired}}

</div>

The one clear win is the Women's email on visits: the T-learner beats the response model in 99%
of resamples (difference +0.032, interval +0.002 to +0.060) and random in 99%.

### 6.4 Policy and profit

Strategies on the test customers at the default economics (15% coupon, 30% margin, ₹0.25 per
email), scaled to 64,000 customers. The share is chosen on training data. The 95% intervals come
from the bootstrap:

<div class="tight" markdown="1">

{{table:strategies}}

</div>

<figure><img src="figures/profit_curves.png"><figcaption>Figure 6. Extra profit by share of
customers emailed, test set, default economics.</figcaption></figure>

With the planned coupon no strategy reliably makes money. The coupon, paid on every emailed
buyer's order, costs more than the margin on the extra sales. The break-even uplift for the
Women's email at a 15% coupon is 0.45 points against an average effect of 0.31; for the Men's
email it is 0.64 points against 0.68. Varying the coupon and the margin, with the share re-chosen on
training data each time:

<div class="tight" markdown="1">

{{table:sensitivity}}

</div>

<figure><img src="figures/coupon_profit.png"><figcaption>Figure 7. Extra profit by coupon size
at 30% margin (test set).</figcaption></figure>

Without a coupon every strategy is profitable, and the likely-buyers ranking earns the most on
test. The recommendation therefore rests on the randomised experiment rather than on the models.
Emailing everyone with the Men's email, with no coupon, earns about $0.23 per email: **$14,900
per 64,000 customers (95% interval $10,900 to $18,900)**. That compares with $5,600 at a 10%
coupon and $1,000 at 15%.

### 6.5 Explainability

<div class="two">
<figure><img src="figures/shap_mens.png"><figcaption>Figure 8a. SHAP importance, Men's email
uplift model.</figcaption></figure>
<figure><img src="figures/shap_womens.png"><figcaption>Figure 8b. SHAP importance, Women's email
uplift model.</figcaption></figure>
</div>

The models attribute uplift mainly to past spend, past women's-item purchases and postcode type.
The predicted persuadables spent $505 in the past year (population average $241), 89% had bought
women's items (average 56%) and 27% buy through several channels (average 12%). The predicted
sleeping dogs are 1.4% of test customers, almost all rural. In that group the email actually
*raised* the purchase rate, by +1.6 points (interval −1.6 to +4.9). There is no evidence of real
sleeping dogs, and the models' negative predictions there are noise.

### 6.6 Criteo scalability check (FR-14)

The two model families with the best Hillstrom CV scores were refitted on 978,572 Criteo
training rows and evaluated on 419,388 test rows (100 bootstrap resamples):

<div class="tight" markdown="1">

{{table:criteo}}

</div>

<figure><img src="figures/criteo_qini_visit.png"><figcaption>Figure 9. Criteo, visits: Qini
curves on 419,388 test users.</figcaption></figure>

The whole check runs in about 80 seconds on a laptop. The pattern repeats: the uplift models
score slightly above the response model on visits, with overlapping intervals, and below it on
the rare conversions. The two families (T-learner and DR-learner) were picked by their Hillstrom
cross-validation scores, not by their Criteo results.

## 7. Testing and quality

* **96 tests** (pytest), covering 97% of the `src/` package (requirement: 70%; the client asked
  for 75%+). They cover:
  * data validation with every failure type
  * every metric against `sklift.metrics`, and the fast bootstrap against a reference version
  * the profit simulator and the policy, including the coupon term
  * model reproducibility, repeated CV and the ensemble
  * an end-to-end pipeline and Criteo run on synthetic data
  * each app page through Streamlit's `AppTest`
  * a check that re-pricing the saved target list reproduces its recommendations
* **Report tests.** `tests/test_report.py` recomputes every figure quoted in the business report
  from `artifacts/` and fails if any no longer matches. A deliberately changed number was caught.
* **Lint.** ruff and black over the package, tests, app, scripts and notebooks.
* **Reproducibility.** Two full re-runs gave identical results, as described in section 5.2.

Testing and review caught real defects:
* the DR-learner was not reproducible until its internal folds were seeded
* LightGBM rejected feature names containing special characters
* a zero-variance group crashed the confidence-interval code
* the app's send-cost box rounded ₹0.25 to $0.003
* the target list was saved with rounded predictions, so re-pricing it in the app shifted a
  handful of borderline customers to a different campaign

Each has been fixed.

## 8. Discussion

**Why uplift modelling did not beat the response model on purchases.** Three reasons, in order
of importance:
1. **Too few events.** The training data has about 400 buyers spread over three arms. The
   effect being estimated is a *difference* of two small rates, so its noise is roughly
   √2 times that of either rate.
2. **Little heterogeneity in the stronger campaign.** The Men's email works for almost
   everyone, so there is little to rank. The segment analysis (section 3.3) showed this
   before any model was fitted.
3. **Uplift correlates with baseline propensity.** Customers likely to buy also tend to have a
   larger absolute uplift, so the response ranking captures much of the available signal.

**What worked.** Visits give a usable targeting signal for the Women's email. The evaluation
framework (paired bootstrap, honest test set, pre-declared changes) prevented over-claiming in
both directions. The profit model surfaced the coupon as the dominant lever, which no accuracy
metric would have shown.

**Business answer.** Remove or cap the coupon, send the Men's email broadly, keep a random 10%
hold-out in every campaign, and re-test targeting with a split design (half targeted by uplift,
half emailed in full). This is a valid outcome under the proposal's risk register: "if uplift
models do not beat the baselines, the vendor must show that honestly and explain why."

## 9. Limitations and future work

* **Old, foreign data.** The data is from 2008 and from a US retailer. The method transfers; the
  numbers need re-estimating on the client's own campaigns.
* **Test set used twice.** It was used for v1 and v2. A fresh campaign with a hold-out is the
  clean check.
* **Estimated economics.** Margin, coupon and send cost are agreed estimates, and the average
  order value is assumed to be the same for extra purchases.
* **One email, two weeks.** Long-term effects, unsubscribes and interactions between campaigns
  are not modelled.
* **Future work:**
  * pool several campaigns to raise the number of buyers
  * model visits as an intermediate outcome
  * try cost-sensitive or policy-learning objectives (for example direct policy optimisation
    on profit)
  * use uplift targeting for channels with a real contact cost (SMS, direct mail, calls)

## 10. Conclusion

The project delivers a complete, tested and reproducible uplift-targeting system: validated data,
a balanced-experiment readout, nine scoring methods under one interface, rigorous held-out
evaluation with bootstrap intervals, a profit-based two-campaign policy, explanations, an app, a
target list and a scalability check. Its main finding is a negative one, reported honestly: on
this data, purchase-level uplift targeting is not reliably better than simple alternatives, and
the coupon matters far more than the ranking. The tools are ready to answer the question again
on richer data.

## Appendix A. Requirements traceability

<div class="left tight" markdown="1">

| ID | Requirement | Where | Status |
| --- | --- | --- | --- |
| FR-01 | Load and validate data | `data.py`, notebook 01 | Done |
| FR-02 | EDA by arm and segment | notebook 01 | Done |
| FR-03 | Randomisation check | `experiment.balance_table`, notebook 01 | Done |
| FR-04 | ATE with 95% CIs | `experiment.ate_table`, notebook 02 | Done |
| FR-05 | Random and response baselines | `models.py`, notebook 02 | Done |
| FR-06 | S, T, class transformation, uplift RF | `models.py`, notebook 03 | Done |
| FR-07 | X- or DR-learner | both, plus an ensemble | Done |
| FR-08 | Two-treatment profit policy | `policy.recommend` | Done |
| FR-09 | Qini, AUUC, uplift@k, deciles | `evaluation.py`, notebook 03 | Done |
| FR-10 | Profit simulator | `simulator.py`, app page 3 | Done |
| FR-11 | SHAP and profiles | `explain.py`, notebook 04 | Done |
| FR-12 | Four-page Streamlit app | `app.py`, `app_pages/` | Done |
| FR-13 | Target-list CSV | `artifacts/target_list.csv`, app export | Done |
| FR-14 | Criteo 10% check | `criteo.py`, `run_criteo.py` | Done |
| FR-15 | Spend uplift | regression learners, all reports | Done |

</div>

Deliverables: notebooks 01–04 (D1–D3), app and simulator (D4), target list (D5), business report
(D6), README and tests (D7). The walkthrough video (D7) and handover call (D8) were dropped by the
client.

## Appendix B. How to reproduce

```
git clone https://github.com/adithyag11/uplift-targeting.git && cd uplift-targeting
make install     # virtual environment with pinned packages
make all         # data, v2 and v1 results, Criteo, notebooks, both reports
make test        # tests and coverage
make app         # Streamlit app at http://localhost:8501
```

## References

* Hillstrom, K. (2008). *MineThatData E-Mail Analytics and Data Mining Challenge.*
* Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). *A Large Scale Benchmark for Uplift
  Modeling.* AdKDD.
* Künzel, S., Sekhon, J., Bickel, P., Yu, B. (2019). Metalearners for estimating heterogeneous
  treatment effects using machine learning. *PNAS* 116(10).
* Kennedy, E. (2023). Towards optimal doubly robust estimation of heterogeneous causal effects.
  *Electronic Journal of Statistics* 17(2).
* Radcliffe, N. (2007). Using control groups to target on predicted lift. *Direct Marketing
  Analytics Journal.*
* Libraries: scikit-uplift, CausalML, LightGBM, scikit-learn, SHAP, Plotly, Streamlit.
