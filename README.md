# Email Campaign Targeting & Profit Analysis


Which customers buy **because of** a marketing email, and who should get one?
This project answers that with uplift models on Kevin Hillstrom's MineThatData email experiment
(64,000 customers, randomly split into Men's email / Women's email / no email), turns the
predictions into a profit-maximising targeting policy, and packages it in a Streamlit app a
marketing manager can use without touching code.

> A response model asks "who will buy if emailed?" and ranks *sure things* at the top.
> An uplift model asks "how much does the email *change* the chance this person buys?", which
> is what decides whether the email is worth sending.

## Results

Two reports, both rebuilt from the results with `make report`:

* **Project report:** [docs/project_report/project_report.pdf](docs/project_report/project_report.pdf).
  The full write-up: data, method, implementation, results, testing and limitations
  (source [project_report.md](docs/project_report/project_report.md)).
* **Business report:** [docs/report/report.pdf](docs/report/report.pdf). Six pages for a
  marketing manager: findings and recommendation (source [report.md](docs/report/report.md)).

**Bottom line.** Both emails work on average. With the planned 15% coupon and a 30% margin,
every strategy loses money on the test set (point estimates; the intervals are wide), because
the coupon is also paid by customers who would have bought anyway. For purchases, the uplift
models did not rank customers reliably better than a plain "likely buyers" model. Drop the
coupon (or keep it at 10% or less) and email broadly. The email itself costs almost nothing.

### 1. The experiment (all 64,000 customers, Welch 95% intervals)

| Effect of the email vs no email | Visit | Purchase | Spend per customer |
| --- | --- | --- | --- |
| Men's email | +7.7 pp (7.0 – 8.3) | +0.68 pp (0.50 – 0.86), base 0.57% | +$0.77 (0.49 – 1.05) |
| Women's email | +4.5 pp (3.9 – 5.2) | +0.31 pp (0.15 – 0.47) | +$0.42 (0.17 – 0.68) |

The three groups are balanced on every pre-treatment column (largest |SMD| 0.016).

### 2. Ranking customers by uplift (test set, Qini coefficient, 95% bootstrap interval)

Purchases, about 1% of customers:

| Model | Men's email | Women's email |
| --- | --- | --- |
| v1 choice: T-learner, both campaigns | −0.040 (−0.169 – 0.068) | **0.146** (0.025 – 0.277) |
| v2 choice: T-learner (Men's) / ensemble (Women's) | −0.040 (−0.169 – 0.068) | 0.081 (−0.041 – 0.192) |
| Response model ("likely buyers") | 0.027 (−0.089 – 0.154) | 0.096 (−0.024 – 0.227) |
| Random | −0.019 | −0.031 |

* **The purchase signal is too weak to choose a model.** Every interval overlaps, and neither
  selection procedure's cross-validation ranking carried over to the test set. The pre-declared
  v2 did worse on test than v1, but the difference is within noise.
* **Visits give a stable signal for the Women's email.** The T-learner scores 0.052 (0.024 – 0.082)
  against 0.021 for the response model and beats it in 99% of paired resamples. For the Men's
  email, the response model (0.038) is as good as any uplift model.
* **No reliable "sleeping dogs".** The models flag 1.4% of test customers, almost all rural, as
  harmed by the email. In that group the observed effect is positive: +1.6 pp (−1.6 – +4.9).

### 3. Profit (test set, scaled to 64,000 customers; margin 30%, coupon 15%, ₹0.25 per email)

| Strategy | Emailed | Extra profit | 95% interval |
| --- | --- | --- | --- |
| Email by uplift, v2 | 85% | −$4,872 | −$13,038 – $1,384 |
| Email by uplift, v1 | 90% | −$3,323 | −$11,349 – $3,249 |
| Email likely buyers (response model) | 100% | −$891 | −$9,934 – $6,243 |
| Email everyone (random order) | 100% | −$2,231 | −$10,669 – $3,770 |

The share emailed was chosen on the training customers' out-of-fold predictions, then measured
on test. The coupon costs more than the margin on the extra sales the email brings. The
sensitivity table (`artifacts/tables/sensitivity.csv`, and the *Targeting simulator* page in the
app) shows the change. Without a coupon, every strategy makes money: at 30% margin, emailing
everyone earns about $10,200 and emailing likely buyers about $12,800. At a 10% coupon every
strategy makes a small profit at 30% margin, and the response model does best ($3,700). At 20%
or more, the best choice at 30% margin is to email almost no one. Uplift targeting matters most
when each contact has a real cost. Here sending is almost free, and the coupon is the cost to
target.

The v2 target list (`artifacts/target_list.csv`, scored by the final models refitted on all
customers) recommends an email for 47,471 of 64,000 customers: 29,150 get the Men's email and
18,321 the Women's.

### 4. Criteo scalability check (10% sample, 1.4 million rows)

The two uplift models with the best Hillstrom CV scores, refitted on 978,572 training rows and
scored on 419,388 test rows. The whole check runs in about 80 seconds.

| Model | Visit Qini (95% CI) | Purchase Qini (95% CI) | Fit time |
| --- | --- | --- | --- |
| T-learner (logistic) | **0.089** (0.072 – 0.104) | 0.155 (0.074 – 0.235) | 0.6 s |
| DR-learner (LightGBM) | 0.088 (0.073 – 0.108) | 0.153 (0.079 – 0.219) | 6–8 s |
| Response model | 0.081 (0.063 – 0.099) | 0.177 (0.084 – 0.268) | 2.5 s |
| Random | −0.003 | −0.013 | |

The pipeline scales to 1.4 million rows on a laptop. The pattern matches Hillstrom: the uplift
models score slightly above the response model on visits (the intervals overlap) and below it on
rare purchases (0.3% of users).

## Setup

Requires Python 3.11+ (tested on 3.13, macOS Apple Silicon, 8–16 GB RAM, no GPU).

```bash
git clone https://github.com/adithyag11/uplift-targeting.git && cd uplift-targeting
make install          # creates .venv, installs pinned requirements and the package
make all              # data, v2 results (~11 min), v1 results (~9 min), Criteo (~1.5 min),
                      # notebooks and the business report (the PDF step needs Chrome)
make app              # opens the Streamlit app at http://localhost:8501
```

Without `make`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps
python run_pipeline.py        # Hillstrom: every table, chart, model and the target list
python run_criteo.py          # optional: Criteo 10% scalability check
streamlit run app.py
```

The Hillstrom CSV (3.8 MB) downloads automatically from minethatdata.com, with the
`sklift.datasets.fetch_hillstrom()` mirror as a fallback. To use a local copy:
`python run_pipeline.py --csv path/to/file.csv`.

`scikit-learn` is pinned below 1.8 because CausalML 0.18 still passes an argument that
scikit-learn 1.8 removed.

## Quality checks

```bash
make test     # 96 unit, integration, app and report tests, coverage report (97% of src/)
make lint     # ruff + black
```

The tests cover the data validation, every metric (checked against `sklift.metrics` to 1e-10),
the bootstrap, the profit simulator and policy, model reproducibility, and an end-to-end run of
the pipeline and the Criteo check on synthetic data. A report test recomputes every figure the
business report quotes from `artifacts/` and fails if the report no longer matches.

## Project structure

```
src/uplift_targeting/
  config.py        paths, seed, column names, default cost and margin
  data.py          download, schema/type/null/value validation, cleaning          (FR-01)
  features.py      fixed one-hot encoding, the 70/30 split, per-campaign subsets
  experiment.py    balance checks (SMD, ANOVA, chi-square) and ATE with 95% CIs     (FR-03, FR-04)
  models.py        random, response, S/T-learner, class transformation, uplift RF,
                   X-learner, DR-learner and their average (ensemble) behind one
                   fit/predict interface                                           (FR-05–07, FR-15)
  tuning.py        grid search with (repeated) stratified 5-fold CV, training set only
  evaluation.py    Qini/uplift curves, Qini coefficient, AUUC, uplift@k, deciles,
                   fast paired bootstrap                                           (FR-09)
  policy.py        two-campaign recommendation by expected profit                  (FR-08)
  simulator.py     incremental conversions / revenue / profit by contact share     (FR-10)
  explain.py       surrogate SHAP and plain-language customer profiles             (FR-11)
  plots.py         Plotly figures shared by the app, notebooks and PNGs
  pipeline.py      runs everything and writes artifacts/
  criteo.py        Criteo 10% scalability check                                    (FR-14)
app.py, app_pages/ Streamlit app: Overview, Model comparison, Targeting simulator,
                   Customer lookup                                                 (FR-12, FR-13)
notebooks/         01 data & EDA · 02 A/B readout & baselines · 03 uplift models ·
                   04 policy, simulator, explainability, Criteo
tests/             pytest suite
scripts/           build_notebooks.py generates the notebooks (`make notebooks` runs them);
                   build_report.py builds both reports' figures, tables, HTML and PDF
docs/              v2_plan.md, the model-selection change declared before it was run;
                   report/ (business report) and project_report/ (project report):
                   Markdown sources and PDFs
artifacts/         v2 results: tables/ (CSV), figures/ (PNG), summary.json, target_list.csv,
                   pipeline_log.txt, criteo/; artifacts/v1/ holds the same for v1.
                   models/ is rebuilt by the pipeline and not committed
```

## Method

1. **Prepare.** One-hot encode `zip_code`, `channel` and `history_segment` with fixed levels;
   keep the numeric columns. Split 70/30, stratified on arm × conversion (seed 42).
2. **Check the experiment.** Standardised mean differences and ANOVA/chi-square tests across
   the three arms; average effect of each campaign with Welch 95% intervals.
3. **Model.** Each campaign is modelled against the no-email group separately. Every model is
   tuned by cross-validated Qini coefficient **on the training set only**: 3 repeats × 5 folds
   for purchases, 5 folds for visits and spend. Each campaign uses the candidate with the best
   CV score, where the candidates are the six uplift models and their simple average (the
   ensemble). See *Model selection v1 and v2* below.
4. **Evaluate.** On the test set, which no tuning or selection step sees: Qini curves, Qini
   coefficient and AUUC (scikit-uplift definitions: 0 = random, 1 = perfect), uplift@10/20/30%
   and deciles, all with 300 stratified bootstrap resamples. Paired bootstraps compare models.
5. **Decide.** Each customer gets the campaign with the higher expected profit:
   `uplift × AOV × margin − discount × AOV × P(buy | emailed) − send cost`.
   The middle term (added to the proposal's formula, agreed with the client) is the coupon
   cost: a discount in the email is paid on every emailed customer's purchase, including the
   "sure things" who would have bought anyway. P(buy | emailed) comes from the response model.
   The contact share is chosen on **out-of-fold predictions for the training customers**, then
   checked on test. Realised test profit uses observed outcomes: within the targeted group,
   emailed customers are compared with no-email customers.
6. **Explain and package.** SHAP on a surrogate model of predicted uplift, customer profiles,
   the app and the target list (scored by the final models refitted on all 64,000 customers).

**Where the split happens:** `features.split()` is called once, in `pipeline.run()`. The ids are
saved to `artifacts/tables/split.csv`, and a test checks that the test predictions cover exactly
those ids.

## Economics

Defaults agreed with the client as realistic for an Indian apparel retailer (estimates, not
measurements; all three are inputs in the app):

| Input | Default | Meaning |
| --- | --- | --- |
| Margin | 30% | Contribution kept from an extra sale after returns, shipping and payment fees |
| Discount | 15% | Coupon in the email, paid on every emailed customer's purchase |
| Send cost | ₹0.25 per email | Email service cost (≈ $0.003) |

Money in the Hillstrom data is in US dollars; the app can display rupees at a rate you set
(default 84).

## Model selection v1 and v2

v1 chose one model family for both campaigns from a single 5-fold CV. On the training folds that
CV was too noisy to separate models: random targeting scored a mean CV Qini of about 0.05. After
the v1 test results, the client chose to fix the selection once, and the change was written down
and committed before it was run ([docs/v2_plan.md](docs/v2_plan.md), tag `v1-results`): repeated
CV, a choice per campaign, and an ensemble candidate. Both versions are reproducible and both
are reported:

```bash
python run_pipeline.py                                          # v2 -> artifacts/
python run_pipeline.py --selection v1 --artifacts artifacts/v1  # v1 -> artifacts/v1/
```

The test set has therefore been used twice, so the v2 numbers are slightly optimistic. The clean
way to confirm them is a fresh campaign with a random hold-out group.

## Limitations

* Purchases are rare (about 1%), so per-customer uplift estimates are noisy and model rankings
  have wide intervals. Visits (about 15%) give a steadier signal.
* The data is from 2008 and from a US retailer. The method carries over to other settings; the
  numbers do not.
* Send cost, margin and coupon are agreed estimates, not measurements. The app and the
  sensitivity table show how the answer changes with them, and the coupon matters most.
* The test set was used for both v1 and v2, so neither number is a clean out-of-sample estimate.
* The policy assumes one email per customer and no interaction with other campaigns.

## Data and credits

* Hillstrom, K. (2008). *MineThatData E-Mail Analytics and Data Mining Challenge.*
* Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). *A Large Scale Benchmark for
  Uplift Modeling.* AdKDD. Criteo 10% sample via the scikit-uplift mirror.
* Libraries: scikit-uplift, CausalML, LightGBM, scikit-learn, SHAP, Plotly, Streamlit.
