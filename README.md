# Uplift-based campaign targeting

Which customers buy **because of** a marketing email, and who should get one?
This project answers that with uplift models on Kevin Hillstrom's MineThatData email experiment
(64,000 customers, randomly split into Men's email / Women's email / no email), turns the
predictions into a profit-maximising targeting policy, and packages it in a Streamlit app a
marketing manager can use without touching code.

> A response model asks "who will buy if emailed?" and ranks *sure things* at the top.
> An uplift model asks "how much does the email *change* the chance this person buys?", which
> is what decides whether the email is worth sending.

<!-- RESULTS -->

## Setup

Requires Python 3.11+ (tested on 3.13, macOS Apple Silicon, 8–16 GB RAM, no GPU).

```bash
git clone <repo> && cd uplift-targeting
make install          # creates .venv, installs pinned requirements and the package
make all              # downloads data, rebuilds every result (~7 min), Criteo check (~3 min), notebooks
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
make test     # 80 unit + integration tests, coverage report (97% of src/)
make lint     # ruff + black
```

The tests cover the data validation, every metric (checked against `sklift.metrics` to 1e-10),
the bootstrap, the profit simulator and policy, model reproducibility, and an end-to-end run of
the pipeline and the Criteo check on synthetic data.

## Project structure

```
src/uplift_targeting/
  config.py        paths, seed, column names, default cost and margin
  data.py          download, schema/type/null/value validation, cleaning          (FR-01)
  features.py      fixed one-hot encoding, the 70/30 split, per-campaign subsets
  experiment.py    balance checks (SMD, ANOVA, chi-square) and ATE with 95% CIs     (FR-03, FR-04)
  models.py        random, response, S/T-learner, class transformation, uplift RF,
                   X-learner, DR-learner behind one fit/predict interface          (FR-05–07, FR-15)
  tuning.py        grid search with 5-fold CV on the training set only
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
artifacts/         tables/ (CSV), figures/ (PNG), summary.json, target_list.csv,
                   criteo/; models/ is rebuilt by the pipeline and not committed
```

## Method

1. **Prepare.** One-hot encode `zip_code`, `channel` and `history_segment` with fixed levels;
   keep the numeric columns. Split 70/30, stratified on arm × conversion (seed 42).
2. **Check the experiment.** Standardised mean differences and ANOVA/chi-square tests across
   the three arms; average effect of each campaign with Welch 95% intervals.
3. **Model.** Each campaign is modelled against the no-email group separately. Every model is
   tuned by 5-fold cross-validated Qini coefficient **on the training set only**. The model
   family used downstream is the one with the best mean CV Qini across both campaigns.
4. **Evaluate.** On the test set (touched once): Qini curves, Qini coefficient and AUUC
   (scikit-uplift definitions: 0 = random, 1 = perfect), uplift@10/20/30% and deciles, all
   with 300 stratified bootstrap resamples. Paired bootstraps compare models.
5. **Decide.** Each customer's best campaign is the one with higher predicted uplift, and the
   expected profit is
   `uplift × average order value × margin − cost per email`.
   The contact share is chosen on **out-of-fold predictions for the training customers**, then
   checked on test. Realised test profit uses observed outcomes: within the targeted group,
   emailed customers are compared with no-email customers.
6. **Explain and package.** SHAP on a surrogate model of predicted uplift, customer profiles,
   the app and the target list (scored by the final models refitted on all 64,000 customers).

**Where the split happens:** `features.split()` is called once, in `pipeline.run()`. The ids are
saved to `artifacts/tables/split.csv`, and a test checks that the test predictions cover exactly
those ids.

## Limitations

* Purchases are rare (about 1%), so per-customer uplift estimates are noisy and model rankings
  have wide intervals. Visits (about 15%) give a steadier signal.
* The data is from 2008 and from a US retailer. The method carries over to other settings; the
  numbers do not.
* Cost per email and margin are placeholders. The app and the sensitivity table show how the
  answer changes with them.
* The policy assumes one email per customer and no interaction with other campaigns.

## Data and credits

* Hillstrom, K. (2008). *MineThatData E-Mail Analytics and Data Mining Challenge.*
* Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). *A Large Scale Benchmark for
  Uplift Modeling.* AdKDD. Criteo 10% sample via the scikit-uplift mirror.
* Libraries: scikit-uplift, CausalML, LightGBM, scikit-learn, SHAP, Plotly, Streamlit.
