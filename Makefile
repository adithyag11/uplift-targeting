PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: install data pipeline criteo notebooks all test lint format app clean

install:  ## create the virtualenv and install pinned dependencies
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e . --no-deps

data:  ## download the Hillstrom CSV (and validate it)
	$(PY) -c "from uplift_targeting.data import load_hillstrom; df = load_hillstrom(); print(f'OK: {len(df):,} rows')"

pipeline: data  ## rebuild every Hillstrom result, chart, model and the target list (~10 min)
	$(PY) run_pipeline.py

criteo:  ## Criteo 10% scalability check (downloads ~32 MB; run after pipeline)
	$(PY) run_criteo.py

notebooks:  ## re-execute the notebooks in place
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

all: pipeline criteo notebooks  ## everything

test:  ## unit tests with coverage
	$(PY) -m pytest --cov --cov-report=term-missing

lint:
	$(PY) -m ruff check src tests app_pages app.py run_pipeline.py run_criteo.py
	$(PY) -m black --check src tests app_pages app.py run_pipeline.py run_criteo.py

format:
	$(PY) -m ruff check --fix src tests app_pages app.py run_pipeline.py run_criteo.py
	$(PY) -m black src tests app_pages app.py run_pipeline.py run_criteo.py

app:  ## launch the Streamlit app
	$(PY) -m streamlit run app.py

clean:
	rm -rf artifacts/models artifacts/*.parquet artifacts/*.joblib .pytest_cache .ruff_cache .coverage
