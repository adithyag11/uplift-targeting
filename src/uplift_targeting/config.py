"""Project-wide constants: paths, seeds, column names and default business inputs."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
HILLSTROM_CSV = DATA_RAW / "hillstrom.csv"
HILLSTROM_URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
CRITEO_CSV = DATA_RAW / "criteo" / "criteo10.csv.gz"
CRITEO_URL = (
    "https://github.com/maks-sh/scikit-uplift-data/releases/download/criteo-v1/criteo10.csv.gz"
)

ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
FIGURES_DIR = ARTIFACTS / "figures"
TABLES_DIR = ARTIFACTS / "tables"
CRITEO_DIR = ARTIFACTS / "criteo"

SEED = 42
TEST_SIZE = 0.30
CV_FOLDS = 5
CV_REPEATS_CONVERSION = 3  # v2 selection: 3 x 5-fold CV for the purchase outcome
N_BOOTSTRAP = 300


def set_artifacts_root(path: Path) -> None:
    """Point every output folder at ``path`` (used to keep v1 results in artifacts/v1)."""
    global ARTIFACTS, MODELS_DIR, FIGURES_DIR, TABLES_DIR, CRITEO_DIR
    ARTIFACTS = Path(path)
    MODELS_DIR = ARTIFACTS / "models"
    FIGURES_DIR = ARTIFACTS / "figures"
    TABLES_DIR = ARTIFACTS / "tables"
    CRITEO_DIR = ARTIFACTS / "criteo"


# Raw columns
NUMERIC_FEATURES = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL_FEATURES = ["zip_code", "channel", "history_segment"]
TREATMENT_COL = "segment"
OUTCOMES = ["visit", "conversion", "spend"]

# Treatment arms
CONTROL = "No E-Mail"
MENS = "Mens E-Mail"
WOMENS = "Womens E-Mail"
ARMS = [CONTROL, MENS, WOMENS]
CAMPAIGNS = {"mens": MENS, "womens": WOMENS}
CAMPAIGN_LABELS = {"mens": "Men's email", "womens": "Women's email", "none": "No email"}

# Default business inputs, agreed with the client as realistic for an Indian apparel retailer
# (estimates, not measured; all are inputs in the app). Money is held in USD like the data.
DEFAULT_USD_TO_INR = 84.0
DEFAULT_COST_PER_EMAIL = 0.25 / DEFAULT_USD_TO_INR  # Rs 0.25 per email sent (ESP cost)
DEFAULT_MARGIN = 0.30  # contribution margin on an extra sale, after returns/shipping/fees
DEFAULT_DISCOUNT = 0.15  # coupon in the email, paid on every emailed customer's purchase
