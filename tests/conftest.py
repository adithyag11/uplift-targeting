import numpy as np
import pandas as pd
import pytest

from uplift_targeting import config


def make_raw(n: int = 3000, seed: int = 0, effect: float = 0.05) -> pd.DataFrame:
    """Synthetic data in the raw Hillstrom schema. Customers with mens=1 respond to the Men's
    email, so uplift models have a real signal to find."""
    rng = np.random.default_rng(seed)
    segs = [
        "1) $0 - $100",
        "2) $100 - $200",
        "3) $200 - $350",
        "4) $350 - $500",
        "5) $500 - $750",
        "6) $750 - $1,000",
        "7) $1,000 +",
    ]
    history = rng.gamma(2, 120, n).round(2)
    bins = np.digitize(history, [100, 200, 350, 500, 750, 1000])
    mens = rng.integers(0, 2, n)
    seg = rng.choice(config.ARMS, n)
    base = 0.02 + 0.00002 * history
    p = base + effect * ((seg == config.MENS) & (mens == 1)) + 0.5 * effect * (seg == config.WOMENS)
    conversion = (rng.random(n) < p).astype(int)
    visit = np.maximum(conversion, (rng.random(n) < 0.1).astype(int))
    spend = np.where(conversion == 1, rng.gamma(2, 50, n).round(2), 0.0)
    return pd.DataFrame(
        {
            "recency": rng.integers(1, 13, n),
            "history_segment": np.array(segs)[bins],
            "history": history,
            "mens": mens,
            "womens": rng.integers(0, 2, n),
            "zip_code": rng.choice(["Urban", "Surburban", "Rural"], n),
            "newbie": rng.integers(0, 2, n),
            "channel": rng.choice(["Phone", "Web", "Multichannel"], n),
            "segment": seg,
            "visit": visit,
            "conversion": conversion,
            "spend": spend,
        }
    )


@pytest.fixture
def raw():
    return make_raw()
