"""Build the business report (D6): figures, HTML and PDF from docs/report/report.md.

    python scripts/build_report.py            # figures + HTML + PDF
    python scripts/build_report.py --no-pdf   # figures + HTML only

report.md is the editable source. Its numbers come from artifacts/ (run_pipeline.py), and
tests/test_report.py checks that they still match. The PDF is printed by a local Chrome or
Chromium in headless mode.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import markdown
import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uplift_targeting import config, plots  # noqa: E402

REPORT = ROOT / "docs" / "report"
FIGS = REPORT / "figures"
CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
    "chromium-browser",
]


def qini_womens_figure() -> go.Figure:
    """Women's email, purchases: the v2 and v1 choices against the response model."""
    v2 = joblib.load(config.ARTIFACTS / "qini_curves.joblib")["conversion|womens"]
    v1 = joblib.load(config.ARTIFACTS / "v1" / "qini_curves.joblib")["conversion|womens"]
    lines = [
        ("Chosen model, v2 (ensemble)", v2["ensemble"], plots.SERIES[0], "solid"),
        ("Chosen model, v1 (T-learner)", v1["t_learner"], plots.SERIES[2], "solid"),
        ("Response model (likely buyers)", v2["response"], plots.SERIES[1], "solid"),
    ]
    fig = go.Figure()
    end = None
    for name, (x, v), color, dash in lines:
        x, v = np.asarray(x, dtype=float), np.asarray(v, dtype=float)
        xs, vs = plots._downsample(x / x[-1], v)
        fig.add_trace(
            go.Scatter(
                x=xs * 100,
                y=vs,
                mode="lines",
                name=name,
                line=dict(color=color, width=2, dash=dash),
            )
        )
        end = v[-1]
    fig.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[0, end],
            mode="lines",
            name="Random order",
            line=dict(color=plots.NEUTRAL, width=1.5, dash="dot"),
        )
    )
    fig.update_xaxes(title="Customers emailed, highest score first (%)", ticksuffix="%")
    fig.update_yaxes(title="Extra purchases (test set)")
    return plots.style(fig, None, 380)


def coupon_figure() -> go.Figure:
    """Profit by coupon size at 30% margin; the share emailed is re-chosen on training data."""
    s = pd.read_csv(config.TABLES_DIR / "sensitivity.csv")
    s = s[s.margin.round(2) == config.DEFAULT_MARGIN].sort_values("discount")
    x = s.discount * 100
    fig = go.Figure()
    for col, name, color, dash in [
        ("everyone_profit", "Email everyone", plots.NEUTRAL, "dash"),
        ("response_profit", "Email likely buyers", plots.SERIES[1], "solid"),
        ("uplift_profit", "Email by uplift (v2)", plots.SERIES[0], "solid"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=s[col],
                mode="lines+markers",
                name=name,
                line=dict(color=color, width=2, dash=dash),
                marker=dict(size=8, line=dict(color="white", width=2)),
            )
        )
    fig.add_vline(x=config.DEFAULT_DISCOUNT * 100, line=dict(color="#bdbdbd", width=1, dash="dot"))
    fig.add_annotation(
        x=config.DEFAULT_DISCOUNT * 100,
        y=1,
        yref="paper",
        text="planned 15% coupon",
        showarrow=False,
        xanchor="left",
        xshift=4,
        font=dict(color=plots.TEXT_2, size=12),
    )
    fig.update_xaxes(
        title="Coupon in the email (% of order value)", ticksuffix="%", dtick=5, zeroline=False
    )
    fig.update_yaxes(title="Extra profit per 64,000 customers ($)", tickformat=",.0f")
    return plots.style(fig, None, 360)


def build_figures() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    plots.save(qini_womens_figure(), FIGS / "qini_womens.png", width=900)
    plots.save(coupon_figure(), FIGS / "coupon_profit.png", width=900)
    shutil.copyfile(config.FIGURES_DIR / "ate_conversion.png", FIGS / "ate_conversion.png")


CSS = """
@page { size: A4; margin: 18mm 18mm 20mm 18mm; }
html { font-family: Inter, -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 10.2pt;
       color: #191919; line-height: 1.45; }
body { margin: 0; }
h1 { font-size: 21pt; margin: 0 0 2mm 0; line-height: 1.15; }
h2 { font-size: 13.5pt; margin: 7mm 0 2mm 0; padding-top: 1mm; border-top: 1px solid #e6e6e6; }
h3 { font-size: 11pt; margin: 4mm 0 1mm 0; }
h2, h3 { break-after: avoid; }
.pagebreak + h2 { border-top: none; margin-top: 0; }
p, li { margin: 0 0 2mm 0; }
ul, ol { padding-left: 5mm; margin: 0 0 2mm 0; }
.subtitle { color: #666; margin-bottom: 5mm; }
.box { background: #f4f7fb; border-left: 3px solid #257de0; padding: 3mm 4mm; margin: 3mm 0 4mm 0; }
.box p:last-child, .box ul:last-child { margin-bottom: 0; }
table { border-collapse: collapse; width: 100%; margin: 2mm 0 3mm 0; font-size: 9.2pt;
        break-inside: avoid; }
th, td { text-align: left; padding: 1.2mm 2mm; border-bottom: 1px solid #e6e6e6; vertical-align: top; }
th { color: #666; font-weight: 600; border-bottom: 1px solid #bdbdbd; }
td:not(:first-child), th:not(:first-child) { text-align: right; }
.left td, .left th { text-align: left !important; }
figure { margin: 2mm 0 3mm 0; break-inside: avoid; }
figure img { width: 100%; }
figcaption { color: #666; font-size: 8.8pt; margin-top: 1mm; }
.pagebreak { break-before: page; }
.small { font-size: 8.8pt; color: #666; }
code { font-size: 8.8pt; background: #f2f2f2; padding: 0 1mm; border-radius: 2px; }
"""


def build_html() -> Path:
    md_text = (REPORT / "report.md").read_text()
    body = markdown.markdown(md_text, extensions=["tables", "md_in_html", "attr_list"])
    html = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>Who should get the email? Uplift targeting report</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )
    out = REPORT / "report.html"
    out.write_text(html)
    return out


def find_chrome() -> str | None:
    for c in CHROME_CANDIDATES:
        if Path(c).exists() or shutil.which(c):
            return c
    return None


def build_pdf(html: Path) -> Path:
    chrome = find_chrome()
    if chrome is None:
        raise SystemExit(
            "No Chrome/Chromium found: open report.html in a browser and print to PDF."
        )
    out = REPORT / "report.pdf"
    subprocess.run(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--generate-pdf-document-outline",
            f"--print-to-pdf={out}",
            html.resolve().as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    build_figures()
    html = build_html()
    print(f"wrote {html.relative_to(ROOT)}")
    if not args.no_pdf:
        pdf = build_pdf(html)
        from pypdf import PdfReader

        print(f"wrote {pdf.relative_to(ROOT)} ({len(PdfReader(pdf).pages)} pages)")


if __name__ == "__main__":
    main()
