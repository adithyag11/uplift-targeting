"""Build the reports: figures, HTML and PDF from their Markdown sources.

    python scripts/build_report.py                  # business report (D6): docs/report/
    python scripts/build_report.py --project        # project report: docs/project_report/
    python scripts/build_report.py --both --no-pdf  # both, HTML only

The .md files are the editable sources. Their numbers come from artifacts/ (run_pipeline.py):
the project report's results tables are generated here from artifacts/ through
`{{table:name}}` placeholders, and tests/test_report.py checks the figures quoted in the text.
The PDF is printed by a local Chrome or Chromium in headless mode.

    python scripts/build_report.py --screenshots http://localhost:8501
re-captures the app screenshots used by the project report (the app must be running).
"""

from __future__ import annotations

import argparse
import json
import re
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
@page { size: A4; margin: 18mm 18mm 20mm 18mm;
        @bottom-right { content: counter(page); font-size: 8.5pt; color: #8a8a8a; } }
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


TITLES = {
    "business": "Who should get the email? Uplift targeting report",
    "project": "Uplift-based campaign targeting: project report",
}
PROJECT = ROOT / "docs" / "project_report"
PFIGS = PROJECT / "figures"
PROJECT_CSS = """
.cover { height: 245mm; display: flex; flex-direction: column; justify-content: center; }
.cover h1 { font-size: 26pt; border: none; }
.cover .meta { color: #666; margin-top: 6mm; line-height: 1.7; }
.toc ul { list-style: none; padding-left: 0; }
.toc ul ul { padding-left: 6mm; }
.toc li { margin: 0 0 1mm 0; }
.toc a { color: #191919; text-decoration: none; }
table.tight td, table.tight th { padding: 0.8mm 1.5mm; }
.flow { display: flex; flex-wrap: wrap; gap: 2mm; align-items: center; margin: 3mm 0; font-size: 8.6pt; }
.flow div { border: 1px solid #bdbdbd; border-radius: 2mm; padding: 1.5mm 2.5mm; background: #fafafa; }
.flow span { color: #8a8a8a; }
.shot img { border: 1px solid #e6e6e6; }
.two { display: flex; gap: 4mm; } .two figure { flex: 1; }
pre { background: #f6f6f6; padding: 2mm 3mm; font-size: 8.6pt; white-space: pre-wrap; }
pre code { background: none; padding: 0; }
"""

MINUS = "−"


def _n(x: float, d: int = 3) -> str:
    s = f"{abs(x):.{d}f}"
    return (MINUS + s) if round(x, d) < 0 else s


def _ci(est: float, lo: float, hi: float, d: int = 3) -> str:
    return f"{_n(est, d)} [{_n(lo, d)}, {_n(hi, d)}]"


def _usd(x: float) -> str:
    return (MINUS if round(x) < 0 else "") + f"${abs(x):,.0f}"


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def _label(m: str) -> str:
    from uplift_targeting.models import MODEL_LABELS

    return MODEL_LABELS.get(m, m)


MODEL_ORDER = [
    "random",
    "response",
    "s_learner",
    "t_learner",
    "class_transformation",
    "uplift_rf",
    "x_learner",
    "dr_learner",
    "ensemble",
]


def t_ate() -> str:
    a = pd.read_csv(config.TABLES_DIR / "ate.csv")
    rows = []
    for r in a.itertuples():
        pct = r.outcome != "spend"
        sc, d = (100, 2) if pct else (1, 2)
        unit = " pts" if pct else ""
        fmt = (lambda v: f"{v * 100:.2f}%") if pct else (lambda v: f"${v:.2f}")
        rows.append(
            {
                "Outcome": r.outcome,
                "Comparison": r.comparison,
                "Treated": fmt(r.mean_treated),
                "Control": fmt(r.mean_control),
                "Effect [95% CI]": _ci(r.ate * sc, r.ci_low * sc, r.ci_high * sc, d) + unit,
                "p-value": f"{r.p_value:.1e}",
            }
        )
    return _md_table(pd.DataFrame(rows))


def t_cv(outcome: str = "conversion") -> str:
    cv = pd.read_csv(config.TABLES_DIR / "cv_results.csv")
    cv = cv[cv.outcome == outcome]
    best = json.loads((config.ARTIFACTS / "summary.json").read_text())[f"best_model_{outcome}"]
    rows = []
    for m in [m for m in MODEL_ORDER if m in set(cv.model)]:
        row = {"Model": _label(m)}
        for c, lab in [("mens", "Men's"), ("womens", "Women's")]:
            r = cv[(cv.model == m) & (cv.campaign == c)].iloc[0]
            cell = f"{_n(r.cv_qini)} ± {r.cv_qini_sd:.3f}"
            row[f"{lab}: CV Qini (mean ± sd)"] = f"**{cell}**" if best.get(c) == m else cell
        rows.append(row)
    return _md_table(pd.DataFrame(rows))


def t_test(outcome: str) -> str:
    m = pd.read_csv(config.TABLES_DIR / "test_metrics.csv")
    m = m[m.outcome == outcome]
    best = json.loads((config.ARTIFACTS / "summary.json").read_text())[f"best_model_{outcome}"]
    rows = []
    for mod in [x for x in MODEL_ORDER if x in set(m.model)]:
        row = {"Model": _label(mod)}
        for c, lab in [("mens", "Men's"), ("womens", "Women's")]:
            q = m[(m.model == mod) & (m.campaign == c) & (m.metric == "qini_coef")].iloc[0]
            a = m[(m.model == mod) & (m.campaign == c) & (m.metric == "auuc")].iloc[0]
            cell = _ci(q.estimate, q.ci_low, q.ci_high)
            row[f"{lab}: Qini [95% CI]"] = f"**{cell}**" if best.get(c) == mod else cell
            row[f"{lab}: AUUC"] = _n(a.estimate, 4)
        rows.append(row)
    return _md_table(pd.DataFrame(rows))


def t_upliftk() -> str:
    m = pd.read_csv(config.TABLES_DIR / "test_metrics.csv")
    best = json.loads((config.ARTIFACTS / "summary.json").read_text())["best_model_conversion"]
    rows = []
    for c, lab in [("mens", "Men's"), ("womens", "Women's")]:
        for mod in ["random", "response", best[c]]:
            sub = m[(m.outcome == "conversion") & (m.campaign == c) & (m.model == mod)]
            row = {"Campaign": lab, "Model": _label(mod) + (" (chosen)" if mod == best[c] else "")}
            for k in ("10%", "20%", "30%"):
                r = sub[sub.metric == f"uplift@{k}"].iloc[0]
                row[f"uplift@{k} (pts)"] = _ci(r.estimate * 100, r.ci_low * 100, r.ci_high * 100, 2)
            rows.append(row)
    return _md_table(pd.DataFrame(rows))


def t_paired() -> str:
    p = pd.read_csv(config.TABLES_DIR / "paired_differences.csv")
    rows = [
        {
            "Outcome": r.outcome,
            "Campaign": "Men's" if r.campaign == "mens" else "Women's",
            "Chosen model": _label(r.best),
            "vs": _label(r.vs),
            "Qini difference [95% CI]": _ci(r.diff_mean, r.ci_low, r.ci_high),
            "Chosen better in": f"{r.p_best_better:.0%}",
        }
        for r in p.itertuples()
    ]
    return _md_table(pd.DataFrame(rows))


def t_strategies() -> str:
    s = json.loads((config.ARTIFACTS / "summary.json").read_text())
    ci = s["profit_ci"]
    keys = {
        "Email by uplift": "Email by uplift",
        "Email likely buyers": "Email likely buyers",
        "Email everyone (random order)": "Email everyone",
    }
    rows = []
    for name, h in s["headline"].items():
        c = ci.get(keys.get(name, ""), None)
        rows.append(
            {
                "Strategy": name,
                "Share": f"{h['share']:.0%}",
                "Extra purchases": f"{h['incr_conversions']:,.0f}",
                "Extra revenue": _usd(h["incr_revenue"]),
                "Coupon cost": _usd(h["discount_cost"]),
                "Send cost": _usd(h["send_cost"]),
                "Extra profit": _usd(h["incr_profit"]),
                "95% CI": f"{_usd(c['ci_low'])} to {_usd(c['ci_high'])}" if c else "n/a",
            }
        )
    return _md_table(pd.DataFrame(rows))


def t_sensitivity() -> str:
    s = pd.read_csv(config.TABLES_DIR / "sensitivity.csv")
    rows = [
        {
            "Coupon": f"{r.discount:.0%}",
            "Margin": f"{r.margin:.0%}",
            "Uplift: share / profit": f"{r.uplift_share:.0%} / {_usd(r.uplift_profit)}",
            "Likely buyers: share / profit": f"{r.response_share:.0%} / {_usd(r.response_profit)}",
            "Everyone": _usd(r.everyone_profit),
        }
        for r in s.itertuples()
    ]
    return _md_table(pd.DataFrame(rows))


def t_criteo() -> str:
    c = pd.read_csv(config.CRITEO_DIR / "criteo_results.csv")
    rows = [
        {
            "Outcome": r.outcome,
            "Model": r.label,
            "Qini [95% CI]": _ci(r.qini_coef, r.qini_ci_low, r.qini_ci_high),
            "AUUC [95% CI]": _ci(r.auuc, r.auuc_ci_low, r.auuc_ci_high, 4),
            "Fit time": f"{r.train_seconds:.1f} s",
        }
        for r in c.itertuples()
    ]
    return _md_table(pd.DataFrame(rows))


TABLES = {
    "ate": t_ate,
    "cv_conversion": t_cv,
    "test_conversion": lambda: t_test("conversion"),
    "test_visit": lambda: t_test("visit"),
    "test_spend": lambda: t_test("spend"),
    "upliftk": t_upliftk,
    "paired": t_paired,
    "strategies": t_strategies,
    "sensitivity": t_sensitivity,
    "criteo": t_criteo,
}

PROJECT_FIGURES = {
    "ate_conversion.png": config.FIGURES_DIR,
    "qini_conversion_mens.png": config.FIGURES_DIR,
    "qini_conversion_womens.png": config.FIGURES_DIR,
    "qini_visit_womens.png": config.FIGURES_DIR,
    "deciles_conversion_mens.png": config.FIGURES_DIR,
    "deciles_conversion_womens.png": config.FIGURES_DIR,
    "profit_curves.png": config.FIGURES_DIR,
    "shap_mens.png": config.FIGURES_DIR,
    "shap_womens.png": config.FIGURES_DIR,
    "criteo_qini_visit.png": config.CRITEO_DIR,
    "coupon_profit.png": FIGS,
}


def build_project_figures() -> None:
    PFIGS.mkdir(parents=True, exist_ok=True)
    for name, src in PROJECT_FIGURES.items():
        shutil.copyfile(src / name, PFIGS / name)


def fill_tables(md_text: str) -> str:
    def sub(m: re.Match) -> str:
        name = m.group(1)
        if name not in TABLES:
            raise KeyError(f"unknown table placeholder: {name}")
        return TABLES[name]()

    return re.sub(r"\{\{table:([a-z_]+)\}\}", sub, md_text)


def build_html(src: Path, out: Path, title: str, extra_css: str = "", tables: bool = False) -> Path:
    md_text = src.read_text()
    if tables:
        md_text = fill_tables(md_text)
    body = markdown.markdown(
        md_text,
        extensions=["tables", "md_in_html", "attr_list", "toc", "fenced_code"],
        extension_configs={"toc": {"toc_depth": "2-3"}},
    )
    html = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{title}</title>"
        f"<style>{CSS}{extra_css}</style></head><body>{body}</body></html>"
    )
    out.write_text(html)
    return out


def find_chrome() -> str | None:
    for c in CHROME_CANDIDATES:
        if Path(c).exists() or shutil.which(c):
            return c
    return None


def _chrome() -> str:
    chrome = find_chrome()
    if chrome is None:
        raise SystemExit("No Chrome/Chromium found: open the .html in a browser and print to PDF.")
    return chrome


def build_pdf(html: Path) -> Path:
    out = html.with_suffix(".pdf")
    subprocess.run(
        [
            _chrome(),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--generate-pdf-document-outline",
            f"--print-to-pdf={out}",
            html.resolve().as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    return out


_READY_JS = """(() => {
  const skel = document.querySelectorAll('[data-testid="stSkeleton"]').length;
  const text = document.querySelectorAll('[data-testid="stMarkdown"]').length;
  const running = document.querySelectorAll('[data-testid="stStatusWidget"]').length;
  const charts = document.querySelectorAll('.js-plotly-plot').length;
  const drawn = document.querySelectorAll('.js-plotly-plot .main-svg').length;
  return skel === 0 && text > 0 && running === 0 && drawn >= charts;
})()"""


async def _shoot(url: str, out: Path, width: int, height: int, timeout: float) -> None:
    import asyncio
    import base64
    import time

    from choreographer import Browser

    async with Browser(path=_chrome(), headless=True) as browser:
        tab = browser.get_tab()
        await tab.send_command(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False},
        )
        await tab.send_command("Page.navigate", {"url": url})
        start, ready_since = time.monotonic(), None
        # Streamlit draws over a websocket after the HTML loads: wait in real time until the
        # page has finished running and every chart is drawn, and has stayed so for 1.5 s.
        while time.monotonic() - start < timeout:
            r = await tab.send_command("Runtime.evaluate", {"expression": _READY_JS})
            ready = r.get("result", {}).get("result", {}).get("value") is True
            ready_since = (ready_since or time.monotonic()) if ready else None
            if ready_since and time.monotonic() - ready_since > 1.5:
                break
            await asyncio.sleep(0.5)
        else:
            raise SystemExit(f"{url}: page did not finish rendering in {timeout:.0f} s")
        shot = await tab.send_command("Page.captureScreenshot", {"format": "png"})
        out.write_bytes(base64.b64decode(shot["result"]["data"]))


def screenshots(base_url: str, width: int = 1400, height: int = 1700) -> None:
    """Capture the four app pages (the app must be running at base_url)."""
    import asyncio

    PFIGS.mkdir(parents=True, exist_ok=True)
    # (name, url path, height): the simulator stops above its export section
    pages = [
        ("overview", "", height),
        ("models", "models", height),
        ("simulator", "simulator", 1580),
        ("lookup", "lookup", height),
    ]
    for name, path, h in pages:
        out = PFIGS / f"app_{name}.png"
        asyncio.run(_shoot(f"{base_url.rstrip('/')}/{path}", out, width, h, timeout=90))
        print(f"wrote {out.relative_to(ROOT)}")


def _pages(pdf: Path) -> int:
    from pypdf import PdfReader

    return len(PdfReader(pdf).pages)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--project", action="store_true", help="the project report only")
    which.add_argument("--both", action="store_true", help="both reports")
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--screenshots", metavar="URL", help="re-capture the app screenshots")
    args = ap.parse_args()
    if args.screenshots:
        screenshots(args.screenshots)
        return
    jobs = []
    if not args.project:
        build_figures()
        jobs.append((REPORT / "report.md", REPORT / "report.html", TITLES["business"], "", False))
    if args.project or args.both:
        build_figures()  # the project report reuses the coupon figure
        build_project_figures()
        jobs.append(
            (
                PROJECT / "project_report.md",
                PROJECT / "project_report.html",
                TITLES["project"],
                PROJECT_CSS,
                True,
            )
        )
    for src, out, title, css, tables in jobs:
        html = build_html(src, out, title, css, tables)
        print(f"wrote {html.relative_to(ROOT)}")
        if not args.no_pdf:
            pdf = build_pdf(html)
            print(f"wrote {pdf.relative_to(ROOT)} ({_pages(pdf)} pages)")


if __name__ == "__main__":
    main()
