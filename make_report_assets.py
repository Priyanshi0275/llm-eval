"""
make_report_assets.py  (Part 5 helper)

Reads the results of Parts 2, 3 and 4 and produces everything the final report
needs, so every number and chart in final_report.md comes from your own data:

    results/charts/latency_ttfb.png
    results/charts/latency_full.png
    results/charts/cost_per_1000_calls.png
    results/charts/quality_scores.png
    results/cost_latency_repriced.csv

Setup:  pip install pandas matplotlib
Run:    python make_report_assets.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
RES = ROOT / "results"
CHARTS = RES / "charts"

# ---------------------------------------------------------------- SETTINGS
# USD per 1 million tokens: (input, output).
# Gemini: from the AI Studio model card. Groq: from a third-party price tracker
# (pricingsaas.com, seen Dec 2026). VERIFY the Groq numbers in your Groq console
# before you submit, then edit them here and re-run.
PRICES = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "groq-gpt-oss-120b": (0.33, 0.71),
    "groq-gpt-oss-20b": (0.17, 0.36),
    "openai-gpt-4.1": (2.00, 8.00),        # matches the cost recorded in cost_latency_avg.csv
    "cohere-command-a": (2.50, 10.00),     # matches the cost recorded in cost_latency_avg.csv
    "local-qwen2.5:3b": (0.0, 0.0),
}

# model name in the CSVs -> name shown on charts
DISPLAY = {
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
    "groq-gpt-oss-120b": "gpt-oss-120b (Groq)",
    "groq-gpt-oss-20b": "gpt-oss-20b (Groq)",
    "openai-gpt-4.1": "GPT-4.1 (OpenAI)",
    "cohere-command-a": "Command A (Cohere)",
    "local-qwen2.5:3b": "Qwen2.5 3B (local)",
}
# model name in the CSVs -> name used inside evaluations.json
EVAL_KEY = {"local-qwen2.5:3b": "local_qwen2.5-3b"}

# Business assumptions for the cost projection (change these, they are yours)
CALLS_PER_USER_PER_MONTH = 10          # 2 support chats a month x 5 bot replies
USER_SCENARIOS = [1_000, 10_000, 100_000]

# chart colours: fixed per model, from the validated categorical palette
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5bd9", "#d6336c"]
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---------------------------------------------------------------- DATA
def load():
    # Same six models and the same prompt (structured) that evaluations.json judged.
    ev = json.loads((RES / "evaluations.json").read_text(encoding="utf-8"))
    avg = pd.read_csv(RES / "cost_latency_avg.csv")
    avg = avg[(avg["strategy"] == "structured") & avg["model"].isin(DISPLAY)]

    # raw per-run rows: used for the dots on the latency charts and for exact repricing
    raw = pd.read_csv(RES / "cost_latency.csv")
    raw = raw[(raw["strategy"] == "structured") & raw["model"].isin(DISPLAY)]
    loc = pd.read_csv(RES / "local_benchmark.csv")      # local run = structured prompt
    loc["strategy"] = "structured"
    loc["run"] = loc.groupby("test_case").cumcount() + 1
    df = pd.concat([raw, loc[raw.columns]], ignore_index=True)

    price_in = df["model"].map(lambda m: PRICES[m][0])
    price_out = df["model"].map(lambda m: PRICES[m][1])
    df["cost_repriced"] = (df["tokens_in"] * price_in
                           + df["tokens_out"] * price_out) / 1_000_000

    rows = []
    for m in DISPLAY:                                   # fixed model order
        d = df[df["model"] == m]
        a = avg[avg["model"] == m]
        src = a.iloc[0] if len(a) else None             # cost_latency_avg.csv row
        rows.append({
            "model": m,
            "name": DISPLAY[m],
            "ttfb_mean": src["latency_ttfb"] if src is not None else d["latency_ttfb"].mean(),
            "ttfb_min": d["latency_ttfb"].min(),
            "ttfb_max": d["latency_ttfb"].max(),
            "full_mean": src["latency_full"] if src is not None else d["latency_full"].mean(),
            "tokens_in": src["tokens_in"] if src is not None else d["tokens_in"].mean(),
            "tokens_out": src["tokens_out"] if src is not None else d["tokens_out"].mean(),
            "cost_csv": src["cost"] if src is not None else d["cost"].mean(),
            "cost_call": d["cost_repriced"].mean(),
            "quality": ev["model_scores"][EVAL_KEY.get(m, m)]["overall"],
        })
    return df, pd.DataFrame(rows), ev


# ---------------------------------------------------------------- CHARTS
def _style(ax, title, subtitle, xlabel):
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold", pad=26)
    ax.text(0, 1.04, subtitle, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(axis="both", colors=INK2, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def hbar(stats, col, title, subtitle, xlabel, fname, fmt, dots=None, zero_note=None):
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
    n = len(stats)
    ypos = list(range(n))[::-1]                       # first model on top
    vmax = stats[col].max()
    if dots is not None:
        vmax = max(vmax, max(max(p) for p in dots.values()))
    for i, (_, r) in enumerate(stats.iterrows()):
        y = ypos[i]
        ax.barh(y, r[col], height=0.5, color=COLORS[i], zorder=2)
        right = r[col]
        if dots is not None:
            pts = dots[r["model"]]
            ax.scatter(pts, [y] * len(pts), s=26, color=INK, edgecolor="white",
                       linewidth=1.2, zorder=3)
            right = max(right, max(pts))
        label = fmt(r[col])
        if r[col] == 0 and zero_note:
            label = zero_note
        if dots is not None:
            # fixed label column, so a mean is never mistaken for a nearby dot
            ax.text(vmax * 1.06, y, "mean " + label, va="center", fontsize=9.5, color=INK)
        else:
            ax.text(right + vmax * 0.015, y, label, va="center", fontsize=9.5, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels(stats["name"], color=INK, fontsize=10)
    ax.set_xlim(0, vmax * (1.35 if dots is not None else 1.22))
    _style(ax, title, subtitle, xlabel)
    fig.tight_layout()
    fig.savefig(CHARTS / fname, facecolor="white")
    plt.close(fig)


def make_charts(df, stats):
    CHARTS.mkdir(parents=True, exist_ok=True)
    ttfb_pts = {m: list(df[df["model"] == m]["latency_ttfb"]) for m in stats["model"]}
    full_pts = {m: list(df[df["model"] == m]["latency_full"]) for m in stats["model"]}

    hbar(stats, "ttfb_mean", "Time to first token (TTFB)",
         "Bar = mean of 3 test messages, dots = each individual run. Lower is better.",
         "seconds", "latency_ttfb.png", lambda v: f"{v:.2f} s", dots=ttfb_pts)
    hbar(stats, "full_mean", "Full response latency",
         "Bar = mean of 3 test messages, dots = each individual run. Lower is better.",
         "seconds", "latency_full.png", lambda v: f"{v:.2f} s", dots=full_pts)

    cost = stats.copy()
    cost["per1000"] = cost["cost_call"] * 1000
    hbar(cost, "per1000", "Cost per 1,000 calls",
         "Computed from measured tokens x published per-token prices. Lower is better.",
         "US dollars per 1,000 calls", "cost_per_1000_calls.png",
         lambda v: f"${v:.2f}", zero_note="$0 (own hardware)")

    hbar(stats, "quality", "Judge score (overall)",
         "Mean of 5 criteria x 3 test messages, scored 0-10 by the judge model. Higher is better.",
         "score out of 10", "quality_scores.png", lambda v: f"{v:.2f}")


# ---------------------------------------------------------------- MAIN
def main():
    df, stats, ev = load()
    make_charts(df, stats)
    out = df.copy()
    out["cost_as_recorded"] = out["cost"]
    out["cost"] = out["cost_repriced"].round(8)
    out = out.drop(columns=["cost_repriced", "cost_as_recorded"])
    out.to_csv(RES / "cost_latency_repriced.csv", index=False)

    print(stats.round(5).to_string(index=False))
    print(f"\nSaved charts to {CHARTS} and results/cost_latency_repriced.csv")


if __name__ == "__main__":
    main()