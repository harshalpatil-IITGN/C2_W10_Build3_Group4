"""Draw the cost chart and the in-scope vs out-of-scope histogram from validation results.

Run:  python src/product_charts.py

Reads results/val/threshold_sweep.csv, data/splits/val.csv and the saved baseline
bundle. It never trains. Writes results/val/cost_chart.png,
results/val/oos_histogram.png and results/val/oos_histogram.json.
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VAL_RESULTS = ROOT / "results" / "val"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10,
})


def cost_chart():
    s = pd.read_csv(VAL_RESULTS / "threshold_sweep.csv")
    chosen = json.loads((VAL_RESULTS / "per_queue_thresholds.json").read_text())
    parts = [
        ("Handed to a person (Rs 12 each)", s.humans * 12, BLUE),
        ("Wrong queue (Rs 40 each)", s.mis * 40, AQUA),
        ("Missed fraud (Rs 2,000 extra each)", s.fraud_missed * 2000, ORANGE),
    ]
    parts = [(label, v / s.n * 1000, colour) for label, v, colour in parts]
    assert np.allclose(sum(v for _, v, _ in parts), s.cost), "parts do not add up to the scored cost"

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bottom = np.zeros(len(s))
    for label, values, colour in parts:
        ax.bar(s.threshold, values, width=0.036, bottom=bottom, color=colour,
               edgecolor=SURFACE, linewidth=1, label=label)
        bottom += values.to_numpy()
    ax.axhline(12000, color=INK, linewidth=1.2, linestyle="--")
    ax.text(0.975, 12300, "Bank limit: below Rs 12,000", ha="right", color=INK)
    best = s.loc[s.cost.idxmin()]
    ax.annotate(f"Cheapest single cut-off {best.threshold:.2f}: Rs {best.cost:,.0f}\n"
                f"Chosen per-queue cut-offs: Rs {chosen['cost']:,.0f}",
                xy=(best.threshold, best.cost + 200), xytext=(0.47, 8200),
                arrowprops={"arrowstyle": "-", "color": MUTED})
    ax.set_xticks(s.threshold[1::2])
    ax.set_xlabel("Single confidence cut-off applied to all queues")
    ax.set_ylabel("Cost per 1,000 messages (Rs)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Cost per 1,000 messages by cut-off, validation split", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(VAL_RESULTS / "cost_chart.png", dpi=150)
    plt.close(fig)


def oos_histogram():
    bundle = joblib.load(ROOT / "models" / "tfidf_logreg_bundle.joblib")
    val = pd.read_csv(ROOT / "data" / "splits" / "val.csv").fillna("")
    queues = bundle["queues"]
    probs = bundle["model"].predict_proba(bundle["vectorizer"].transform(val.text.astype(str)))
    qprobs = np.zeros((len(val), len(queues)))
    for j, intent in enumerate(bundle["model"].classes_):
        qprobs[:, queues.index(bundle["intent_to_queue"][intent])] += probs[:, j]
    top, top_p = qprobs.argmax(axis=1), qprobs.max(axis=1)

    # The saved model must reproduce the scored predictions before we chart it.
    cuts = bundle["per_queue_thresholds"]
    pred = [queues[i] if p >= cuts[queues[i]] else "HUMAN" for i, p in zip(top, top_p)]
    scored = pd.read_csv(VAL_RESULTS / "per_queue_thresholds.csv")
    differ = int((np.array(pred) != scored.queue.to_numpy()).sum())
    assert differ == 0, f"saved model disagrees with the scored predictions on {differ} rows"

    oos = (val.queue == "OUT_OF_SCOPE").to_numpy()
    cut = bundle["threshold"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, mask, colour, name in [(axes[0], ~oos, BLUE, "Banking messages"),
                                   (axes[1], oos, ORANGE, "Out-of-scope messages")]:
        values = top_p[mask]
        ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)),
                color=colour, edgecolor=SURFACE, linewidth=1)
        ax.axvline(cut, color=INK, linewidth=1.2, linestyle="--")
        ax.set_title(f"{name} (n = {len(values):,}): {(values < cut).sum():,} below {cut:.2f}",
                     loc="left")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylabel("% of group")
    axes[1].set_xlabel("Probability of the top queue (dashed line: single cut-off)")
    fig.suptitle("Model confidence, banking against out-of-scope, validation split",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(VAL_RESULTS / "oos_histogram.png", dpi=150)
    plt.close(fig)

    summary = {
        "split": "data/splits/val.csv",
        "single_cutoff": cut,
        "in_scope_n": int((~oos).sum()),
        "in_scope_below_cutoff": int((top_p[~oos] < cut).sum()),
        "in_scope_median_top_probability": round(float(np.median(top_p[~oos])), 3),
        "oos_n": int(oos.sum()),
        "oos_below_cutoff": int((top_p[oos] < cut).sum()),
        "oos_median_top_probability": round(float(np.median(top_p[oos])), 3),
        "oos_max_top_probability": round(float(top_p[oos].max()), 3),
        "oos_handed_over_with_per_queue_cutoffs": int(sum(p == "HUMAN" for p, o in zip(pred, oos) if o)),
    }
    (VAL_RESULTS / "oos_histogram.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cost_chart()
    oos_histogram()
