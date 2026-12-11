"""Role 2, Wednesday: W8 confusion matrix, W9 FRAUD AUC, W13 error-sheet export.

Uses the saved bundle and config/thresholds.json exactly as src/predict.py does.
Never trains. Validation only: it reads data/splits/val.csv and nothing else.

    python src/error_analysis.py

Writes
  results/val/confusion_7x7.csv          rows = gold queue, normalised to 1 (W8)
  results/val/confusion_7x7_counts.csv   the same matrix as raw counts
  results/val/confusion_7x7.png
  results/val/fraud_auc.json             FRAUD against everything else (W9)
  results/val/fraud_roc.png
  results/val/misroutes_ranked.csv       every misroute of the selected policy, most confident first
  docs/ERROR_SHEET.csv is NOT overwritten here; the tags are human work (W13).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import predict  # noqa: E402  (the same loader and decision rule the demo uses)

VAL = ROOT / "data" / "splits" / "val.csv"
OUT = ROOT / "results" / "val"
OOS = "OUT_OF_SCOPE"
HUMAN = "HUMAN"


def queue_probs(bundle, texts):
    """77 intent probabilities summed into the 7 queue probabilities, for every row."""
    queues = list(bundle["queues"])
    probs = bundle["model"].predict_proba(bundle["vectorizer"].transform(texts))
    qp = np.zeros((len(texts), len(queues)))
    for j, intent in enumerate(bundle["model"].classes_):
        qp[:, queues.index(bundle["intent_to_queue"][intent])] += probs[:, j]
    return queues, qp, probs


def roc_auc(y, s):
    """Mann-Whitney AUC with tie handling; no sklearn dependency for the number we defend."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos, neg = y.sum(), (~y).sum()
    return (ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bundle, cuts = predict.load()
    val = pd.read_csv(VAL).fillna("")
    queues, qp, intent_probs = queue_probs(bundle, val.text.tolist())
    gold = val.queue.to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------- W8: 7 x 7 queue confusion, rows normalised ----------------
    # Argmax queue before any cut-off, on the 1,996 in-scope messages, so the matrix
    # shows what the model confuses, not what the cut-off hid.
    inscope = gold != OOS
    top = np.array(queues)[qp.argmax(1)]
    counts = pd.crosstab(pd.Categorical(gold[inscope], queues), pd.Categorical(top[inscope], queues),
                         rownames=["gold"], colnames=["predicted"], dropna=False)
    norm = counts.div(counts.sum(axis=1), axis=0)
    counts.to_csv(OUT / "confusion_7x7_counts.csv")
    norm.round(4).to_csv(OUT / "confusion_7x7.csv")

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(7), queues, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(7), queues, fontsize=9)
    for i in range(7):
        for j in range(7):
            v = norm.values[i, j]
            if v >= 0.005:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 else "#222222")
    ax.set_xlabel("Predicted queue (top queue, before the cut-off)")
    ax.set_ylabel("Gold queue")
    ax.set_title(f"Validation, {inscope.sum()} in-scope messages, rows sum to 1", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_7x7.png", dpi=150)
    plt.close(fig)

    # ---------------- W9: AUC for FRAUD against everything else ----------------
    # Score = summed FRAUD queue probability. Negatives include the 100 out-of-scope rows.
    p_fraud = qp[:, queues.index("FRAUD")]
    y = gold == "FRAUD"
    auc = roc_auc(y, p_fraud)
    thresholds = np.unique(np.concatenate([[0, 1.01], p_fraud]))[::-1]
    tpr = [(p_fraud[y] >= t).mean() for t in thresholds]
    fpr = [(p_fraud[~y] >= t).mean() for t in thresholds]

    def at(t):
        return {"cutoff": t, "fraud_caught": int((p_fraud[y] >= t).sum()), "fraud_total": int(y.sum()),
                "non_fraud_flagged": int((p_fraud[~y] >= t).sum()), "non_fraud_total": int((~y).sum())}

    lowest = val[y].assign(p_fraud=p_fraud[y]).nsmallest(5, "p_fraud")
    fraud_json = {
        "split": "data/splits/val.csv",
        "model": "models/tfidf_logreg_bundle.joblib",
        "score": "sum of the FRAUD-queue intent probabilities",
        "positives": int(y.sum()), "negatives": int((~y).sum()),
        "auc_fraud_vs_rest": round(float(auc), 4),
        "at_fraud_guard_cutoff": at(cuts["fraud_guard_cutoff"]),
        "at_fraud_auto_cutoff": at(cuts["fraud_auto_cutoff"]),
        "lowest_scored_fraud_messages": [
            {"id": r.id, "p_fraud": round(float(r.p_fraud), 4), "text": r.text} for r in lowest.itertuples()],
        "note": "AUC is ranking quality over all cut-offs. The client terms are judged at one operating "
                "point, so read the two cut-off rows, not the AUC, for the fraud term.",
    }
    (OUT / "fraud_auc.json").write_text(json.dumps(fraud_json, indent=2) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.plot(fpr, tpr, color="#2a6cb0", lw=2)
    ax.plot([0, 1], [0, 1], color="#b0b0b0", lw=1, ls="--")
    for key, marker in (("at_fraud_guard_cutoff", "o"), ("at_fraud_auto_cutoff", "s")):
        d = fraud_json[key]
        ax.plot(d["non_fraud_flagged"] / d["non_fraud_total"], d["fraud_caught"] / d["fraud_total"],
                marker, color="#222222", ms=8, label=f"cut-off {d['cutoff']:.2f}")
    ax.set_xlabel("Share of non-fraud messages flagged")
    ax.set_ylabel("Share of fraud messages caught")
    ax.set_title(f"FRAUD against everything else, validation (AUC {auc:.3f})", fontsize=10)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fraud_roc.png", dpi=150)
    plt.close(fig)

    # ---------------- W13 export: misroutes of the selected policy ----------------
    rows = []
    for i, text in enumerate(val.text):
        probs = dict(zip(queues, qp[i]))
        queue, conf = predict.decide(probs, cuts)
        if queue == HUMAN or queue == gold[i]:
            continue
        order = np.argsort(qp[i])[::-1]
        rows.append({
            "id": val.id[i], "text": text, "gold_queue": gold[i], "gold_intent": val.intent[i],
            "predicted_queue": queue, "confidence": round(float(conf), 4),
            "top_queue": queues[order[0]], "top_intent": bundle["model"].classes_[intent_probs[i].argmax()],
            "p_fraud": round(float(probs["FRAUD"]), 4),
            "second_queue": f"{queues[order[1]]} {qp[i, order[1]]:.2f}",
            "fraud_rule_override": queue == "FRAUD" and queues[order[0]] != "FRAUD",
        })
    mis = pd.DataFrame(rows).sort_values("confidence", ascending=False, kind="mergesort")
    mis.to_csv(OUT / "misroutes_ranked.csv", index=False)

    print(f"W8  confusion matrix: {inscope.sum()} in-scope rows -> results/val/confusion_7x7.csv")
    print(f"W9  FRAUD vs rest AUC = {auc:.4f}  ({int(y.sum())} fraud, {int((~y).sum())} other)")
    for key in ("at_fraud_guard_cutoff", "at_fraud_auto_cutoff"):
        d = fraud_json[key]
        print(f"    at {d['cutoff']:.2f}: {d['fraud_caught']}/{d['fraud_total']} fraud caught, "
              f"{d['non_fraud_flagged']}/{d['non_fraud_total']} non-fraud flagged")
    print(f"W13 {len(mis)} misroutes of the selected policy -> results/val/misroutes_ranked.csv")


if __name__ == "__main__":
    main()
