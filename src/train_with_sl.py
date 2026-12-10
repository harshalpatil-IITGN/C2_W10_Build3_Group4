"""Train TF-IDF + LogisticRegression on data/wordcloud/with_sl_train.csv and score against data/splits/val.csv."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = ROOT / "data" / "wordcloud" / "with_sl_train.csv"
DEFAULT_VAL = ROOT / "data" / "wordcloud" / "with_sl_val.csv"
GOLD_VAL = ROOT / "data" / "splits" / "val.csv"
GOLD_TRAIN = ROOT / "data" / "splits" / "train.csv"
INTENT_MAP = ROOT / "client" / "intent_to_queue.csv"
THRESHOLDS_FILE = ROOT / "config" / "thresholds.json"
DEFAULT_PRED = ROOT / "results" / "val" / "with_sl_baseline.csv"
DEFAULT_OUT = ROOT / "results" / "val" / "with_sl_baseline.json"

QUEUES = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]


def load_with_sl(path: Path) -> pd.DataFrame:
    """Load a with_sl CSV and fill empty/NaN text values safely."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["text"] = df["text"].fillna("").astype(str)
    if "intent" in df.columns:
        df["intent"] = df["intent"].fillna("OUT_OF_SCOPE").astype(str)
    return df


def compute_queue_probs(
    probs: np.ndarray,
    classes: np.ndarray,
    mapping: dict[str, str],
) -> tuple[np.ndarray, np.ndarray]:
    """Sum 77 intent probabilities into the 7 bank queues and track OUT_OF_SCOPE separately."""
    qprobs = np.zeros((probs.shape[0], len(QUEUES)), dtype=float)
    oos_prob = np.zeros(probs.shape[0], dtype=float)
    queue_idx = {q: i for i, q in enumerate(QUEUES)}
    for j, label in enumerate(classes):
        if label == "OUT_OF_SCOPE" or label not in mapping:
            oos_prob += probs[:, j]
        else:
            qprobs[:, queue_idx[mapping[label]]] += probs[:, j]
    return qprobs, oos_prob


def decide_queues(
    qprobs: np.ndarray,
    oos_prob: np.ndarray,
    cuts: dict[str, object],
) -> list[str]:
    """Apply OUT_OF_SCOPE check and config/thresholds.json two-cutoff fraud + global threshold."""
    global_t = float(cuts["global_threshold"])
    fraud_guard = float(cuts["fraud_guard_cutoff"])
    fraud_auto = float(cuts["fraud_auto_cutoff"])
    fraud_i = QUEUES.index("FRAUD")

    preds: list[str] = []
    for i in range(qprobs.shape[0]):
        best_i = int(qprobs[i].argmax())
        best_q = QUEUES[best_i]
        best_p = float(qprobs[i, best_i])
        fraud_p = float(qprobs[i, fraud_i])

        if oos_prob[i] >= best_p:
            preds.append("HUMAN")
        elif fraud_p >= fraud_auto:
            preds.append("FRAUD")
        elif fraud_p >= fraud_guard:
            preds.append("HUMAN")
        elif best_p >= global_t:
            preds.append(best_q)
        else:
            preds.append("HUMAN")
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train 78-class TF-IDF + LogisticRegression on with_sl CSVs and score via accept.py."
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--val", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--pred", type=Path, default=DEFAULT_PRED)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    tr = load_with_sl(args.train)
    va = load_with_sl(args.val)
    gold_va = pd.read_csv(GOLD_VAL, encoding="utf-8-sig")

    if list(va["id"].astype(str)) != list(gold_va["id"].astype(str)):
        raise ValueError("Validation IDs in with_sl_val.csv do not align with data/splits/val.csv.")

    map_df = pd.read_csv(INTENT_MAP, encoding="utf-8-sig")
    mapping = dict(zip(map_df["intent"].astype(str), map_df["queue"].astype(str)))
    cuts = json.loads(THRESHOLDS_FILE.read_text(encoding="utf-8"))

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_tr = vec.fit_transform(tr["text"])
    clf = LogisticRegression(max_iter=1000, C=4.0, random_state=42)
    clf.fit(X_tr, tr["intent"])

    X_va = vec.transform(va["text"])
    probs = clf.predict_proba(X_va)
    qprobs, oos_prob = compute_queue_probs(probs, clf.classes_, mapping)
    preds = decide_queues(qprobs, oos_prob, cuts)

    args.pred.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": gold_va["id"], "queue": preds}).to_csv(args.pred, index=False, encoding="utf-8")
    print(f"Trained on {len(tr)} rows ({len(clf.classes_)} classes); wrote {len(preds)} predictions to {args.pred.relative_to(ROOT)}")

    subprocess.run(
        [sys.executable, str(ROOT / "client" / "accept.py"), "leaks", "--train", str(GOLD_TRAIN), "--val", str(GOLD_VAL)],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "client" / "accept.py"), "score", "--gold", str(GOLD_VAL), "--pred", str(args.pred), "--out", str(args.out)],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
