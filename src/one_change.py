"""Role 2, W14: the one change chosen from the error sheet. Validation only.

Change: add OUT_OF_SCOPE as a 78th class (data/oos_train.csv). A message goes to
HUMAN when P(OUT_OF_SCOPE) >= its top queue probability. After that check, the
selected DEC-003 policy runs unchanged: fraud rule 0.20 / 0.25, then the 0.45 cut-off.

The prediction was written first, in docs/W14_PREDICTION.md.

    python src/one_change.py

Writes
  models/tfidf_logreg_oos78_bundle.joblib   candidate only; src/predict.py still loads the old bundle
  results/val/w14_oos78.csv                 predictions, scored by client/accept.py
  results/val/w14_oos78.json
"""
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "splits" / "train.csv"
VAL = ROOT / "data" / "splits" / "val.csv"
OOS_TRAIN = ROOT / "data" / "oos_train.csv"
SETTINGS = ROOT / "config" / "thresholds.json"
MAP = ROOT / "client" / "intent_to_queue.csv"
BUNDLE = ROOT / "models" / "tfidf_logreg_oos78_bundle.joblib"
PRED = ROOT / "results" / "val" / "w14_oos78.csv"
SCORE = ROOT / "results" / "val" / "w14_oos78.json"
QUEUES = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]
OOS = "OUT_OF_SCOPE"


def fit(texts, labels):
    """Same settings as the selected baseline (src/run_tuesday.py model_fit)."""
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=None, lowercase=True,
                          strip_accents="unicode", sublinear_tf=True, min_df=1)
    model = LogisticRegression(max_iter=2000, solver="lbfgs", C=4.0)
    model.fit(vec.fit_transform(texts), labels)
    return vec, model


def decide(qp, p_oos, cuts):
    top_i = int(qp.argmax())
    top, p_top = QUEUES[top_i], qp[top_i]
    if p_oos >= p_top:                       # the one change
        return "HUMAN"
    p_fraud = qp[0]                          # DEC-003 policy, unchanged from here
    if p_fraud >= cuts["fraud_auto_cutoff"]:
        return "FRAUD"
    if p_fraud >= cuts["fraud_guard_cutoff"]:
        return "HUMAN"
    return top if p_top >= cuts["global_threshold"] else "HUMAN"


def main():
    cuts = json.loads(SETTINGS.read_text(encoding="utf-8"))
    mapping = dict(pd.read_csv(MAP).astype(str).itertuples(index=False, name=None))
    train = pd.read_csv(TRAIN).fillna("")
    oos = pd.read_csv(OOS_TRAIN).fillna("")
    val = pd.read_csv(VAL).fillna("")

    texts = train.text.tolist() + oos.text.tolist()
    labels = train.intent.tolist() + [OOS] * len(oos)
    print(f"Training on {len(train)} banking + {len(oos)} out-of-scope messages, 78 classes")
    vec, model = fit(texts, labels)

    probs = model.predict_proba(vec.transform(val.text))
    qp = np.zeros((len(val), len(QUEUES)))
    p_oos = np.zeros(len(val))
    for j, label in enumerate(model.classes_):
        if label == OOS:
            p_oos += probs[:, j]
        else:
            qp[:, QUEUES.index(mapping[label])] += probs[:, j]

    pred = [decide(qp[i], p_oos[i], cuts) for i in range(len(val))]
    PRED.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": val.id, "queue": pred}).to_csv(PRED, index=False, lineterminator="\n")

    joblib.dump({"vectorizer": vec, "model": model, "intent_to_queue": mapping, "queues": QUEUES,
                 "oos_label": OOS, "cuts": cuts, "status": "W14 candidate, not adopted by predict.py"}, BUNDLE)

    # Score with the client's own command, unchanged.
    subprocess.run([sys.executable, str(ROOT / "client" / "accept.py"), "score",
                    "--gold", "data/splits/val.csv", "--pred", "results/val/w14_oos78.csv",
                    "--out", "results/val/w14_oos78.json"], cwd=ROOT, check=True)
    data = json.loads(SCORE.read_text(encoding="utf-8"))
    data["change"] = "OUT_OF_SCOPE as class 78; HUMAN when P(OOS) >= top queue probability; then DEC-003 policy"
    data["reference"] = "results/val/fraud_two_cutoffs.json"
    SCORE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
