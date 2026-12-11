"""Route bank support messages with the saved 78-class TF-IDF model. Never trains.

One message:   python src/predict.py "i lost my card, please block it"
A whole file:  python src/predict.py --file data/field_b.csv --out results/field/b_baseline.csv

Rules, in order (DEC-005 on top of DEC-003; settings in config/thresholds.json):
  1. a message that looks more like 'not banking' than like its best queue goes to HUMAN;
  2. a FRAUD probability of 0.25 or more goes to FRAUD, and 0.20 to 0.25 goes to HUMAN;
  3. otherwise the best queue if its probability is at least 0.45, else HUMAN.
Anything the system cannot handle goes to HUMAN.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "tfidf_logreg_oos78_bundle.joblib"
SETTINGS = ROOT / "config" / "thresholds.json"
HUMAN = "HUMAN"


def load():
    """Load the saved model and the cut-offs."""
    import warnings

    import joblib
    from sklearn.exceptions import InconsistentVersionWarning

    # The model was saved with scikit-learn 1.9.1. A newer install prints a long
    # version warning on every call; we checked that its answers do not change
    # (same predictions on all 2,096 validation and 40 field B messages).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        bundle = joblib.load(MODEL)  # only ever our own team's file
    cuts = json.loads(SETTINGS.read_text(encoding="utf-8"))
    return bundle, cuts


def queue_probabilities(bundle, features):
    """Add the 77 intent probabilities into 7 queue probabilities.

    Returns (queue probabilities, probability that the message is not banking).
    """
    totals = {queue: 0.0 for queue in bundle["queues"]}
    not_banking = 0.0
    for label, p in zip(bundle["model"].classes_, bundle["model"].predict_proba(features)[0]):
        if label == bundle["oos_label"]:
            not_banking += float(p)
        else:
            totals[bundle["intent_to_queue"][label]] += float(p)
    return totals, not_banking


def decide(probs, not_banking, cuts):
    """Return (queue or HUMAN, confidence) from the queue probabilities."""
    top = max(probs, key=probs.get)
    if not_banking >= probs[top]:  # DEC-005: looks more like "not banking"
        return HUMAN, probs[top]
    fraud = probs["FRAUD"]
    if fraud >= cuts["fraud_auto_cutoff"]:
        return "FRAUD", fraud
    if fraud >= cuts["fraud_guard_cutoff"]:
        return HUMAN, probs[top]  # possible fraud: never send it to another queue
    if probs[top] >= cuts["global_threshold"]:
        return top, probs[top]
    return HUMAN, probs[top]


def route(text, bundle, cuts):
    """Route one message. Empty or unrecognisable text goes to HUMAN."""
    if not text or not text.strip():
        return HUMAN, 0.0
    features = bundle["vectorizer"].transform([text])
    if features.nnz == 0:  # not one word the model has ever seen
        return HUMAN, 0.0
    return decide(*queue_probabilities(bundle, features), cuts)


def route_file(in_path, out_path, bundle, cuts):
    """Write an id,queue predictions file that client/accept.py can score."""
    with open(in_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "queue"])
        for row in rows:
            writer.writerow([row["id"], route(row["text"], bundle, cuts)[0]])
    print(f"Wrote {len(rows)} predictions to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Route a support message to a queue or HUMAN")
    parser.add_argument("message", nargs="?", default="", help="the customer's message, in quotes")
    parser.add_argument("--file", help="CSV with id and text columns")
    parser.add_argument("--out", help="predictions file to write, with --file")
    args = parser.parse_args()
    if bool(args.file) != bool(args.out):
        parser.error("--file and --out go together")

    try:
        bundle, cuts = load()
        if args.file:
            route_file(args.file, args.out, bundle, cuts)
            return
        queue, confidence = route(args.message, bundle, cuts)
    except Exception as error:  # guardrail: if anything fails, a person reads it
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        if args.file:
            sys.exit(1)
        queue, confidence = HUMAN, 0.0
    print(f"{queue}  (confidence {confidence:.2f})")


if __name__ == "__main__":
    main()
