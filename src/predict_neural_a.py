"""Route bank support messages with the saved neural model A, for comparison. Never trains.

The system we route with is src/predict.py.

One message:   python src/predict_neural_a.py "i lost my card, please block it"
A whole file:  python src/predict_neural_a.py --file data/field_b.csv --out results/field/b_neural_a.csv

Model A averages the word embeddings of a message and predicts one of 77 intents or
out of scope. Its operating point (one cut-off per queue) is the one chosen on
validation, in results/val/neural_a_policy.json. Anything the system cannot handle
goes to HUMAN.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "neural_a.pt"
VOCAB = ROOT / "models" / "neural_a_vocab.json"
BUNDLE = ROOT / "models" / "tfidf_logreg_bundle.joblib"  # model A reuses its tokenizer
POLICY = ROOT / "results" / "val" / "neural_a_policy.json"
INTENT_TO_QUEUE = ROOT / "client" / "intent_to_queue.csv"
HUMAN = "HUMAN"


def load():
    """Load the saved model, its vocabulary and the cut-offs."""
    import joblib
    import torch

    saved = torch.load(MODEL, weights_only=True)
    vocab = json.loads(VOCAB.read_text(encoding="utf-8"))
    vectorizer = joblib.load(BUNDLE)["vectorizer"]  # only ever our own team's file
    with open(INTENT_TO_QUEUE, encoding="utf-8-sig", newline="") as f:
        intent_to_queue = {row["intent"]: row["queue"] for row in csv.DictReader(f)}
    intent_to_queue["OUT_OF_SCOPE"] = HUMAN

    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    chosen = policy["alternatives"][policy["chosen"]]
    if chosen["fraud_guard"] is not None or chosen["fraud_auto"] is not None:
        raise ValueError("the saved policy uses a fraud rule that predict.py does not apply")

    state = saved["state_dict"]
    return {
        "embed": state["embed.weight"],
        "weight": state["head.weight"],
        "bias": state["head.bias"],
        "temperature": saved["temperature"],
        "queues": [intent_to_queue[c] for c in saved["classes"]],
        "words": vocab["words"],
        "unk": vocab["unk_id"],
        "preprocess": vectorizer.build_preprocessor(),
        "tokenize": vectorizer.build_tokenizer(),
        "cuts": chosen["thresholds"],  # one number, or a dict per queue
    }


def queue_probabilities(model, ids):
    """Run model A and add the intent probabilities into queue probabilities."""
    mean = model["embed"][ids].mean(0)
    logits = model["weight"] @ mean + model["bias"]
    probs = (logits / model["temperature"]).softmax(0)
    totals = {}
    for queue, p in zip(model["queues"], probs.tolist()):
        totals[queue] = totals.get(queue, 0.0) + p
    return totals


def decide(probs, cuts):
    """Return (queue or HUMAN, confidence) from the queue probabilities."""
    top = max(probs, key=probs.get)
    cut = cuts.get(top, 0.0) if isinstance(cuts, dict) else cuts
    return (top if probs[top] >= cut else HUMAN), probs[top]


def route(text, model):
    """Route one message. Empty or unrecognisable text goes to HUMAN."""
    if not text or not text.strip():
        return HUMAN, 0.0
    ids = [model["words"].get(w, model["unk"]) for w in model["tokenize"](model["preprocess"](text))]
    if all(i == model["unk"] for i in ids):  # not one word the model has ever seen
        return HUMAN, 0.0
    return decide(queue_probabilities(model, ids), model["cuts"])


def route_file(in_path, out_path, model):
    """Write an id,queue predictions file that client/accept.py can score."""
    with open(in_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    text_column = "raw_text" if rows and "raw_text" in rows[0] else "text"  # model A needs unstemmed words
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "queue"])
        for row in rows:
            writer.writerow([row["id"], route(row[text_column], model)[0]])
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
        model = load()
        if args.file:
            route_file(args.file, args.out, model)
            return
        queue, confidence = route(args.message, model)
    except Exception as error:  # guardrail: if anything fails, a person reads it
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        if args.file:
            sys.exit(1)
        queue, confidence = HUMAN, 0.0
    print(f"{queue}  (confidence {confidence:.2f})")


if __name__ == "__main__":
    main()
