"""Evaluate validation confidence with tfidf_logreg_bundle and populate docs/ERROR_SHEET.csv."""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = ROOT / "models" / "tfidf_logreg_bundle.joblib"
DEFAULT_VAL = ROOT / "data" / "splits" / "val.csv"
DEFAULT_OUT = ROOT / "docs" / "ERROR_SHEET.csv"

_BUNDLE = joblib.load(DEFAULT_BUNDLE)
vec, clf = _BUNDLE["vectorizer"], _BUNDLE["model"]
mapping, queues = _BUNDLE["intent_to_queue"], _BUNDLE["queues"]
cuts = _BUNDLE["per_queue_thresholds"]

NEGATION_RE = re.compile(r"\b(not|never|no|none|neither|nor|cant|cannot|didnt|dont|wont|isnt|wasnt|havent|hasnt)\b", re.I)


def route(msg: str) -> tuple[str, float, dict[str, float]]:
    """Return (predicted_queue, top_confidence, queue_probabilities) for one message."""
    p = clf.predict_proba(vec.transform([msg]))[0]  # 77 intent probs (+ OUT_OF_SCOPE if present)
    qp = dict.fromkeys(queues, 0.0)
    for label, pi in zip(clf.classes_, p):
        if label in mapping:  # skips OUT_OF_SCOPE
            qp[mapping[label]] += float(pi)  # sum intents into their queue
    best = max(qp, key=qp.get)
    conf = float(qp[best])
    queue = best if conf >= cuts[best] else "HUMAN"  # below the cutoff, a person handles it
    return queue, conf, qp


def suggest_cause_tag(
    text: str,
    gold_queue: str,
    predicted_queue: str,
    qp: dict[str, float],
) -> tuple[str, str]:
    """Suggest an initial cause_tag from docs/ERROR_TAGS.md and an explanatory note."""
    ranked = sorted(qp.items(), key=lambda kv: kv[1], reverse=True)
    second_q, second_p = ranked[1]
    top_q, top_p = ranked[0]
    words = text.split()

    if predicted_queue == "HUMAN":
        return "two_queues", f"Below {top_q} threshold ({cuts[top_q]:.2f}); handed to HUMAN (2nd: {second_q} {second_p:.2f})"
    if gold_queue == "OUT_OF_SCOPE":
        return "oos_as_banking", f"Out-of-scope query auto-routed to {predicted_queue} (2nd: {second_q} {second_p:.2f})"
    if gold_queue == "FRAUD":
        return "fraud_signal_missed", f"Fraud message routed to {predicted_queue} (FRAUD prob {qp.get('FRAUD', 0.0):.2f})"
    if len(words) <= 3:
        return "too_short", f"Short {len(words)}-word message; 2nd queue {second_q} ({second_p:.2f})"
    if NEGATION_RE.search(re.sub(r"['’]", "", text)):
        return "negation", f"Contains negation; {top_q}={top_p:.2f} vs {second_q}={second_p:.2f}"
    if gold_queue == second_q or (top_p - second_p) < 0.25:
        return "two_queues", f"Close/ambiguous between {top_q} ({top_p:.2f}) and {second_q} ({second_p:.2f})"
    return "other", f"Top={top_q} ({top_p:.2f}), gold={gold_queue} ({qp.get(gold_queue, 0.0):.2f})"


def evaluate_validation(
    val_path: Path,
    out_path: Path,
    limit: int = 30,
    reviewer: str = "Harshal Patil | Sharad Panchal",
) -> dict[str, object]:
    """Run route() across val_path and write top-confidence error rows to out_path."""
    with val_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    auto_misroutes: list[dict[str, object]] = []
    human_fallbacks: list[dict[str, object]] = []
    human_count = 0

    for row in rows:
        text = row["text"]
        gold = row["queue"]
        pred, conf, qp = route(text)
        if pred == "HUMAN":
            human_count += 1
            if gold != "OUT_OF_SCOPE":
                human_fallbacks.append({
                    "id": row["id"], "text": text, "gold": gold,
                    "pred": pred, "conf": conf, "qp": qp,
                })
        elif pred != gold:
            auto_misroutes.append({
                "id": row["id"], "text": text, "gold": gold,
                "pred": pred, "conf": conf, "qp": qp,
            })

    auto_misroutes.sort(key=lambda r: r["conf"], reverse=True)
    human_fallbacks.sort(key=lambda r: r["conf"], reverse=True)

    selected = auto_misroutes[:limit]
    if len(selected) < limit:
        selected.extend(human_fallbacks[: limit - len(selected)])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tag_counts: Counter[str] = Counter()
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text", "gold_queue", "predicted_queue", "confidence", "cause_tag", "note", "reviewer"])
        for item in selected:
            tag, note = suggest_cause_tag(item["text"], item["gold"], item["pred"], item["qp"])
            tag_counts[tag] += 1
            writer.writerow([
                item["id"],
                item["text"],
                item["gold"],
                item["pred"],
                f"{item['conf']:.4f}",
                tag,
                note,
                reviewer,
            ])

    return {
        "total": len(rows),
        "human": human_count,
        "auto_misroutes": len(auto_misroutes),
        "written": len(selected),
        "tags": dict(tag_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate val.csv confidence and populate docs/ERROR_SHEET.csv.")
    parser.add_argument("--val", type=Path, default=DEFAULT_VAL, help="Path to validation CSV.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Path to ERROR_SHEET.csv.")
    parser.add_argument("--limit", type=int, default=30, help="Number of rows to write (default: 30).")
    parser.add_argument("--reviewer", default="Harshal Patil | Sharad Panchal", help="Reviewer column value.")
    args = parser.parse_args()

    stats = evaluate_validation(args.val, args.out, limit=args.limit, reviewer=args.reviewer)
    print(
        f"Evaluated {stats['total']} validation rows | HUMAN: {stats['human']} | "
        f"Auto-routed misroutes: {stats['auto_misroutes']} | "
        f"Wrote {stats['written']} rows to {args.out.relative_to(ROOT)}"
    )
    print("Cause tag counts:", stats["tags"])


if __name__ == "__main__":
    main()
