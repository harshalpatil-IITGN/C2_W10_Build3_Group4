# %% 1. Locate the bank's files
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# %% 2. Read the seven rules in priority order
def load_rules():
    with (ROOT / "client/keyword_rules.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = sorted(csv.DictReader(file), key=lambda row: int(row["order"]))
    return [(row["queue"], re.compile(row["pattern"], re.IGNORECASE)) for row in rows]


# %% 3. Choose one queue for one message
def route(message, rules):
    for queue, pattern in rules:
        if pattern.search(message.strip()):
            return queue
    return "HUMAN"


# %% 4. Check the split and write predictions for validation
def score_validation():
    train = "data/splits/train.csv"
    val = "data/splits/val.csv"
    scorer = [sys.executable, "client/accept.py"]
    subprocess.run(scorer + ["leaks", "--train", train,
                   "--val", val], cwd=ROOT, check=True)
    with (ROOT / val).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    ids = [row["id"].strip() for row in rows]
    if "" in ids or len(set(ids)) != len(ids):
        raise ValueError(
            "Each validation message needs a unique, nonempty id.")
    if sum(row["queue"] == "OUT_OF_SCOPE" for row in rows) != 100 or len(rows) <= 100:
        raise ValueError(
            "Expected banking validation rows and the 100 out-of-scope rows.")

    pred = "results/val/keyword.csv"
    result = "results/val/keyword.json"
    (ROOT / pred).parent.mkdir(parents=True, exist_ok=True)
    rules = load_rules()
    with (ROOT / pred).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "queue"])
        for row in rows:
            writer.writerow([row["id"], route(row["text"], rules)])

    # %% 5. Ask the unchanged client scorer for the evidence
    subprocess.run(scorer + ["score", "--gold", val, "--pred", pred, "--out", result],
                   cwd=ROOT, check=True)
    metrics = json.loads((ROOT / result).read_text(encoding="utf-8"))
    print(f"Of {metrics['n']} validation messages, the bank's rules routed "
          f"{metrics['auto']} automatically and handed {metrics['humans']} to a person.")
    if metrics["auto"]:
        rate = 100 * metrics["mis"] / metrics["auto"]
        print(f"Among automatic routes, {metrics['mis']} were wrong ({rate:.2f}%). "
              f"The signed difference from the client's 20% estimate is {rate - 20:+.2f} percentage points.")
    else:
        print("With zero automatic routes, the wrong-route percentage is undefined.")


def route_file(in_path, out_path):
    rules = load_rules()
    with (ROOT / in_path).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    out = ROOT / out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "queue"])
        for row in rows:
            writer.writerow([row["id"], route(row["text"], rules)])
    print(f"Wrote {len(rows)} predictions to {out_path}")


# %% 6. Run one message, score validation, or route a CSV file
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--message", help="One customer message in quotes")
    group.add_argument("--validation", action="store_true",
                       help="Score Role 1's approved split")
    group.add_argument("--file", help="Input CSV file to route")
    parser.add_argument("--out", help="Output predictions CSV path (with --file)")
    args = parser.parse_args()
    if args.validation:
        score_validation()
    elif args.file:
        if not args.out:
            parser.error("--out is required when --file is given")
        route_file(args.file, args.out)
    else:
        print(route(args.message, load_rules()))
