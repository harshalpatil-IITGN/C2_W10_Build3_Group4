import csv, random, re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED, VAL_FRAC = 42, 0.20

def norm(t):  # identical to accept.py
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()

def read(p):
    with open(ROOT / p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(p, rows, prefix):
    (ROOT / p).parent.mkdir(parents=True, exist_ok=True)
    with open(ROOT / p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "text", "queue", "intent"])
        for i, (t, q, it) in enumerate(rows, 1):
            w.writerow([f"{prefix}{i:05d}", t, q, it])

q_of = {r["intent"]: r["queue"] for r in read("client/intent_to_queue.csv")}
raw = read("data/raw/banking77_train.csv")
missing = {r["category"] for r in raw} - set(q_of)
assert not missing, f"intents without a queue: {missing}"

groups = defaultdict(list)                 # repeats stay on one side
for r in raw:
    groups[norm(r["text"])].append(r)

by_intent = defaultdict(list)
for key, rows in groups.items():
    by_intent[rows[0]["category"]].append(key)

rng = random.Random(SEED)
val_keys = set()
for intent, keys in sorted(by_intent.items()):
    keys.sort(); rng.shuffle(keys)
    val_keys.update(keys[: round(len(keys) * VAL_FRAC)])

train, val = [], []
for key, rows in groups.items():
    bucket = val if key in val_keys else train
    bucket += [(r["text"], q_of[r["category"]], r["category"]) for r in rows]
val += [(r["text"], r["queue"], "") for r in read("data/oos_val.csv")]

write("data/splits/train.csv", train, "TR")
write("data/splits/val.csv", val, "VA")
print(len(train), "train rows;", len(val), "val rows")