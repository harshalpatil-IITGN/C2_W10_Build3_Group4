"""Leakage-controlled neural candidates from the December 9 model plan.

Run ``python src/neural_plan.py --train`` for the fixed A1/A2 comparison.
This is separate from the already reported Model C in neural.py.
No field B or frozen-test data is read here.
"""

import argparse
import copy
import csv
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from client.accept import metrics, summary
TRAIN = ROOT / "data/splits/train.csv"
VAL = ROOT / "data/splits/val.csv"
FIELD_A = ROOT / "data/field_a.csv"
MAP = ROOT / "client/intent_to_queue.csv"
OUT = ROOT / "results/val/neural"
MODELS = ROOT / "models"
QUEUES = ("FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH")
OOS = "OUT_OF_SCOPE"
SEED = 42
BATCH = 64
LR = 0.001
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 30
PATIENCE = 3
MIN_DELTA = 0.001
CHAR_BUCKETS = 2**17  # the plan's smaller, CPU-friendly A2 option
CHAR_DIM = 64
WORD_DIM = 100
THRESHOLDS = tuple(round(i / 100, 2) for i in range(10, 96, 5))
# Seven fixed rules, yielding 18 x 7 = 126 validation points.
FRAUD_RULES = (
    ("none", None, None),
    ("human_010", 0.10, None),
    ("human_020", 0.20, None),
    ("fraud_010", None, 0.10),
    ("fraud_020", None, 0.20),
    ("human_010_fraud_020", 0.10, 0.20),
    ("human_020_fraud_025", 0.20, 0.25),
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def vocabulary(rows):
    counts = Counter(t for row in rows for t in tokens(row["text"]))
    return {word: i + 2 for i, word in enumerate(sorted(counts))}


def char_grams(word):
    padded = f" {word} "
    for n in range(2, 6):
        for i in range(len(padded) - n + 1):
            yield padded[i : i + n]


def encode(text, vocab, chars):
    words = tokens(text)
    ids = [vocab.get(word, 1) for word in words]
    if chars:
        base = len(vocab) + 2
        for word in words:
            for gram in char_grams(word):
                digest = hashlib.blake2b(gram.encode(), digest_size=8).digest()
                ids.append(base + int.from_bytes(digest, "little") % CHAR_BUCKETS)
    return ids or [1]


def unk_share(rows, vocab):
    all_words = [w for row in rows for w in tokens(row["text"])]
    return sum(w not in vocab for w in all_words) / len(all_words) if all_words else 0.0


def collate(batch):
    seqs, labels = zip(*batch)
    offsets = [0]
    for seq in seqs:
        offsets.append(offsets[-1] + len(seq))
    return (torch.tensor([x for seq in seqs for x in seq], dtype=torch.long),
            torch.tensor(offsets[:-1], dtype=torch.long),
            torch.tensor(labels, dtype=torch.long))


class BagNet(nn.Module):
    def __init__(self, size, classes, dim, hidden=False):
        super().__init__()
        self.bag = nn.EmbeddingBag(size, dim, mode="mean", padding_idx=0)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(128, classes)) if hidden else nn.Linear(dim, classes)

    def forward(self, flat, offsets):
        return self.head(self.drop(self.bag(flat, offsets)))


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def batches(rows, vocab, labels, chars, shuffle):
    data = [(encode(row["text"], vocab, chars), labels[row["intent"]]) for row in rows]
    return DataLoader(data, batch_size=BATCH, shuffle=shuffle, collate_fn=collate,
                      generator=torch.Generator().manual_seed(SEED))


def evaluate(model, loader):
    model.eval()
    loss = correct = n = confidence = 0.0
    with torch.no_grad():
        for flat, offsets, y in loader:
            logits = model(flat, offsets)
            prob = logits.softmax(1)
            loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(1) == y).sum().item()
            confidence += prob.max(1).values.sum().item()
            n += len(y)
    return loss / n, correct / n, confidence / n, int(n)


def write_loss(name, history, best_epoch):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{name}_loss.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="train")
    ax.plot([r["epoch"] for r in history], [r["val_loss"] for r in history], label="validation")
    ax.axvline(best_epoch, linestyle=":", color="gray", label=f"kept epoch {best_epoch}")
    ax.set(xlabel="epoch", ylabel="cross-entropy loss", title=name)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_loss.png", dpi=150)
    plt.close(fig)


def train(name, train_rows, val_rows, vocab, classes, chars=False, hidden=False):
    seed_everything()
    label_ids = {label: i for i, label in enumerate(classes)}
    val_labeled = [r for r in val_rows if r["intent"] in label_ids]
    assert {r["id"] for r in train_rows}.isdisjoint(r["id"] for r in val_rows)
    train_loader = batches(train_rows, vocab, label_ids, chars, True)
    train_eval = batches(train_rows, vocab, label_ids, chars, False)
    val_loader = batches(val_labeled, vocab, label_ids, chars, False)
    assert len(val_labeled) == sum(r["queue"] != OOS for r in val_rows)
    dim = CHAR_DIM if chars else WORD_DIM
    size = len(vocab) + 2 + (CHAR_BUCKETS if chars else 0)
    model = BagNet(size, len(classes), dim, hidden)
    optim = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    history = []
    best_loss, best_epoch, best_state, stale = float("inf"), 0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.perf_counter()
        model.train()
        for flat, offsets, y in train_loader:
            optim.zero_grad()
            nn.functional.cross_entropy(model(flat, offsets), y).backward()
            optim.step()
        tr_loss, _, _, _ = evaluate(model, train_eval)
        va_loss, accuracy, conf, n_val = evaluate(model, val_loader)
        history.append(dict(epoch=epoch, train_loss=tr_loss, val_loss=va_loss,
                            val_intent_accuracy=accuracy, mean_val_confidence=conf,
                            val_loss_n=n_val, seconds=round(time.perf_counter() - start, 2)))
        print(f"{name} epoch {epoch}: train {tr_loss:.4f}, val {va_loss:.4f}, accuracy {accuracy:.3f}", flush=True)
        improved = va_loss < best_loss - MIN_DELTA
        if va_loss < best_loss:
            best_loss, best_epoch, best_state = va_loss, epoch, copy.deepcopy(model.state_dict())
        stale = 0 if improved else stale + 1
        if stale >= PATIENCE:
            break
    model.load_state_dict(best_state)
    write_loss(name, history, best_epoch)
    MODELS.mkdir(exist_ok=True)
    torch.save(dict(state_dict=best_state, vocab=vocab, classes=classes, chars=chars,
                    hidden=hidden, dim=dim, size=size, best_epoch=best_epoch,
                    stop_epoch=history[-1]["epoch"], seed=SEED), MODELS / f"neural_{name}.pt")
    return model, history


def probabilities(model, rows, vocab, classes, mapping, chars):
    label_ids = {label: i for i, label in enumerate(classes)}
    matrix = np.zeros((len(classes), len(QUEUES)), dtype=np.float32)
    for intent, i in label_ids.items():
        if intent != OOS:
            matrix[i, QUEUES.index(mapping[intent])] = 1
    model.eval()
    all_prob = []
    with torch.no_grad():
        for start in range(0, len(rows), BATCH):
            subset = rows[start : start + BATCH]
            flat, offsets, _ = collate([(encode(r["text"], vocab, chars), 0) for r in subset])
            all_prob.append(model(flat, offsets).softmax(1).numpy())
    p = np.concatenate(all_prob)
    return p @ matrix, p[:, label_ids[OOS]] if OOS in label_ids else None


def decisions(rows, qprob, threshold, guard, fraud_auto, oos_prob=None):
    chosen = []
    for i, row in enumerate(rows):
        if not tokens(row["text"]):
            chosen.append("HUMAN")
            continue
        best = int(qprob[i].argmax())
        best_p = float(qprob[i, best])
        fraud_p = float(qprob[i, 0])
        if oos_prob is not None and oos_prob[i] > best_p:
            chosen.append("HUMAN")
        elif fraud_auto is not None and fraud_p >= fraud_auto:
            chosen.append("FRAUD")
        elif guard is not None and best != 0 and fraud_p >= guard:
            chosen.append("HUMAN")
        elif best_p >= threshold:
            chosen.append(QUEUES[best])
        else:
            chosen.append("HUMAN")
    return chosen


def score(rows, predictions):
    return summary(metrics({r["id"]: r["queue"] for r in rows},
                           {r["id"]: p for r, p in zip(rows, predictions)}))


def write_predictions(path, rows, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("id", "queue"))
        writer.writerows((r["id"], p) for r, p in zip(rows, predictions))


def search(name, rows, qprob, oos_prob=None):
    points = []
    for threshold in THRESHOLDS:
        for rule, guard, fraud_auto in FRAUD_RULES:
            pred = decisions(rows, qprob, threshold, guard, fraud_auto, oos_prob)
            result = score(rows, pred)
            points.append(dict(threshold=threshold, fraud_rule=rule, fraud_guard=guard,
                               fraud_auto=fraud_auto, **{k: result[k] for k in
                               ("cost", "auto", "mis", "fraud_missed", "oos_auto", "all_terms_pass")}))
    assert len(points) == 126
    passing = [p for p in points if p["all_terms_pass"]]
    selected = min(passing, key=lambda p: (p["cost"], p["threshold"], p["fraud_rule"])) if passing else None
    with (OUT / f"{name}_search.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    if selected:
        pred = decisions(rows, qprob, selected["threshold"], selected["fraud_guard"],
                         selected["fraud_auto"], oos_prob)
        write_predictions(OUT / f"{name}_val.csv", rows, pred)
        (OUT / f"{name}_val.json").write_text(json.dumps(score(rows, pred), indent=2) + "\n")
    return selected


def save_probs(name, rows, qprob, oos_prob=None):
    with (OUT / f"{name}_probs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("id", *QUEUES, "OUT_OF_SCOPE"))
        for i, row in enumerate(rows):
            writer.writerow((row["id"], *[f"{p:.8f}" for p in qprob[i]],
                             f"{oos_prob[i]:.8f}" if oos_prob is not None else ""))


def select_saved():
    """Finish selection from saved checkpoints; never retrains or reads field B/test."""
    val_rows, field_rows = read_csv(VAL), read_csv(FIELD_A)
    mapping = {r["intent"]: r["queue"] for r in read_csv(MAP)}
    report = []
    diagnostics = []
    for name in ("a1", "a2"):
        ckpt = torch.load(MODELS / f"neural_{name}.pt", map_location="cpu", weights_only=True)
        model = BagNet(ckpt["size"], len(ckpt["classes"]), ckpt["dim"], ckpt["hidden"])
        model.load_state_dict(ckpt["state_dict"])
        qval, oval = probabilities(model, val_rows, ckpt["vocab"], ckpt["classes"], mapping, ckpt["chars"])
        point = search(name, val_rows, qval, oval)
        result = {"config": name, "val_cost": point["cost"] if point else None,
                  "field_a_fraud_missed": None, "passes": bool(point)}
        if point:
            (OUT / f"{name}_policy.json").write_text(json.dumps(point, indent=2) + "\n")
            qfield, ofield = probabilities(model, field_rows, ckpt["vocab"], ckpt["classes"], mapping, ckpt["chars"])
            diagnostics.append(dict(config=name, train_unknown_share=unk_share(read_csv(TRAIN), ckpt["vocab"]),
                                    val_unknown_share=unk_share(val_rows, ckpt["vocab"]),
                                    field_a_unknown_share=unk_share(field_rows, ckpt["vocab"]),
                                    val_mean_queue_confidence=float(qval.max(axis=1).mean()),
                                    field_a_mean_queue_confidence=float(qfield.max(axis=1).mean())))
            pred = decisions(field_rows, qfield, point["threshold"], point["fraud_guard"],
                             point["fraud_auto"], ofield)
            write_predictions(OUT / f"{name}_field_a.csv", field_rows, pred)
            field_score = score(field_rows, pred)
            (OUT / f"{name}_field_a.json").write_text(json.dumps(field_score, indent=2) + "\n")
            result["field_a_fraud_missed"] = field_score["fraud_missed"]
        report.append(result)
    survivors = [r for r in report if r["passes"] and r["field_a_fraud_missed"] <= 5]
    choice = {"candidates": report, "candidate": None, "replace_baseline": False}
    if survivors:
        cheapest = min(r["val_cost"] for r in survivors)
        chosen = min((r for r in survivors if r["val_cost"] <= cheapest + 200),
                     key=lambda r: (r["config"] != "a1", r["val_cost"]))
        baseline_a = json.loads((ROOT / "results/field/a_baseline.json").read_text())
        baseline_val = json.loads((ROOT / "results/val/fraud_two_cutoffs.json").read_text())
        choice.update(candidate=chosen["config"], baseline_val_cost=baseline_val["cost"],
                      baseline_field_a_fraud_missed=baseline_a["fraud_missed"],
                      replace_baseline=chosen["val_cost"] < baseline_val["cost"] - 200
                      and chosen["field_a_fraud_missed"] <= baseline_a["fraud_missed"])
    (OUT / "choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    if diagnostics:
        with (OUT / "diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(diagnostics[0]))
            writer.writeheader()
            writer.writerows(diagnostics)
    models_file = OUT / "models.csv"
    if models_file.exists():
        models_rows = read_csv(models_file)
        by_name = {r["config"]: r for r in report}
        for row in models_rows:
            row["field_a_fraud_missed"] = by_name[row["config"]]["field_a_fraud_missed"]
        with models_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(models_rows[0]))
            writer.writeheader()
            writer.writerows(models_rows)
    print(json.dumps(choice, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="train the fixed A1 and A2 candidates")
    parser.add_argument("--select", action="store_true", help="select from saved A1/A2 checkpoints")
    parser.add_argument("--model", choices=("a1", "a2"), help="load a saved candidate for inference")
    parser.add_argument("--message", help="route one message with --model")
    parser.add_argument("--file", type=Path, help="route an id,text CSV with --model")
    parser.add_argument("--out", type=Path, help="write predictions for --file")
    args = parser.parse_args()
    if args.select:
        select_saved()
        return
    if args.model:
        ckpt = torch.load(MODELS / f"neural_{args.model}.pt", map_location="cpu", weights_only=True)
        policy = json.loads((OUT / f"{args.model}_policy.json").read_text())
        model = BagNet(ckpt["size"], len(ckpt["classes"]), ckpt["dim"], ckpt["hidden"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        mapping = {r["intent"]: r["queue"] for r in read_csv(MAP)}
        if args.message is not None:
            rows = [{"id": "message", "text": args.message}]
        elif args.file and args.out:
            rows = read_csv(args.file)
        else:
            parser.error("--model needs --message or both --file and --out")
        qprob, oos_prob = probabilities(model, rows, ckpt["vocab"], ckpt["classes"], mapping, ckpt["chars"])
        pred = decisions(rows, qprob, policy["threshold"], policy["fraud_guard"],
                         policy["fraud_auto"], oos_prob)
        if args.message is not None:
            print(f"{pred[0]}  (confidence {float(qprob[0].max()):.4f})")
        else:
            write_predictions(args.out, rows, pred)
            print(f"Wrote {len(rows)} predictions to {args.out}")
        return
    if not args.train:
        parser.print_help()
        return
    train_rows, val_rows = read_csv(TRAIN), read_csv(VAL)
    assert all(r["queue"] != OOS for r in train_rows)
    assert len({r["id"] for r in train_rows}) == len(train_rows)
    assert len({r["id"] for r in val_rows}) == len(val_rows)
    vocab = vocabulary(train_rows)
    classes = sorted({r["intent"] for r in train_rows})
    assert len(classes) == 77
    mapping = {r["intent"]: r["queue"] for r in read_csv(MAP)}
    print(f"train={len(train_rows)} val={len(val_rows)} val_loss_n={sum(r['queue'] != OOS for r in val_rows)}")
    print(f"vocabulary={len(vocab)} unknown train={unk_share(train_rows, vocab):.3%} val={unk_share(val_rows, vocab):.3%}")
    rows_out = []
    for name, chars in (("a1", False), ("a2", True)):
        model, history = train(name, train_rows, val_rows, vocab, classes, chars)
        qprob, oos_prob = probabilities(model, val_rows, vocab, classes, mapping, chars)
        save_probs(name, val_rows, qprob, oos_prob)
        point = search(name, val_rows, qprob, oos_prob)
        if point:
            (OUT / f"{name}_policy.json").write_text(json.dumps(point, indent=2) + "\n")
        rows_out.append(dict(config=name, best_epoch=min(history, key=lambda r: r["val_loss"])["epoch"],
                             stop_epoch=history[-1]["epoch"], val_loss=min(r["val_loss"] for r in history),
                             val_intent_accuracy=min(history, key=lambda r: r["val_loss"])["val_intent_accuracy"],
                             val_mean_confidence=min(history, key=lambda r: r["val_loss"])["mean_val_confidence"],
                             val_cost=point["cost"] if point else "", passes=bool(point),
                             field_a_fraud_missed=""))
    with (OUT / "models.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    select_saved()
    print(f"Saved both candidates and the 126-point searches in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
