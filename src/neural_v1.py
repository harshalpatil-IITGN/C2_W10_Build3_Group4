"""PyTorch text classifier (Model C v2: fraud-weighted LSTM + temperature scaling).

Train and save artifacts:
    python src/neural_v1.py --train

Route a CSV file using the saved model (no retraining):
    python src/neural_v1.py --file data/field_a.csv --out results/field/a_neural.csv

Route one message using the saved model (no retraining):
    python src/neural_v1.py --message "my card was stolen"
"""

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data" / "wordcloud" / "with_sl_train.csv"
VAL_CSV = ROOT / "data" / "wordcloud" / "with_sl_val.csv"
EXCLUDED_CSV = ROOT / "data" / "wordcloud" / "train_exclusions_test_overlap.csv"
INTENT_MAP = ROOT / "client" / "intent_to_queue.csv"
BUNDLE_PATH = ROOT / "models" / "tfidf_logreg_bundle.joblib"

MODEL_PATH = ROOT / "models" / "neural_v1.pt"
VOCAB_PATH = ROOT / "models" / "neural_v1_vocab.json"
LOSS_CSV_PATH = ROOT / "results" / "neural_v1_loss.csv"
LOSS_PNG_PATH = ROOT / "results" / "neural_v1_loss.png"
POLICY_PATH = ROOT / "results" / "val" / "neural_v1_policy.json"

QUEUES = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]
PAD_ID, UNK_ID = 0, 1
HUMAN = "HUMAN"

DEFAULT_CFG = {
    "kind": "C",
    "embed_dim": 64,
    "hidden": 64,
    "dropout": 0.5,
    "embed_dropout": 0.25,
    "fraud_weight": 2.0,
    "calibrate": True,
    "lr": 0.003,
    "batch_size": 64,
    "max_epochs": 60,
    "patience": 5,
    "min_delta": 0.0,
    "seed": 42,
}


class Net(nn.Module):
    """Text classifier supporting Model A (EmbeddingBag/mean-pool) and LSTM variants B, C, D."""

    def __init__(self, kind, vocab_size, n_classes, embed_dim, hidden, dropout, embed_dropout=0.0):
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.embed_drop = nn.Dropout(embed_dropout)
        if kind == "A":
            self.head = nn.Linear(embed_dim, n_classes)
        elif kind == "B":
            self.lstm = nn.LSTM(embed_dim, n_classes, batch_first=True)
        elif kind == "C":
            self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, n_classes)
        elif kind == "D":
            self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(2 * hidden, n_classes)
        else:
            raise ValueError(f"Unknown model kind: {kind!r}")

    def forward(self, x, lengths):
        e = self.embed_drop(self.embed(x))
        if self.kind == "A":
            mask = (x != PAD_ID).unsqueeze(-1).float()
            return self.head((e * mask).sum(1) / lengths.unsqueeze(1))
        if self.kind == "D":
            packed = pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False)
            out, _ = self.lstm(packed)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
            real = (torch.arange(x.size(1)).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(-1)
            mean_pool = (out * real).sum(1) / lengths.unsqueeze(1)
            max_pool = out.masked_fill(~real, float("-inf")).max(1).values
            return self.head(self.drop(torch.cat([max_pool, mean_pool], dim=1)))
        packed = pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        h = h_n[-1]
        if self.kind == "B":
            return h
        return self.head(self.drop(h))


def _load_tokenizer():
    bundle = joblib.load(BUNDLE_PATH)
    vec = bundle["vectorizer"]
    return vec.build_preprocessor(), vec.build_tokenizer(), sorted(w for w in vec.vocabulary_ if " " not in w)


def encode_text(text, word_to_id, preprocess, tokenize):
    """Encode raw text into token IDs; returns (ids, has_known_word)."""
    if not text or not text.strip():
        return [UNK_ID], False
    tokens = tokenize(preprocess(text))
    if not tokens:
        return [UNK_ID], False
    ids = [word_to_id.get(w, UNK_ID) for w in tokens]
    has_known = any(tid != UNK_ID for tid in ids)
    return (ids or [UNK_ID]), has_known


def _load_split(path, exclude_ids=frozenset()):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r["intent"] and r["intent"] != "OUT_OF_SCOPE" and r["id"] not in exclude_ids]


def _collate(batch):
    seqs, ys = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    return pad_sequence(seqs, batch_first=True, padding_value=PAD_ID), lengths, torch.tensor(ys)


def _evaluate(model, loader):
    model.eval()
    total, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, lens, y in loader:
            out = model(x, lens)
            total += F.cross_entropy(out, y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total / n, correct / n


def _fit_temperature(model, loader):
    model.eval()
    logits_list, ys_list = [], []
    with torch.no_grad():
        for x, lens, y in loader:
            logits_list.append(model(x, lens))
            ys_list.append(y)
    logits, targets = torch.cat(logits_list), torch.cat(ys_list)
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / torch.exp(log_temp).clamp(0.2, 5.0), targets)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.2, 5.0).item())


def train_and_save(cfg=None):
    """Train Model C v2 on with_sl_train.csv and save weights, vocab, and loss artifacts."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = dict(DEFAULT_CFG if cfg is None else cfg)
    preprocess, tokenize, unigram_words = _load_tokenizer()
    full_vocab = {word: i + 2 for i, word in enumerate(unigram_words)}
    vocab_size = len(full_vocab) + 2

    excluded_ids = set()
    if EXCLUDED_CSV.exists():
        with open(EXCLUDED_CSV, "r", encoding="utf-8-sig", newline="") as f:
            excluded_ids = {r["id"] for r in csv.DictReader(f)}

    train_rows = _load_split(TRAIN_CSV, excluded_ids)
    val_rows = _load_split(VAL_CSV)
    class_names = sorted({r["intent"] for r in train_rows})
    class_to_id = {c: i for i, c in enumerate(class_names)}

    with open(INTENT_MAP, "r", encoding="utf-8-sig", newline="") as f:
        intent_to_queue = {r["intent"]: r["queue"] for r in csv.DictReader(f)}
    loss_weights = torch.ones(len(class_names), dtype=torch.float32)
    for i, c in enumerate(class_names):
        if intent_to_queue.get(c) == "FRAUD":
            loss_weights[i] = float(cfg["fraud_weight"])

    train_data = [(torch.tensor(encode_text(r["raw_text"], full_vocab, preprocess, tokenize)[0]), class_to_id[r["intent"]]) for r in train_rows]
    val_data = [(torch.tensor(encode_text(r["raw_text"], full_vocab, preprocess, tokenize)[0]), class_to_id[r["intent"]]) for r in val_rows]

    torch.manual_seed(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(train_data, batch_size=cfg["batch_size"], shuffle=True, collate_fn=_collate, generator=gen)
    train_eval_loader = DataLoader(train_data, batch_size=256, shuffle=False, collate_fn=_collate)
    val_loader = DataLoader(val_data, batch_size=256, shuffle=False, collate_fn=_collate)

    model = Net(cfg["kind"], vocab_size, len(class_names), cfg["embed_dim"], cfg["hidden"], cfg["dropout"], cfg["embed_dropout"])
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    history = []
    best_val, best_epoch, best_state, bad_epochs = float("inf"), 1, None, 0
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        for x, lens, y in train_loader:
            optimiser.zero_grad()
            F.cross_entropy(model(x, lens), y, weight=loss_weights).backward()
            optimiser.step()

        train_loss, train_acc = _evaluate(model, train_eval_loader)
        val_loss, val_acc = _evaluate(model, val_loader)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "train_acc": train_acc, "val_acc": val_acc})
        print(f"epoch {epoch:2d}  train loss {train_loss:.4f}  val loss {val_loss:.4f}  val acc {val_acc:.2%}")

        if val_loss < best_val - cfg["min_delta"]:
            best_val, best_epoch, bad_epochs = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
        if bad_epochs >= cfg["patience"]:
            break

    model.load_state_dict(best_state)
    temp = _fit_temperature(model, val_loader) if cfg["calibrate"] else 1.0

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOSS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "state_dict": best_state,
        "config": cfg,
        "vocab_size": vocab_size,
        "n_classes": len(class_names),
        "classes": class_names,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "temperature": temp,
    }, MODEL_PATH)

    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "pad_id": PAD_ID,
            "unk_id": UNK_ID,
            "words": full_vocab,
            "classes": class_names,
            "tokenizer": "bundle['vectorizer'].build_preprocessor() then .build_tokenizer(), unigrams only",
            "source_bundle": BUNDLE_PATH.name,
        }, f)

    with open(LOSS_CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])
        writer.writeheader()
        writer.writerows(history)

    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [h["train_loss"] for h in history], label="train loss")
    ax.plot(epochs, [h["val_loss"] for h in history], linestyle="--", label="validation loss")
    ax.axvline(best_epoch, linestyle=":", color="gray", label=f"best/kept epoch {best_epoch}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"Model C v2 (patience {cfg['patience']}, stopped at {history[-1]['epoch']}, T={temp:.2f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(LOSS_PNG_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved {MODEL_PATH.relative_to(ROOT)}, {VOCAB_PATH.relative_to(ROOT)}, {LOSS_CSV_PATH.relative_to(ROOT)}, {LOSS_PNG_PATH.relative_to(ROOT)}")


def load_saved():
    """Load saved neural_v1 checkpoint, vocabulary, intent map, and operating thresholds."""
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    vocab_data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    preprocess, tokenize, _ = _load_tokenizer()

    cfg = ckpt["config"]
    model = Net(
        cfg["kind"],
        ckpt["vocab_size"],
        ckpt["n_classes"],
        cfg["embed_dim"],
        cfg["hidden"],
        cfg["dropout"],
        cfg.get("embed_dropout", 0.0),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with open(INTENT_MAP, "r", encoding="utf-8-sig", newline="") as f:
        intent_to_queue = {r["intent"]: r["queue"] for r in csv.DictReader(f)}

    matrix = np.zeros((len(ckpt["classes"]), len(QUEUES)), dtype=float)
    for j, c in enumerate(ckpt["classes"]):
        matrix[j, QUEUES.index(intent_to_queue[c])] = 1.0

    return {
        "model": model,
        "temperature": float(ckpt.get("temperature", 1.0)),
        "words": vocab_data["words"],
        "matrix": matrix,
        "thresholds": policy["thresholds"],
        "fraud_guard": policy.get("fraud_guard"),
        "fraud_auto": policy.get("fraud_auto"),
        "preprocess": preprocess,
        "tokenize": tokenize,
    }


def route_message(text, state):
    """Route one message using the saved neural model. Empty or unknown text -> HUMAN."""
    ids, has_known = encode_text(text, state["words"], state["preprocess"], state["tokenize"])
    if not has_known:
        return HUMAN, 0.0

    x = torch.tensor([ids], dtype=torch.long)
    lens = torch.tensor([len(ids)], dtype=torch.long)
    with torch.no_grad():
        logits = state["model"](x, lens) / state["temperature"]
        probs = F.softmax(logits, dim=1).numpy()

    qprobs = (probs @ state["matrix"])[0]
    best_idx = int(qprobs.argmax())
    best_q = QUEUES[best_idx]
    conf = float(qprobs[best_idx])
    fraud_p = float(qprobs[QUEUES.index("FRAUD")])

    cuts = state["thresholds"]
    cut = cuts[best_q] if isinstance(cuts, dict) else float(cuts)
    fraud_auto = state.get("fraud_auto")
    fraud_guard = state.get("fraud_guard")

    if fraud_auto is not None and fraud_p >= fraud_auto:
        return "FRAUD", fraud_p
    if fraud_guard is not None and best_q != "FRAUD" and fraud_p >= fraud_guard:
        return HUMAN, conf
    if conf < cut:
        return HUMAN, conf
    return best_q, conf


def route_file(in_path, out_path, state, text_col="text"):
    """Write id,queue,confidence predictions for every row of in_path."""
    with open(in_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and text_col not in rows[0] and "raw_text" in rows[0]:
        text_col = "raw_text"

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "queue", "confidence"])
        for r in rows:
            q, conf = route_message(r.get(text_col, ""), state)
            writer.writerow([r["id"], q, f"{conf:.6f}"])
    print(f"Wrote {len(rows)} predictions to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Train or run inference with neural_v1.")
    parser.add_argument("--train", action="store_true", help="Train Model C v2 and save models/neural_v1.* and results/neural_v1_loss.*")
    parser.add_argument("--file", type=Path, help="Input CSV file to route with saved neural_v1.")
    parser.add_argument("--out", type=Path, help="Output predictions CSV path (with --file).")
    parser.add_argument("--text-col", default="text", help="Text column name in --file (default: text).")
    parser.add_argument("--message", help="Route one customer message from the command line.")
    args = parser.parse_args()

    if args.train:
        train_and_save()
        return

    state = load_saved()
    if args.file:
        if not args.out:
            sys.exit("STOP: --out is required when --file is given.")
        route_file(args.file, args.out, state, text_col=args.text_col)
    elif args.message is not None:
        q, conf = route_message(args.message, state)
        print(f"{q}  (confidence {conf:.4f})")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
