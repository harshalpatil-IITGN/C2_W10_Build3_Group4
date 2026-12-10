"""Train the four neural models (A to D), plot their loss curves and save them to models/.

Run:  python src/neural.py
Then: python src/evaluation.py

Generated from src/neural.ipynb.
"""
import copy
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')    # scripts save charts to files instead of showing them
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', None)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'wordcloud'
TRAIN_CSV = DATA / 'with_sl_train.csv'
VAL_CSV = DATA / 'with_sl_val.csv'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'
ACCEPT_PY = ROOT / 'client' / 'accept.py'

QUEUES = ['FRAUD', 'CARDS', 'CHARGES', 'TRANSFERS', 'TOPUPS', 'ACCOUNT', 'CASH']
SEED = 42


# ------------------------------------------------------------------------------
# Load the data
# ------------------------------------------------------------------------------
train = pd.read_csv(TRAIN_CSV, keep_default_na=False)
val = pd.read_csv(VAL_CSV, keep_default_na=False)

overlap = pd.read_csv(DATA / 'train_exclusions_test_overlap.csv', keep_default_na=False)
train = train[~train.id.isin(overlap.id)].reset_index(drop=True)
val_lab = val                                       # every validation message has a label, OUT_OF_SCOPE included

print('train:', train.shape, '  validation:', val.shape, ' of which labelled:', val_lab.shape)


# ------------------------------------------------------------------------------
# Tokenizer: reuse the baseline's TF-IDF vocabulary
# ------------------------------------------------------------------------------
vectorizer = joblib.load(MODELS / 'tfidf_logreg_bundle.joblib')['vectorizer']
tokenize = vectorizer.build_tokenizer()
preprocess = vectorizer.build_preprocessor()

PAD, UNK = 0, 1
words = sorted(w for w in vectorizer.vocabulary_ if ' ' not in w)
word2id = {w: i + 2 for i, w in enumerate(words)}
VOCAB_SIZE = len(word2id) + 2


def encode(text):
    ids = [word2id.get(w, UNK) for w in tokenize(preprocess(text))]
    return ids or [UNK]


print('vocabulary: {} words (+ PAD, UNK)'.format(len(word2id)))


# ------------------------------------------------------------------------------
# Encode the messages
# ------------------------------------------------------------------------------
classes = sorted(train.intent.unique())      # 77 intents + OUT_OF_SCOPE
class2id = {c: i for i, c in enumerate(classes)}
N_CLASSES = len(classes)

X_train = [torch.tensor(encode(t)) for t in train.raw_text]
X_val = [torch.tensor(encode(t)) for t in val_lab.raw_text]
y_train = torch.tensor(train.intent.map(class2id).values)
y_val = torch.tensor(val_lab.intent.map(class2id).values)

# raw_text matches the vocabulary, so almost no word should be unknown (the stemmed 'text' column would give many)
unk_share = np.mean([w == UNK for x in X_train for w in x.tolist()])
print('{} classes, {} train / {} validation messages, unknown-word share {:.2%}'.format(
    N_CLASSES, len(X_train), len(X_val), unk_share))
assert unk_share < 0.05, 'too many unknown words: is the text column raw_text?'

intent_to_queue = pd.read_csv(ROOT / 'client' / 'intent_to_queue.csv').set_index('intent')['queue'].to_dict()
intent_to_queue['OUT_OF_SCOPE'] = 'HUMAN'    # a message predicted as out of scope goes to a person
COLS = QUEUES + ['HUMAN']
Q = np.zeros((N_CLASSES, len(COLS)))         # intent probabilities @ Q = queue probabilities
for i, c in enumerate(classes):
    Q[i, COLS.index(intent_to_queue[c])] = 1

FRAUD_MASK = torch.tensor([intent_to_queue[c] == 'FRAUD' for c in classes])
print('FRAUD intents: {} of {} ({} training messages)'.format(
    int(FRAUD_MASK.sum()), N_CLASSES, int(FRAUD_MASK[y_train].sum())))


# ------------------------------------------------------------------------------
# Models
# ------------------------------------------------------------------------------
class Net(nn.Module):
    def __init__(self, kind, embed_dim=64, hidden=64, dropout=0.0, embed_dropout=0.0, **unused):
        super(Net, self).__init__()
        self.kind = kind
        self.embed = nn.Embedding(VOCAB_SIZE, embed_dim, padding_idx=PAD)
        self.embed_drop = nn.Dropout(embed_dropout)
        self.drop = nn.Dropout(dropout)
        if kind == 'A':
            self.head = nn.Linear(embed_dim, N_CLASSES)
        elif kind == 'B':
            self.lstm = nn.LSTM(embed_dim, N_CLASSES, batch_first=True)
        elif kind == 'C':
            self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True)
            self.head = nn.Linear(hidden, N_CLASSES)
        elif kind == 'D':
            self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True)
            self.head = nn.Linear(2 * hidden, N_CLASSES)
        else:
            raise ValueError('unknown model kind ' + kind)

    def forward(self, x, lengths):
        e = self.embed_drop(self.embed(x))
        mask = (x != PAD).unsqueeze(-1).float()
        if self.kind == 'A':
            return self.head((e * mask).sum(1) / lengths.unsqueeze(1))

        packed = pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False)
        out, (h, _) = self.lstm(packed)
        if self.kind == 'B':
            return h[-1]                                                # state at the real last word = logits
        if self.kind == 'C':
            return self.head(self.drop(h[-1]))

        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mean_pool = (out * mask).sum(1) / lengths.unsqueeze(1)
        max_pool = out.masked_fill(mask == 0, float('-inf')).max(1)[0]  # padding can never win the max
        return self.head(self.drop(torch.cat([max_pool, mean_pool], 1)))


# ------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------
def collate(batch):
    seqs, ys = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    return pad_sequence(seqs, batch_first=True, padding_value=PAD), lengths, torch.tensor(ys)


def predict_logits(model, X, batch_size=256):
    model.eval()
    # a DataLoader (not a plain loop) on purpose: each pass draws one number from torch's RNG, which keeps
    # the dropout masks, and so the results, identical to the earlier version of this notebook
    loader = DataLoader([(s, 0) for s in X], batch_size=batch_size, collate_fn=collate)
    with torch.no_grad():
        return torch.cat([model(x, lengths) for x, lengths, _ in loader])


def evaluate(model, X, y):
    logits = predict_logits(model, X)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def fit_temperature(model):
    # one number T > 0 that minimises validation NLL of logits / T. It never changes the predicted class.
    logits = predict_logits(model, X_val)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp().clamp(0.2, 5.0), y_val)
        loss.backward()
        return loss

    opt.step(closure)
    T = log_t.exp().clamp(0.2, 5.0).item()
    print('temperature T = {:.3f} (val NLL {:.4f} -> {:.4f})'.format(
        T, F.cross_entropy(logits, y_val).item(), F.cross_entropy(logits / T, y_val).item()))
    return T


def train_model(cfg, verbose=True):
    torch.manual_seed(cfg['seed'])
    gen = torch.Generator().manual_seed(cfg['seed'])
    loader = DataLoader(list(zip(X_train, y_train.tolist())), batch_size=cfg['batch_size'], shuffle=True,
                        collate_fn=collate, generator=gen)
    model = Net(**cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    weight = torch.where(FRAUD_MASK, float(cfg['fraud_weight']), 1.0)

    history, best_loss, bad = [], np.inf, 0
    for epoch in range(1, cfg['max_epochs'] + 1):
        model.train()
        for x, lengths, y in loader:
            opt.zero_grad()
            F.cross_entropy(model(x, lengths), y, weight=weight).backward()
            opt.step()

        train_loss, train_acc = evaluate(model, X_train, y_train)
        val_loss, val_acc = evaluate(model, X_val, y_val)
        history.append([epoch, train_loss, val_loss, train_acc, val_acc])
        if val_loss < best_loss - cfg['min_delta']:
            best_loss, best_epoch, best_state, bad = val_loss, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if verbose:
            print('epoch {:2d}  train loss {:.4f}  val loss {:.4f}  val acc {:.2%}  {}'.format(
                epoch, train_loss, val_loss, val_acc, '<- best' if bad == 0 else '(no improvement {})'.format(bad)))
        if bad >= cfg['patience']:
            break

    model.load_state_dict(best_state)
    T = fit_temperature(model) if cfg['calibrate'] and cfg['kind'] != 'B' else 1.0
    history = pd.DataFrame(history, columns=['epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc'])
    run = dict(id=len(RUNS), cfg=dict(cfg), model=model, T=T, history=history, best_epoch=best_epoch,
               val_loss=best_loss, val_acc=history.val_acc[best_epoch - 1], stopped=epoch)
    RUNS.append(run)
    print('run {}: model {} stopped at epoch {}, best epoch {} (val loss {:.4f}, val acc {:.2%})'.format(
        run['id'], cfg['kind'], epoch, best_epoch, best_loss, run['val_acc']))
    return run


def plot_run(run, save_to=None):
    h = run['history']
    plt.figure(figsize=(7, 4))
    plt.plot(h.epoch, h.train_loss, label='train loss')
    plt.plot(h.epoch, h.val_loss, label='validation loss')
    plt.axvline(run['best_epoch'], ls='--', c='gray', label='best epoch {}'.format(run['best_epoch']))
    plt.xlabel('epoch')
    plt.ylabel('cross-entropy loss')
    plt.title('run {}: model {}, stopped at epoch {}'.format(run['id'], run['cfg']['kind'], run['stopped']))
    plt.legend()
    plt.tight_layout()
    if save_to:
        plt.savefig(save_to, dpi=150)
    plt.close()


RUNS = []


# ------------------------------------------------------------------------------
# Model settings
# ------------------------------------------------------------------------------
SHARED = dict(lr=0.003, batch_size=64, max_epochs=60, patience=5, min_delta=0.0, seed=SEED)
ALL_MODELS = {
    'A': dict(kind='A', embed_dim=64, hidden=64, dropout=0.0, embed_dropout=0.0, fraud_weight=1.0, calibrate=True, **SHARED),
    'B': dict(kind='B', embed_dim=64, hidden=N_CLASSES, dropout=0.0, embed_dropout=0.0, fraud_weight=1.0, calibrate=False, **SHARED),
    'C': dict(kind='C', embed_dim=64, hidden=64, dropout=0.5, embed_dropout=0.25, fraud_weight=2.0, calibrate=True, **SHARED),
    'D': dict(kind='D', embed_dim=64, hidden=64, dropout=0.5, embed_dropout=0.3, fraud_weight=2.0, calibrate=True, **SHARED),
}


def get_run(cfg, verbose=False):
    # reuse a run already in RUNS with exactly these settings, otherwise train one
    for run in RUNS:
        if run['cfg'] == cfg:
            return run
    return train_model(cfg, verbose=verbose)


def save_run(run_id, tag, overwrite=False):
    run = RUNS[run_id]
    paths = [MODELS / 'neural_{}.pt'.format(tag), MODELS / 'neural_{}_vocab.json'.format(tag),
             RESULTS / 'neural_{}_loss.csv'.format(tag), RESULTS / 'neural_{}_loss.png'.format(tag)]
    if not overwrite and any(p.exists() for p in paths):
        raise FileExistsError('files for tag {!r} already exist: pick another tag or pass overwrite=True'.format(tag))
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    torch.save({'state_dict': run['model'].state_dict(), 'config': run['cfg'], 'vocab_size': VOCAB_SIZE,
                'n_classes': N_CLASSES, 'classes': classes, 'best_epoch': run['best_epoch'],
                'best_val_loss': run['val_loss'], 'temperature': run['T']}, paths[0])
    with open(paths[1], 'w') as f:
        json.dump({'pad_id': PAD, 'unk_id': UNK, 'words': word2id, 'classes': classes,
                   'tokenizer': "bundle['vectorizer'].build_preprocessor() then .build_tokenizer(), unigrams only",
                   'source_bundle': 'tfidf_logreg_bundle.joblib'}, f)
    run['history'].to_csv(paths[2], index=False)
    plot_run(run, save_to=paths[3])
    print('saved run {} as {}'.format(run_id, tag))


def main():
    # each panel has its own y-axis: B's loss cannot go below about 2.4
    for label, cfg in ALL_MODELS.items():
        print('=' * 100)
        print('Model', label)
        get_run(cfg, verbose=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, (label, cfg) in zip(axes.flat, ALL_MODELS.items()):
        run = get_run(cfg)
        h = run['history']
        ax.plot(h.epoch, h.train_loss, label='train loss')
        ax.plot(h.epoch, h.val_loss, label='validation loss')
        ax.axvline(run['best_epoch'], ls='--', c='gray', label='best epoch {}'.format(run['best_epoch']))
        ax.set_xlabel('epoch')
        ax.set_ylabel('cross-entropy loss')
        ax.set_title('run {}: model {}, stopped at epoch {}'.format(run['id'], label, run['stopped']))
        ax.legend()
    plt.tight_layout()
    RESULTS.mkdir(exist_ok=True)
    plt.savefig(RESULTS / 'neural_loss_curves.png', dpi=150)
    plt.close()

    runs = pd.DataFrame([dict(r['cfg'], best_epoch=r['best_epoch'], stopped=r['stopped'], val_loss=r['val_loss'], val_acc=r['val_acc'], T=r['T'])
                         for r in RUNS])
    print(runs.round(4).to_string())

    plt.figure(figsize=(8, 4.5))
    for r in RUNS:
        line, = plt.plot(r['history'].epoch, r['history'].val_loss, label='run {}: model {}'.format(r['id'], r['cfg']['kind']))
        plt.plot(r['best_epoch'], r['val_loss'], 'o', c=line.get_color())
    plt.xlabel('epoch')
    plt.ylabel('validation loss')
    plt.title('Validation loss, all runs (dot = best epoch)')
    plt.legend(fontsize=8)
    plt.savefig(RESULTS / 'neural_val_loss.png', dpi=150)
    plt.close()

    # save all four models for evaluation.py
    for label, cfg in ALL_MODELS.items():
        save_run(get_run(cfg)['id'], label.lower(), overwrite=True)


if __name__ == '__main__':
    main()
