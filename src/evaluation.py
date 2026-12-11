"""Score the four models saved by neural.py: routing policies, result files, cost chart, precision/recall/F1.

Run:  python src/evaluation.py    (after python src/neural.py)

Generated from src/neural.ipynb.
"""
import importlib.util
import json
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, recall_score

# importing neural loads the data and defines the models; it does not train
from neural import (ACCEPT_PY, ALL_MODELS, COLS, MODELS, Q, QUEUES, RESULTS, ROOT, RUNS, TRAIN_CSV, VAL_CSV,
                    X_train, X_val, Net, classes, encode, get_run, overlap, predict_logits, val, y_train, y_val)


# ------------------------------------------------------------------------------
# Scoring and routing
# ------------------------------------------------------------------------------
spec = importlib.util.spec_from_file_location('accept', ACCEPT_PY)   # the client's own scoring code
accept = importlib.util.module_from_spec(spec)
spec.loader.exec_module(accept)

X_score = [torch.tensor(encode(t)) for t in val.raw_text]   # all 2,096 validation messages, out-of-scope ones included
SCORE_IDS = val.id.values
gold = dict(zip(val.id, val.queue))
GRID = sorted({0.0, 0.97, 0.99} | {round(float(t), 2) for t in np.arange(0.05, 1.0, 0.05)})
GUARDS = [None] + [round(float(g), 2) for g in np.arange(0.05, 0.55, 0.05)]


def predict_probs(run, X):
    return F.softmax(predict_logits(run['model'], X) / run['T'], 1).numpy()


def route(qp, cut, guard=None, auto=None):
    # most likely queue, or HUMAN when its probability is below the cut-off (one number, or a dict per queue).
    # guard: a message that is not going to FRAUD but has P(FRAUD) >= guard goes to HUMAN.
    # auto:  a message with P(FRAUD) >= auto goes to FRAUD, whatever else applies.
    pred = np.array(COLS)[qp.argmax(1)]
    conf = qp.max(1)
    fraud_p = qp[:, QUEUES.index('FRAUD')]
    cuts = np.array([cut.get(q, 0.0) for q in pred]) if isinstance(cut, dict) else cut
    out = np.where(conf < cuts, 'HUMAN', pred)
    if guard is not None:
        out = np.where((pred != 'FRAUD') & (fraud_p >= guard), 'HUMAN', out)
    if auto is not None:
        out = np.where(fraud_p >= auto, 'FRAUD', out)
    return out, conf


def score(qp, cut, guard=None, auto=None):
    pred, _ = route(qp, cut, guard, auto)
    m = accept.metrics(gold, dict(zip(SCORE_IDS, pred)))
    m['failed'] = sum(v[3] is False for v in accept.verdicts(m))    # client terms missed (0 = all pass)
    return m


def accuracy_report(probs, qp):
    gold_i, gold_q = val.intent.values, val.queue.values
    in_scope = gold_q != 'OUT_OF_SCOPE'
    pred_i = np.array(classes)[probs.argmax(1)]
    pred_q = np.array(QUEUES + ['OUT_OF_SCOPE'])[qp.argmax(1)]    # HUMAN column = predicted out of scope
    recall = pd.Series({c: (pred_i[gold_i == c] == c).mean() for c in classes if (gold_i == c).any()})
    acc, qacc = (pred_i == gold_i).mean(), (pred_q[in_scope] == gold_q[in_scope]).mean()
    print('78-way accuracy {:.2%}   macro recall {:.2%}   queue accuracy (no cut-off) {:.2%}   (queue accuracy on {} in-scope messages)'.format(
        acc, recall.mean(), qacc, in_scope.sum()))
    print('weakest intents:', ', '.join('{} {:.0%}'.format(c, r) for c, r in recall.sort_values()[:8].items()))
    print('recall by queue:', '  '.join('{} {:.1%}'.format(q, (pred_q[gold_q == q] == q).mean()) for q in QUEUES))
    return acc, qacc

def summarize(m):
    return {'auto %': 100. * m['auto'] / m['n'],
            'misroutes': m['mis'],
            'misroute % of auto': 100. * m['mis'] / m['auto'] if m['auto'] else 0.,
            'fraud missed': '{} of {}'.format(m['fraud_missed'], m['fraud']),
            'OOS auto-routed': '{} of {}'.format(m['oos_auto'], m['oos']),
            'cost per 1000': m['cost'],
            'terms failed': m['failed']}


def cost_key(m):
    return (m['failed'], m['cost'])


def plot_cost(sweeps, title, save_to=None, best_t=None):
    plt.figure(figsize=(8, 4.5))
    for label, sweep in sweeps.items():
        plt.plot([r['threshold'] for r in sweep], [r['cost'] for r in sweep], marker='o', markersize=3, label=label)
    plt.axhline(accept.MAX_COST_PER_1000, ls='--', c='gray', label='client ceiling Rs {:,}'.format(accept.MAX_COST_PER_1000))
    if best_t is not None:
        plt.axvline(best_t, ls=':', c='gray', label='best single cut-off {}'.format(best_t))
    plt.ylim(0, 2.5 * accept.MAX_COST_PER_1000)
    plt.xlabel('confidence cut-off (below it, the message goes to a person)')
    plt.ylabel('cost per 1,000 messages (Rs)')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_to:
        plt.savefig(save_to, dpi=150)
    plt.close()


def search_policies(qp, guards=GUARDS, autos=(None,)):
    # 1) one global cut-off
    sweep = [dict(threshold=t, **score(qp, t)) for t in GRID]
    best_t = min(sweep, key=cost_key)['threshold']

    # 2) one cut-off per queue: change one queue at a time, keep the change if it fails fewer terms or costs less
    cuts = dict.fromkeys(QUEUES, best_t)
    best = cost_key(score(qp, cuts))
    for _ in range(3):
        improved = False
        for q in QUEUES:
            for t in GRID:
                trial = cuts.copy()
                trial[q] = t
                k = cost_key(score(qp, trial))
                if k < best:
                    best, cuts, improved = k, trial, True
        if not improved:
            break

    # 3) fraud guard (and fraud_auto) on top of the per-queue cut-offs
    pairs = [(g, a) for g in guards for a in autos if g is None or a is None or g <= a]
    guard, auto = min(pairs, key=lambda ga: cost_key(score(qp, cuts, *ga)))

    label4 = 'per-queue cut-offs + fraud guard {}'.format(guard) + (', fraud auto {}'.format(auto) if auto is not None else '')
    alts = {'1': ('no cut-off (auto-route everything)', 0.0, None, None),
            '2': ('one global cut-off {}'.format(best_t), best_t, None, None),
            '3': ('per-queue cut-offs', cuts, None, None),
            '4': (label4, cuts, guard, auto)}
    alts = {k: dict(label=l, thresholds=t, fraud_guard=g, fraud_auto=a, metrics=score(qp, t, g, a))
            for k, (l, t, g, a) in alts.items()}
    chosen = min(alts, key=lambda k: cost_key(alts[k]['metrics']))
    table = pd.DataFrame.from_dict({k + ' ' + a['label']: summarize(a['metrics']) for k, a in alts.items()}, orient='index')
    return dict(sweep=sweep, best_t=best_t, alternatives=alts, chosen=chosen, table=table.round(1))


def write_results(name, run, qp, res, chosen):
    # writes results/val/<name>.csv, scores it with client/accept.py (-> <name>.json), and saves <name>_policy.json
    alt = res['alternatives'][chosen]
    pred, conf = route(qp, alt['thresholds'], alt['fraud_guard'], alt['fraud_auto'])
    (RESULTS / 'val').mkdir(parents=True, exist_ok=True)
    pred_csv = RESULTS / 'val' / (name + '.csv')
    pd.DataFrame({'id': SCORE_IDS, 'queue': pred, 'confidence': conf}).to_csv(pred_csv, index=False, float_format='%.6f')

    p = subprocess.run([sys.executable, str(ACCEPT_PY), 'score', '--gold', str(VAL_CSV), '--pred', str(pred_csv),
                        '--out', str(RESULTS / 'val' / (name + '.json'))], cwd=ROOT, capture_output=True, text=True)
    print(p.stdout)
    if p.returncode != 0:
        raise RuntimeError('client/accept.py score failed:\n' + p.stderr)

    policy = dict(model=run['cfg']['kind'], run_id=run['id'], config=run['cfg'], best_epoch=run['best_epoch'],
                  temperature=run['T'],
                  train_file=str(TRAIN_CSV.relative_to(ROOT)), val_file=str(VAL_CSV.relative_to(ROOT)),
                  test_overlap_rows_excluded=len(overlap), chosen=chosen, alternatives=res['alternatives'],
                  chosen_on=str(VAL_CSV.relative_to(ROOT)) + ' only; frozen test, field A and field B not used')
    with open(RESULTS / 'val' / (name + '_policy.json'), 'w') as f:
        json.dump(policy, f, indent=2)
    print('wrote results/val/{0}.csv, {0}.json and {0}_policy.json'.format(name))


def load_runs():
    # reads the four models saved by neural.py into RUNS, so get_run() finds them and nothing is trained again
    RUNS.clear()
    for label, cfg in ALL_MODELS.items():
        path = MODELS / 'neural_{}.pt'.format(label.lower())
        if not path.exists():
            raise SystemExit('{} not found: run python src/neural.py first'.format(path))
        saved = torch.load(path, weights_only=True)
        if saved['config'] != cfg or saved['classes'] != classes:
            raise SystemExit('{} does not match the settings or data in neural.py: run python src/neural.py again'.format(path))
        model = Net(**cfg)
        model.load_state_dict(saved['state_dict'])
        RUNS.append(dict(id=len(RUNS), cfg=dict(cfg), model=model, T=saved['temperature'],
                         best_epoch=saved['best_epoch'], val_loss=saved['best_val_loss']))


def prf_report(probs, y):
    y = y.numpy()
    pred = probs.argmax(1)
    gold_q, pred_q = Q.argmax(1)[y], (probs @ Q).argmax(1)
    row = {'accuracy': accuracy_score(y, pred)}
    for avg in ['macro', 'weighted']:
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=np.unique(y), average=avg, zero_division=0)
        row['P ' + avg], row['R ' + avg], row['F1 ' + avg] = p, r, f
    p, r, f, _ = precision_recall_fscore_support(gold_q, pred_q, labels=np.unique(gold_q), average='macro', zero_division=0)
    row['queue acc'], row['queue P'], row['queue R'], row['queue F1'] = accuracy_score(gold_q, pred_q), p, r, f
    row.update(zip([q + ' R' for q in COLS],
                   recall_score(gold_q, pred_q, labels=range(len(COLS)), average=None, zero_division=0)))
    return row


def score_models():
    SUMMARY, SWEEPS = [], {}
    for label, cfg in ALL_MODELS.items():
        print('=' * 100)
        print('Model', label)
        run = get_run(cfg)
        probs = predict_probs(run, X_score)
        qp = probs @ Q
        acc, qacc = accuracy_report(probs, qp)
        res = search_policies(qp)
        print(res['table'].to_string())
        print('chosen:', res['chosen'], '-', res['alternatives'][res['chosen']]['label'])
        write_results('neural_' + label.lower(), run, qp, res, res['chosen'])

        if label == 'C':    # the submitted model: also written as results/val/neural.*, with fraud_auto searched too
            final = search_policies(qp,
                                    guards=[None] + [round(float(g), 2) for g in np.arange(0.05, 0.40, 0.05)],
                                    autos=[None] + [round(float(a), 2) for a in np.arange(0.15, 0.55, 0.05)])
            print('submitted policy:', final['chosen'], '-', final['alternatives'][final['chosen']]['label'])
            write_results('neural', run, qp, final, final['chosen'])

        SWEEPS['model ' + label] = res['sweep']
        SUMMARY.append(dict(model=label, params=sum(p.numel() for p in run['model'].parameters()),
                            best_epoch=run['best_epoch'], val_loss=run['val_loss'], intent_acc=acc, queue_acc=qacc,
                            no_cutoff_cost=res['alternatives']['1']['metrics']['cost'], chosen=res['chosen'],
                            **summarize(res['alternatives'][res['chosen']]['metrics'])))

    print(pd.DataFrame(SUMMARY).set_index('model').round(3).to_string())
    plot_cost(SWEEPS, 'All models: cost against one global cut-off (validation)', save_to=RESULTS / 'neural_models_tradeoff.png')


def precision_recall_report():
    PROBS = {}
    for label, cfg in ALL_MODELS.items():
        run = get_run(cfg)
        PROBS[label] = {'train': predict_probs(run, X_train), 'validation': predict_probs(run, X_val)}

    report = pd.DataFrame([dict(model=label, split=split, **prf_report(p[split], y))
                           for label, p in PROBS.items()
                           for split, y in [('train', y_train), ('validation', y_val)]]).set_index(['model', 'split'])
    queue_cols = [q + ' R' for q in COLS]
    print((100 * report.drop(columns=queue_cols)).round(1).to_string())

    gap = report.xs('train', level='split') - report.xs('validation', level='split')
    print('train minus validation, in points')
    print((100 * gap[['accuracy', 'F1 macro', 'queue acc']]).round(1).to_string())

    print('recall by queue')
    print((100 * report[queue_cols]).round(1).to_string())


if __name__ == '__main__':
    load_runs()
    score_models()
    precision_recall_report()
