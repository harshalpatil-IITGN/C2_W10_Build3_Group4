# Cost model

Source: constants in `client/accept.py` (illustrative figures from the bank's operations lead, invented for teaching). Cost per 1,000 messages is:

```
(misroutes x 40 + human-handled x 12 + fraud-missed x 2000) / n x 1000
```

A misroute is any auto-routed message whose queue differs from the gold label, so an out-of-scope message that is auto-routed counts as a misroute. A fraud message auto-routed to a non-fraud queue counts as both a misroute and a fraud miss.

## Per-message cost, by outcome

| Outcome | Rs |
|---|---|
| Auto-routed, correct | 0 |
| Handed to a person | 12 |
| Auto-routed, wrong queue | 40 |
| Fraud auto-routed to a wrong queue | 40 + 2,000 = 2,040 |

## Break-even rules

| Question | Rule | Result |
|---|---|---|
| When should a non-fraud message be auto-routed instead of handed over? | 40 x P(wrong) < 12 | P(wrong) < 30% |
| When should a possible-fraud message be auto-routed to a non-fraud queue? | 2,040 x P(wrong) < 12 | P(wrong) < about 0.6%, so effectively never |
| Cost at the client's limits (70% auto, 3% misroutes, no fraud miss) | 0.30 x 12 + 0.70 x 0.03 x 40 | about Rs 4.44 per message, Rs 4,440 per 1,000 |
| What one missed fraud message costs per 1,000 at n = 1,000 | 2,000 / 1,000 x 1,000 | Rs 2,000 per 1,000 for each one |

Reading: the Rs 12,000 ceiling is easy to beat on its own, but each fraud miss adds Rs 2,000 per 1,000 messages, so a few fraud misses can use up the cost term. Fraud and out-of-scope are the terms to defend.

## Cost against the confidence cut-off (validation, TF-IDF baseline)

![Cost per 1,000 messages by cut-off](../results/val/cost_chart.png)

Redraw with `python src/product_charts.py`.

| Setting | Cost per 1,000 | File |
|---|---|---|
| No cut-off | Rs 22,080 | `results/val/baseline.json` |
| One cut-off, 0.45 (cheapest single value) | Rs 3,584 | `results/val/threshold_0.45.json` |
| One cut-off, 0.95 | Rs 10,311 | `results/val/threshold_0.95.json` |
| One cut-off per queue | Rs 2,471 | `results/val/per_queue_thresholds.json` |
| 0.45 plus the two-cut-off fraud rule | Rs 2,634 | `results/val/fraud_two_cutoffs.json` |
| Same, with a "not banking" class (selected, DEC-005) | Rs 2,670 | `results/val/w14_oos78.json` |

The selected setup is not the cheapest: it pays Rs 199 more per 1,000 than per-queue cut-offs, for a fraud check that applies even when FRAUD is not the top queue and for a "not banking" check.

Reading: below 0.45 missed fraud drives the cost; above it the cost of handing messages to a person does.
