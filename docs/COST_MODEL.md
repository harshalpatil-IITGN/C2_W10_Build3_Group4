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

## Still to do (Tue 8 Dec, Product and Field Owner)

Cost per 1,000 against the confidence threshold, computed from validation results written by `client/accept.py`, for the trade-off discussion with the Baseline Owner. No numbers belong here until `results/val/*.json` exist.
