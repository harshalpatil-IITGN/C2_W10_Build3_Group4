# W14 — prediction, written before the run

Written before `src/one_change.py` was run. Do not edit after the run; the result goes in DEC-004.

## Pricing the tags (30 most confident misroutes, `docs/ERROR_SHEET.csv`)

Every row below cost Rs 40 on validation, because the selected policy missed no fraud. So price comes from count × Rs 40 plus which client term the cause puts at risk.

| Tag | Rows | Rs on validation | Client term at risk | Can we act this week? |
|---|---|---|---|---|
| two_queues | 14 | 560 | misroute rate only | No. The gold labels themselves are ambiguous (three "currencies" messages with opposite gold). Fix is a change request, not a model change |
| other | 6 | 240 | misroute rate | Partly. Four of the six are the fraud rule firing on non-fraud text ("phone", "lost or stolen" in a fee question) |
| oos_as_banking | 5 | 200 | **out-of-scope term** (5 of 100 now; limit 30 of 300 on the frozen test) | **Yes.** `data/oos_train.csv` (100 messages) is unused by the selected model |
| the other five tags | 5 | 200 | misroute rate | No; one row each |

Not on the sheet, and the most expensive exposure: 13 of 159 fraud messages score P(FRAUD) below the 0.20 guard and are kept safe only because their top queue stays under 0.45 (closest: 0.426, 0.421, 0.406). One leak costs Rs 2,040. No validation misroute shows this cause yet, so it cannot be the target of a tag-driven change; it is recorded as the open risk (`results/val/fraud_auc.json`).

## The one change

Add `OUT_OF_SCOPE` as a 78th training class using `data/oos_train.csv`, and send a message to HUMAN when P(OUT_OF_SCOPE) is at least its top queue probability. This check runs first, then the existing fraud rule (0.20 / 0.25) and the 0.45 cut-off, unchanged. Chosen because oos_as_banking is the only tag that is both tied to a client term and fixable with data we already hold, and its rows include the single most confident error (0.889), which no cut-off can remove.

## Predicted numbers (reference: `results/val/fraud_two_cutoffs.json`)

| Number | Now | Predicted |
|---|---|---|
| Out-of-scope auto-routed | 5 of 100 | **2 to 3 of 100** |
| Fraud sent to a wrong queue | 0 | 0 (risk: 1, if OOS mass lifts a non-fraud top queue for a fraud message) |
| Misroutes | 33 | 29 to 31 |
| Handed to a person | 350 | 360 to 370 (some in-scope messages lost to the OOS class) |
| Cost per 1,000 | Rs 2,634 | Rs 2,620 to 2,680 (roughly flat) |

## Adoption rule, fixed now

Adopt only if out-of-scope auto-routes fall, fraud sent to a wrong queue stays 0, all five terms pass, and cost rises by no more than Rs 50 per 1,000.
