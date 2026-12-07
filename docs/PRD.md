# Product requirements: support inbox triage for the bank

One page when filled. Each section follows a letter of TRIAGE. Sections T and R are drafted by the Product and Field Owner for the team to correct together; sections I, scope, success measures and G are owned by the Product and Field Owner. Section A is a plan until Tuesday's numbers exist.

| Owner | Reviewed by | Version and date | Pull request |
|---|---|---|---|
| Product and Field Owner | <two teammates, fill at review> | v1, Mon 7 Dec | <#n> |

## T: Task. The problem in the client's money

Today every message in the support inbox is read by a person, which the bank's cost model prices at Rs 12 per message: **Rs 12,000 per 1,000 messages**, paid by the operations team in agent time, and paid again by customers when a stolen-card message waits behind a queue. Our system takes one decision per message: send it to one of seven queues (FRAUD, CARDS, CHARGES, TRANSFERS, TOPUPS, ACCOUNT, CASH), or hand it to a person (HUMAN). All rupee figures (Rs 12 per human-handled message, Rs 40 per misroute, Rs 2,000 extra per fraud message in a wrong queue) are the bank's illustrative cost model from `client/accept.py`, invented for teaching.

**Users and their journey.**

- Customer: writes the message, wants it solved without being passed around.
- Triage system (ours): reads the message, picks a queue or HUMAN.
- Queue agents (six non-fraud queues): receive auto-routed messages; re-route a wrong one at Rs 40.
- Fraud desk: freezes cards within minutes; must never receive a fraud message late.
- Triage agent (person): reads HUMAN messages and routes them by hand at Rs 12.
- Operations lead: owns the cost and the five acceptance terms.

```mermaid
flowchart LR
  A[Customer message arrives] --> B{Empty, or not about banking?}
  B -- yes --> H[HUMAN: triage agent reads it]
  B -- no --> C{Model confident enough?}
  C -- no --> H
  C -- yes --> D{Looks like fraud?}
  D -- yes --> F[FRAUD queue: fraud desk freezes card]
  D -- no --> Q[One of six queues: queue agent]
  Q --> R{Queue agent: right queue?}
  R -- no --> X[Agent re-routes, Rs 40]
  R -- yes --> Z[Solved]
  H --> Z
  F --> Z
```

## R: Risk. What each wrong call costs

| Wrong call | Who is hurt, and how | Cost in the client's model | Cost the model leaves out |
|---|---|---|---|
| A fraud message routed to a non-fraud queue | Customer: card stays live while someone else spends. Fraud desk: acts late. | Rs 40 + Rs 2,000 = Rs 2,040 (vs Rs 12 if a person reads it) | The fraudulent amount itself, refunds, chargebacks, complaints to the regulator, loss of trust. |
| A misroute between two ordinary queues | Customer waits longer. Queue agent loses time re-routing. | Rs 40 | The customer's extra wait, repeat contacts, a lower satisfaction score. |
| An out-of-scope message auto-routed | A queue agent reads a message that is not a banking request. | Rs 40 (counted as a misroute) | Agent frustration, and the inbox looks broken to the customer if a canned reply goes out. |
| A clear banking message handed to a person | Triage agent reads what a model could have routed. | Rs 12 | Nothing else: this is the safe error. It is only costly in volume, and the 70% auto-route floor caps it. |

**What these costs imply for the system (our arithmetic, not the client's):**

- Auto-routing beats a person only when the chance of being right exceeds 70%: expected cost of auto-routing is Rs 40 x P(wrong), against Rs 12 for a person, so break-even is P(wrong) = 30%.
- For fraud the break-even is far stricter: Rs 2,040 x P(wrong queue) must stay under Rs 12, so P(wrong) under about 0.6%. Anything that might be fraud and is not near-certain goes to HUMAN or FRAUD, never to another queue.
- At exactly the client's limits (70% auto-routed, 3% misroutes) the cost is about 0.30 x 12 + 0.70 x 0.03 x 40 = Rs 4.44 per message, about Rs 4,440 per 1,000, before fraud misses. The Rs 12,000 ceiling is therefore loose; the other four terms are the binding ones. See `docs/COST_MODEL.md`.

## I: Inputs. What you have and what you lack

Figures below come from `docs/DATA_AUDIT.md`. That file is still open (Data and Evaluation Owner, due tonight), so counts are marked open and must be filled from it before this PRD is merged.

- **What the data is.** Banking77 (77 customer-service intents, mapped to our seven queues by the official `client/intent_to_queue.csv`) for training and validation, and CLINC150 for out-of-scope messages. Both are public, English, CC BY licensed, written by crowd workers, not by this bank's customers. Row counts: open (DATA_AUDIT section 1).
- **Biggest weakness for an Indian bank.** The messages contain no UPI, IMPS, NEFT, RTGS, Aadhaar, PAN, "KYC" in Indian usage, rupee amounts in lakh or crore, Hinglish or code-mixed text, or SMS-style spelling. A model scoring well on validation may still fail on how Indian customers actually write. How often these terms appear in training: open (DATA_AUDIT section 7).
- **How field sample B tests it.** Field sample B is messages written for this project by people outside the team, in their own words, covering the gaps above, with two independent labels per message (`label_1`, `label_2`). We read the result as: if the share auto-routed or the fraud-missed rate on B is clearly worse than on validation, the validation numbers do not carry over to the bank's real inbox, whatever the frozen test says.

## Scope and non-goals

- In scope: one decision per message (queue or HUMAN) for English-language banking messages; a baseline and a neural model compared on the bank's five terms; a predict command that sends empty or non-banking input to HUMAN; a recommendation to ship or not, in rupees.
- Not in scope this week:
  - Replying to the customer or drafting a response. We only choose the queue.
  - Hindi, Hinglish or other languages as a supported feature. We measure how badly they fail in field sample B but do not train for them.
  - Live integration with the bank's ticketing system (Freshdesk), real-time serving, or monitoring.
  - Changing the official intent-to-queue map. Disagreements go through a `change-request` issue and never change our scores.
  - Multi-label routing (one message to two queues). A message that fits more than one queue is labelled with the queue that must act first, FRAUD winning every tie.

## Success measures linked to the client terms

Validation targets are proposed rates, because the validation size is not yet known (DE commits the split tonight). Counts are fixed once `data/splits/val.csv` exists and recorded here by the Product and Field Owner. Scores come only from `client/accept.py`.

| Client term | How we measure it | Client limit (frozen test) | Our target on validation, with margin | Evidence file |
|---|---|---|---|---|
| Fraud messages auto-routed to a wrong queue | `client/accept.py score`, `fraud_missed` / `fraud` | at most 4 of 240 (1.7%) | at most 1.0% of validation fraud messages; any model above 1.7% is eliminated | `results/val/<system>.json` |
| Out-of-scope messages auto-routed | same, `oos_auto` / `oos` | at most 30 of 300 (10%) | at most 7% | `results/val/<system>.json` |
| Misroutes among auto-routed messages | same, `mis` / `auto` | at most 3% | at most 2.2% | `results/val/<system>.json` |
| Messages auto-routed | same, `auto` / `n` | at least 70% | at least 74% | `results/val/<system>.json` |
| Cost per 1,000 messages | same, `cost` | below Rs 12,000 | below Rs 9,000 (fraud misses dominate it, so this is the term to watch if fraud is missed) | `results/val/<system>.json` |

Our validation target is stricter than the client's limit because we tune on validation, so validation is optimistic, and the frozen test is read once with no second chance; a result that only just passes validation is a coin flip on the frozen test. Field sample A and B are scored apart from these targets and reported separately, never mixed in.

## A: Alternatives. Eliminated one at a time, with a number

The deciding numbers do not exist yet. This table is the plan; each "deciding number" is filled from a results file when it exists, and no option is marked eliminated before then.

| Option | What it is | Evidence for | Evidence against | The deciding number | Verdict and date |
|---|---|---|---|---|---|
| Send everything to a person | Today's process | Zero misroutes, zero fraud missed | Costs the full Rs 12,000 per 1,000 and fails the 70% auto-route term by construction (0% auto) | 0% auto-routed vs 70% floor (arithmetic, no file needed) | Eliminated, Mon 7 Dec |
| Keyword router (the client's) | Ordered rules in `client/keyword_rules.csv`, first match wins | Cheap, explainable, already running | Unknown until scored: the client's first claim is what we are testing | <auto-routed %, misroute %, fraud missed on `results/val/keyword.json`> | Pending, Mon 7 Dec gate |
| TF-IDF plus logistic regression | Linear model on word counts, with a confidence threshold | Fast, cheap, easy to tune a threshold | <open>: may confuse queues that share vocabulary | <`results/val/baseline.json`> | Pending, Tue 8 Dec |
| PyTorch classifier | Small neural network | Can use word order | <open>: more tuning, risk of overfitting a small dataset | <`results/val/neural.json`> | Pending, Wed 9 Dec |

## G: Guardrails. When the system refuses and hands over

Every row is a rule in `src/predict.py` with a test that proves it fires (tests live in `tests/` or as commands in the README; the Product and Field Owner writes them on Thursday).

| Condition | Result | Test that proves the rule fires |
|---|---|---|
| Empty or whitespace-only message | HUMAN | `predict ""` and `predict "   "` print HUMAN |
| Not about banking ("will it rain in Goa", "good dinner place") | HUMAN | three out-of-scope examples from `data/oos_val.csv` print HUMAN |
| Nonsense or too few letters ("asdf qwer", "????", a single character) | HUMAN | `predict "asdf"` and `predict "???"` print HUMAN |
| Model confidence below the validation-chosen threshold | HUMAN | a known ambiguous validation message prints HUMAN |
| Possible fraud signal with FRAUD not the confident top class | HUMAN, never another queue | a stolen-card message that scores below threshold prints HUMAN, not CARDS |
| Unknown or unsupported language (no matching vocabulary) | HUMAN | a Hindi-script message prints HUMAN |
| Any internal error loading the model or reading input | HUMAN, error logged | rename the model file; `predict "hello"` prints HUMAN, not a stack trace |

## E: Evidence that would change the decision

Written before results exist. Any one of these means we do not recommend shipping a system, even if the other four terms pass.

1. **Fraud missed above the client limit.** More than 4 of 240 on the frozen test, or above 1.7% on validation, for the recommended system. Measured on `results/val/*.json` first. Client term: fraud auto-routed to a wrong queue.
2. **Field sample B collapses.** Auto-routed share on field sample B falls more than 15 points below validation, or any fraud message in B is auto-routed to a wrong queue. Client term: auto-routed and fraud. Data set: `results/field/b_*.json`. This would mean the data lacks the bank's real language.
3. **Labels cannot be trusted.** Agreement between the two labellers of field sample B is below kappa 0.6, or more than 10% of the 50-message training read (DATA_AUDIT section 6) is disagreed with. We would not trust any accuracy figure, and the PRD's success targets would need reopening. Data set: `data/field_b.csv`, `docs/DATA_AUDIT.md`.

## Risks to the project this week

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Outside people do not write field sample B messages in time | Medium | Cannot score B by Wed gate | Brief them Monday (`docs/FIELD_B_BRIEF.md`), set a Tue 8 Dec evening cut-off, accept a smaller sample and say so in the README | Product and Field Owner |
| Two labellers disagree widely on B | Medium | Weak ground truth | Rule 3 in `client/queues.md` (act-first queue, FRAUD wins), settle disagreements by discussion, report kappa | Product and Field Owner |
| Validation targets set before the split exists | Low | Counts change | Counts frozen the moment `val.csv` is committed | Product and Field Owner |
| Frozen test used for tuning | Low | Invalidates the result | No `accept.py test` run before Thu 10 Dec; PM checks `results/test_runs.log` | All |
| `src/predict.py` not ready for the demo | Medium | Cannot show D1 to D6 | Start it Wed once a saved model exists; guardrail tests written first | Product and Field Owner |
