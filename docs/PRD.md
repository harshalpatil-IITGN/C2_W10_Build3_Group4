# Product requirements: support inbox triage for the bank

Each section follows a letter of TRIAGE. Figures marked *(invented)* come from the bank's cost model, which is invented for teaching.

| Owner | Reviewed by | Version and date | Pull request |
|---|---|---|---|
| Sharad (Product and Field Owner) | Harshal, Shivam | v3, Fri 11 Dec | #1 and later |

## T: Task. The problem in the client's money

About 40,000 messages reach the bank's inbox each week. A person reading and routing every message costs Rs 12 per message, which is Rs 12,000 per 1,000 messages *(invented)*; this is what the bank pays today to be safe. For every message our system takes one decision: send it to one of seven queues (FRAUD, CARDS, CHARGES, TRANSFERS, TOPUPS, ACCOUNT, CASH) or hand it to a person (HUMAN). The system pays off only if it cuts that Rs 12,000 without letting a fraud message wait in a queue that cannot freeze the card.

**Users and their journey.**

- Customer: writes one message and wants it handled quickly.
- Triage system: our model, which chooses a queue or HUMAN with a confidence.
- Triage agent: reads the messages handed to HUMAN and routes them by hand (Rs 12).
- Queue agents: handle their queue, and move a message that landed in the wrong queue (Rs 40).
- Fraud desk: the only team that can freeze a card, within minutes.
- Operations lead: owns the intent-to-queue map and decides on our change requests.

```mermaid
flowchart LR
  A[Customer message arrives] --> B{Empty or nonsense?}
  B -- yes --> H[HUMAN: person reads and routes, Rs 12]
  B -- no --> C{Model confidence at or above threshold?}
  C -- no --> H
  C -- yes --> D{Predicted queue}
  D -- FRAUD --> F[Fraud desk freezes card]
  D -- other queue --> Q[Queue agent handles it]
  Q --> E{Right queue?}
  E -- yes --> R[Resolved]
  E -- no --> M[Agent re-routes by hand, Rs 40]
  M --> X{Was it a fraud message?}
  X -- yes --> Z[Card stayed live while it waited, + Rs 2,000]
  X -- no --> R
```

## R: Risk. What each wrong call costs

| Wrong call | Who is hurt, and how | Cost in the client's model | Cost the model leaves out |
|---|---|---|---|
| A fraud message routed to a non-fraud queue | The customer, whose card stays live while the message waits; the bank, which carries the loss | Rs 40 + Rs 2,000 = Rs 2,040 *(invented)* | Money actually lost to the fraud, customer trust, regulatory exposure |
| A misroute between two ordinary queues | The customer waits longer; the queue agent spends time moving it | Rs 40 *(invented)* | Delay to the customer, which grows if nobody notices the misroute quickly |
| An out-of-scope message auto-routed to a queue | A queue agent reads something that is not banking | Rs 40, counted as a misroute *(invented)* | Queue clutter and agent time spent on the wrong kind of message |
| A clear banking message handed to a person | The triage agent spends time on an easy message | Rs 12 *(invented)* | The saving we failed to make; no harm to the customer |

The asymmetry drives every later decision (our arithmetic, see `docs/COST_MODEL.md`):

- An ordinary message is worth auto-routing only when the chance of a wrong queue is under 30% (Rs 40 x 30% = Rs 12).
- A possible fraud message may go to a non-fraud queue only if the chance that is wrong is under about 0.6% (Rs 2,040 x 0.6% = about Rs 12). When unsure about fraud, hand it over.
- At exactly the client's limits (70% auto-routed, 3% misroutes) and no fraud missed, the cost is about Rs 4,440 per 1,000, so the Rs 12,000 ceiling is loose until fraud messages are missed.

**The client's claims and how we test them.**

1. "About one message in five lands in the wrong queue." Settled by the keyword router's misroute rate on our validation set, scored by `client/accept.py`. A rate near 20% supports the claim; a very different rate means it was a guess.
2. "93% accuracy." Settled by the number of fraud messages auto-routed to a wrong queue on the frozen test (client limit 4 of 240), in `results/final/<system>.json`. If a system exceeds the limit, an accuracy figure does not make it safe to ship. Label quality, which limits what any accuracy figure means, is covered in the data audit, and we report all five client terms.
3. "Customers write like the dataset." Settled by the misroute rate among auto-routed messages on field sample B, in `results/field/b_<system>.json`, compared with the same system's rate on validation. More than double the validation rate counts against the claim. Field sample A (`results/field/a_<system>.json`) is a second check.

## I: Inputs. What you have and what you lack

- **What the data is:** Banking77, 10,003 training and 3,080 test messages across 77 intents (35 to 187 training messages per intent), mapped by the bank to seven queues with `client/intent_to_queue.csv`. Out-of-scope examples come from CLINC150. Both are public sets under open licences. Exact counts in our split: 7,987 training and 2,096 validation messages, the latter including 100 out-of-scope (`data/splits/`).
- **Biggest weakness for an Indian bank:** the messages were not written by this bank's customers, and the training labels contain some errors (Ying and Thomas 2022). Wording from Indian customers, such as rupee amounts, UPI, IMPS, NEFT and Hinglish phrasing, is likely missing. Of 13 terms we checked, including UPI, NEFT, IMPS, KYC, OTP and rupee, none appears even once in the training messages (`docs/DATA_AUDIT.md`, section 7).
- **How field sample B tests this:** we gather about 10 messages per team member from family, friends and other cohorts, each labelled twice by two members (`docs/FIELD_B_BRIEF.md`). We score them apart from the frozen test and report the agreement between the two labellers, so the gap between dataset wording and real wording becomes a number.

## Scope and non-goals

- **In scope:** route each message to one of seven queues or HUMAN; return a confidence; send empty or nonsense input to HUMAN; prove the result against the bank's five terms; a command the helpdesk can call with one message.
- **Not in scope this week:**
  - Auto-replies to customers.
  - Live integration with the bank's helpdesk, real-time serving, or monitoring.
  - Changing the bank's intent-to-queue map. We score against the official map and raise any disagreement as a change request with evidence.
  - Routing one message to two queues. We pick the queue that must act first, and possible fraud is FRAUD.
  - Hindi or Hinglish support, and any retraining on the bank's own history, which the client says is unusable because the router produced its labels.

## Success measures linked to the client terms

| Client term | How we measure it | Our target on validation, with margin | Evidence file |
|---|---|---|---|
| Fraud messages auto-routed to a wrong queue | `client/accept.py` | at most 2 of 240-equivalent (client limit 4 of 240) *(met on validation)* | `results/val/*.json` |
| Out-of-scope messages auto-routed | `client/accept.py` | at most 20 of 300-equivalent (client limit 30 of 300) *(met on validation)* | `results/val/*.json` |
| Misroutes among auto-routed messages | `client/accept.py` | at most 2.5% (client limit 3%) *(met on validation)* | `results/val/*.json` |
| Messages auto-routed | `client/accept.py` | at least 75% (client limit 70%) *(met on validation)* | `results/val/*.json` |
| Cost per 1,000 messages | `client/accept.py` | below Rs 9,000 (client limit below Rs 12,000) *(met on validation)* | `results/val/*.json` |

Our validation targets are stricter than the client's limits because we tune on validation and the frozen test is a different sample of messages, so a system that only just passes on validation can fail there. Checked on 11 Dec against the selected setup (`results/val/w14_oos78.json`): fraud sent to a wrong queue 0 of 159; out-of-scope auto-routed 3 of 100; misroutes 1.8%; auto-routed 82.7%; cost Rs 2,670 per 1,000. All five targets are met on validation. On the frozen test, run on 11 Dec, the same setup passes all five client terms and also meets all five of our stricter targets (`results/final/baseline.json`): 1 of 240 fraud messages to a wrong queue, 14 of 300 out-of-scope auto-routed, 1.7% misroutes, 80.8% auto-routed, Rs 3,444 per 1,000.

## A: Alternatives. Eliminated one at a time, with a number

| Option | What it is | Evidence for | Evidence against | The deciding number | Verdict and date |
|---|---|---|---|---|---|
| Hand every message to a person | No automation | Passes every safety term | Fails both business terms | 0% auto-routed against the 70% minimum; Rs 12,000 per 1,000, not below the limit (brief, page 7) | Eliminated, Mon 7 Dec |
| Send every message to one queue (CARDS) | Full automation with no model | Passes the auto-routed term | Fails four terms; every fraud report goes to a desk that cannot freeze the card | 75.1% misroutes against the 3% limit; Rs 172,071 per 1,000 (brief, page 7) | Eliminated, Mon 7 Dec |
| Keep the bank's keyword router | The current system: seven rules checked in priority order, first match wins; empty input or no match goes to HUMAN | Already in production; the reference for comparing later models | The client says one in five land wrong; wording outside the rules can cause a handoff or a wrong route | Misroute rate on validation 23.1% (352 of 1,524 auto-routed) against the 3% limit (`results/val/keyword.json`) | Eliminated, Fri 11 Dec: on the frozen test 84 of 240 fraud to a wrong queue, 22.6% misroutes, Rs 59,593 (`results/final/keyword.json`) |
| Trained model with a confidence threshold and a fraud rule | Auto-route only when confident; send doubtful messages to a person. Candidates: TF-IDF plus logistic regression, and a PyTorch classifier | Lets us trade automation against safety on one dial | Needs a threshold chosen on validation only | Terms table at the chosen setup: see the rows below | TF-IDF setup chosen and passes the frozen test, Fri 11 Dec |
| TF-IDF baseline, no cut-off | 77-intent word model; every message auto-routed | Auto-routes 100% | Fails four terms | 19 fraud messages to a wrong queue of 159; Rs 22,080 per 1,000 (`results/val/baseline.json`) | Eliminated, Tue 8 Dec |
| Balanced class weights, no cut-off | Same model with balanced weights | Auto-routes 100% | No better than unweighted | Rs 22,099 per 1,000 (`results/val/balanced_argmax.json`) | Eliminated, Tue 8 Dec |
| Train directly on 7 queues | Cut-off 0.45 | Simpler labels | Fails four terms | 11 fraud to a wrong queue; 28 of 100 out-of-scope auto-routed; Rs 13,084 (`results/val/ablation_direct_7_queues.json`) | Eliminated, Tue 8 Dec |
| Stop-word removal and stemming | Cut-off 0.45 | Passes the other four terms | Fails the fraud term | 8 fraud to a wrong queue; Rs 10,403 (`results/val/ablation_stopwords_stemming.json`) | Eliminated, Tue 8 Dec |
| Character 3 to 5 grams | Cut-off 0.45 | Passes the other four terms | Narrowly fails the fraud term | 3 fraud to a wrong queue; Rs 5,017 (`results/val/ablation_char_3_5.json`) | Eliminated, Tue 8 Dec |
| Out-of-scope as a 78th class | Cut-off 0.45 | Passes all five terms | Costs more than the selected policy | Rs 3,620 per 1,000 (`results/val/ablation_oos_78th_class.json`) | Eliminated on its own, Tue 8 Dec; adopted together with the fraud rule (DEC-005), Fri 11 Dec |
| One cut-off for all queues (0.45) | TF-IDF baseline | Passes all five terms; simplest rule | Costs more than the selected policy | Rs 3,584 per 1,000 (`results/val/threshold_0.45.json`) | Eliminated, Tue 8 Dec |
| Two-cutoff fraud rule | Cut-off 0.45 plus a fraud guard | Passes all five terms; no fraud to a wrong queue; fraud is checked even when it is not the top queue | Rs 163 per 1,000 more than per-queue cut-offs on validation | Rs 2,634 per 1,000; 0 fraud to a wrong queue; 5 of 100 out-of-scope auto-routed; 83.3% auto-routed; 1.89% misroutes (`results/val/fraud_two_cutoffs.json`) | Selected Wed 9 Dec (DEC-003); extended by DEC-005, Fri 11 Dec |
| Fraud rule plus a "not banking" class | 78-class model; HUMAN when it looks more like not banking than like its best queue, then the fraud rule and the 0.45 cut-off | Passes all five terms; 3 of 100 out-of-scope auto-routed instead of 5; the rule was fixed before the run | Rs 36 per 1,000 more than DEC-003; 11 correct banking messages handed to a person | Rs 2,670 per 1,000; 0 fraud to a wrong queue; 3 of 100 out-of-scope auto-routed; 82.7% auto-routed; 1.8% misroutes (`results/val/w14_oos78.json`) | Selected, Fri 11 Dec (DEC-005) |
| One cut-off per queue | TF-IDF baseline, seven cut-offs (`config/thresholds.json`) | Passes all five terms at the lowest cost | No separate fraud check when fraud is not the top queue; seven cut-offs tuned on validation | Rs 2,471 per 1,000; 0 fraud to a wrong queue; 84.0% auto-routed; 1.65% misroutes (`results/val/per_queue_thresholds.json`) | Not selected, Wed 9 Dec |
| PyTorch model A | Average of word embeddings, 77 intents and out of scope, seven per-queue cut-offs (`results/val/neural_a_policy.json`) | Cheaper than TF-IDF on validation (Rs 2,252); passes all five terms on the frozen test | 22 of 90 fraud to a wrong queue on field sample A (`results/field/a_neural_a.json`); no separate fraud rule | Frozen test: Rs 5,045 per 1,000 against Rs 3,444; 4 of 240 fraud to a wrong queue against 1 (`results/final/neural_a.json`) | The neural system we compare with; not selected, Fri 11 Dec |
| Neural candidates A1 and A2 (DEC-004) | Word embeddings, and word plus character embeddings | Pass all five terms on validation | 15 and 13 of 90 fraud to a wrong queue on field sample A | Rs 4,246 and Rs 4,462 per 1,000 on validation (`results/val/neural/`) | Eliminated, Fri 11 Dec |

## G: Guardrails. When the system refuses and hands over

| Condition | Test that proves the rule fires |
|---|---|
| Empty, whitespace-only or nonsense input | `predict` on `""`, `"???"` and a random string returns HUMAN |
| Message not about banking | A CLINC150 out-of-scope sample returns HUMAN; the model's "not banking" check hands over any message that looks more like non-banking than like its best queue, before the fraud rule runs (DEC-005) |
| Confidence below the threshold chosen on validation | A deliberately vague message such as "I need help" returns HUMAN |
| Possible fraud with low confidence in FRAUD | A FRAUD probability of 0.25 or more routes to FRAUD; from 0.20 to below 0.25 goes to HUMAN, so neither is sent to another queue (`config/thresholds.json`, set by the Baseline Owner on validation) |
| The model cannot be loaded or the input cannot be read | With the model file renamed, `predict` returns HUMAN and logs the error |

**Why a confidence cut-off can reject off-topic messages:** on validation the median top-queue probability is 0.78 for banking messages and 0.24 for out-of-scope ones. At a cut-off of 0.45, 97 of 100 out-of-scope messages fall below it, and 97 are handed over under the selected setup. The overlap is not zero: some score as high as 0.84 (`results/val/oos_histogram.png`, `oos_histogram.json`).

## E: Evidence that would change the decision

Kill criteria, set before we see results. Each is measured on validation unless stated.

1. If we cannot get fraud messages auto-routed to a wrong queue to 4 or fewer of 240-equivalent while keeping at least 70% auto-routed, we do not recommend shipping.
2. If our best model's misroute rate among auto-routed messages exceeds 3% at the threshold that gives 70% auto-routing, we do not ship.
3. If on field sample B the auto-routed share is more than 15 points below validation, the misroute rate is more than double validation's, or any fraud message goes to a wrong queue (`results/field/b_*.json`), we report that the dataset does not match real customers and recommend a launch with a person checking only.
4. If the two labellers of field sample B agree at a kappa below 0.6 (`data/field_b.csv`), we do not treat B as ground truth and say so.

## Outcome against the kill criteria (11 Dec)

| Criterion | Measured | Result |
|---|---|---|
| 1. Fraud to a wrong queue within the limit while 70% or more is auto-routed | 0 of 159 fraud messages to a wrong queue, with 82.7% auto-routed (`results/val/w14_oos78.json`) | Not triggered |
| 2. Misroutes among auto-routed messages above 3% | 1.8% (31 of 1,733) | Not triggered |
| 3. Field sample B: auto-routing more than 15 points below validation, misroutes more than double, or a fraud message to a wrong queue | Auto-routed 37.5% against 82.7%; misroutes 26.7% against 1.8%; 1 of 8 fraud messages to a wrong queue (`results/field/b_baseline.json`). PyTorch model A: 37.5%, 26.7%, 0 of 8 (`results/field/b_neural_a.json`) | **Triggered, all three parts** |
| 4. Labeller agreement kappa below 0.6 | Kappa 1.00 (`results/field/b_agreement.txt`); the messages are mostly single-topic, so this may be easier than real traffic | Not triggered |

Because criterion 3 is triggered, we report that the dataset does not match real customers, and we recommend a launch with a person checking only. The system to run alongside that check is the TF-IDF model of DEC-005. The frozen test confirms the choice of system; it does not remove the need for the check, because its messages are written like the training data and field sample B's are not.

**Frozen test (11 Dec).** 3,380 messages, scored by `client/accept.py test`.

| System | Fraud to a wrong queue (limit 4 of 240) | Out-of-scope auto-routed (limit 30 of 300) | Misroutes (limit 3%) | Auto-routed (at least 70%) | Cost per 1,000 (below Rs 12,000) | Verdict |
|---|---|---|---|---|---|---|
| Keyword router | 84 | 9 | 22.6% | 71.5% | Rs 59,593 | Fails three terms |
| TF-IDF (DEC-005) | 1 | 14 | 1.7% | 80.8% | Rs 3,444 | Passes all five |
| PyTorch model A | 4 | 22 | 2.1% | 83.4% | Rs 5,045 | Passes all five |

The log (`results/test_runs.log`) also holds one run of a second neural variant, `neural_d`, which fails the fraud term (5 of 240). Model A was set as the neural model before either run.

## Risks to the project

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Field sample B too few or late | Resolved | Claim 3 untested | 40 messages collected, labelled twice and scored on 9 Dec | Sharad |
| Threshold chosen on the frozen test by accident | Low | Invalidates the evidence | Thresholds were chosen on validation; the frozen test ran on 11 Dec and no setting of the selected system changed afterwards | Harshal |
| A teammate cannot explain a merged part | Medium | Lower individual marks | Read every merged pull request; viva rehearsal | All |
| Validation split changes after the gate | Low | Comparisons become unfair | `data/splits/val.csv` is unchanged and the neural files use the same validation ids (checked 11 Dec) | Harshal |
| `v1-freeze` tag later than planned | Resolved | The presented version is not fixed | `v1-freeze` is set at commit `0a4ce9e`, with the results in `results/final/` | Harshal |
| Neural frozen-test runs cite a commit that is not in the pushed history (`3d0f0ba`) | Open | The code that ran cannot be identified | Model A's predictions were regenerated from `v1-freeze` on 11 Dec, without scoring, and match the logged fingerprint (`4b4dac05f0c9`); `neural_d` was not checked. Neural Model Owner to push the commit or explain it; no rerun | Vasudev |
| Fraud message scores just under the 0.20 guard | Medium | A fraud message reaches another queue (field B09; 13 validation fraud messages are close) | Report it as a limitation; first candidate for any later change | Shivam |
| Neural model unfinished or not saved | Resolved | Cannot demonstrate or compare the neural model | `models/neural_a.pt` is saved and runs through `src/predict_neural_a.py` | Vasudev |
