# Support inbox triage for an Indian digital bank

The bank's support agents receive about 40,000 messages a week. For every message the system sends it to one of seven queues or hands it to a person, and a fraud rule keeps possible fraud out of ordinary queues. On validation the TF-IDF baseline brings the cost from Rs 12,000 to Rs 2,670 per 1,000 messages, but on real customers' messages (field sample B) it auto-routed only 37.5%, so our recommendation is to launch with a person checking.

Build 3, Cohort 2, IIT Gandhinagar PG Diploma in AI-ML and Agentic AI Engineering. The client and every business figure are invented for teaching. Freshworks and Freshdesk are named to make the scenario concrete; Freshworks did not supply this project or its data.

## Verdict on the frozen test

Frozen-test runs at tag `<v1-freeze>`, commit `<hash>`, written by `client/accept.py test`. Copy the numbers from `results/final/*.json`; never type them from memory.

| System | Fraud missed (of 240), limit 4 | Out-of-scope auto-routed (of 300), limit 30 | Misroutes among auto-routed, limit 3% | Auto-routed, at least 70% | Cost per 1,000, below Rs 12,000 | Verdict |
|---|---|---|---|---|---|---|
| Keyword router (the client's) | | | | | | |
| TF-IDF plus logistic regression | | | | | | |
| PyTorch model | | | | | | |

<One sentence: which system you recommend the bank ships, and the single number that decides it.>

## How to run it

```
bash setup.sh                     # CPU-only PyTorch and the libraries
python client/build_data.py       # downloads and checks the data; builds the frozen test
python src/predict.py "why was i charged twice"   # route one message with the saved model, no training
python src/predict.py --file data/field_b.csv --out results/field/b_baseline.csv   # route a whole file
python client/accept.py score --gold data/field_b.csv --pred results/field/b_baseline.csv --out results/field/b_baseline.json
python src/run_tuesday.py         # retrain the baseline and rewrite results/val/ (Baseline Owner)
python src/neural.py --train       # retrain PyTorch Model C v2 and save models/neural_v1.* + loss artifacts
python src/neural.py --message "UPI payment failed but money got debited"   # route one message with saved neural_v1
python src/plot_tradeoff.py       # regenerate the threshold trade-off chart
python src/product_charts.py      # regenerate the cost chart and the out-of-scope histogram
```

Timed on one Windows 11 laptop (Python 3.15), not yet on a 2-core Codespace: `predict.py` takes about 1.7 seconds for one message, and `product_charts.py` about 3.7 seconds. The other commands are not yet timed. The PyTorch model's commands will be added when it is merged.

## Architecture

```mermaid
flowchart LR
  M[Customer message] --> P[src/predict.py]
  P --> E{Empty or no known word?}
  E -- yes --> H[HUMAN]
  E -- no --> V[TF-IDF vectoriser and logistic regression, 77 intents plus not banking<br/>models/tfidf_logreg_oos78_bundle.joblib]
  V --> Q[Add 77 intents into 7 queue probabilities]
  Q --> N{More like not banking than the best queue?}
  N -- yes --> H
  N -- no --> F{Fraud probability}
  F -- "0.25 or more" --> FR[FRAUD]
  F -- "0.20 to 0.25" --> H
  F -- "below 0.20" --> C{Top queue at or above 0.45?}
  C -- yes --> QU[That queue]
  C -- no --> H
  S[config/thresholds.json] -.-> F
  S -.-> C
  P -. predictions file .-> A[client/accept.py scorer]
  A --> R[results/val, results/field, results/final]
```

A message goes through `src/predict.py`, which sends empty or unrecognisable text straight to a person. Otherwise the saved model gives a probability for each of 77 banking intents and for "not banking"; the intents are added up into seven queue probabilities. A message that looks more like "not banking" than like its best queue goes to a person. For the rest, the fraud rule and the 0.45 cut-off, both read from `config/thresholds.json`, decide between a queue and HUMAN. The client's scorer, never our own code, turns the predictions files into the numbers in `results/`. The PyTorch model will be added alongside the baseline.

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| Operating point for the baseline: a "not banking" class, then the two-cut-off fraud rule and the 0.45 cut-off | No cut-off, Rs 22,080 per 1,000 (`results/val/baseline.json`); 0.45 alone, Rs 3,584 (`results/val/threshold_0.45.json`); one cut-off per queue, Rs 2,471 (`results/val/per_queue_thresholds.json`); 0.45 with the fraud rule, Rs 2,634 (`results/val/fraud_two_cutoffs.json`); chosen setup, Rs 2,670 with no fraud sent to a wrong queue and 3 of 100 out-of-scope messages auto-routed (`results/val/w14_oos78.json`) | `docs/DECISIONS.md` DEC-002, DEC-003, DEC-005 |
| Operating point for the neural model: seven per-queue cut-offs (`results/val/neural_policy.json`) | Other neural variants: Rs 3,141 (`results/val/neural_a.json`); Rs 10,448, fails one term (`results/val/neural_b.json`); Rs 2,448 (`results/val/neural_d.json`); chosen variant Rs 2,361 (`results/val/neural.json`) | Neural Model Owner's decision, not yet in `docs/DECISIONS.md` on main |
| The one change from the error sheet | Pending: Baseline Owner, Thursday | |

**Stopping rule for the neural model:** stop when validation loss has not improved for 5 epochs (at most 60 epochs) and keep the best epoch, which was epoch 33 (`results/val/neural_policy.json`).

## Three-system comparison on validation

Each system at its own operating point on `data/splits/val.csv` (`2,096` messages: `159` fraud, `100` out-of-scope), copied from the scorer JSON files:

| System (cut-off) | Fraud missed (of 159) | OOS auto-routed (of 100) | Misroutes among auto-routed | Auto-routed | Cost per 1,000 | Validation terms | Source file |
|---|---|---|---|---|---|---|---|
| Keyword router (client rules) | 58 | 2 | 352 / 1,524 (23.1%) | 1,524 / 2,096 (72.7%) | Rs 65,335.88 | FAIL | `results/val/keyword.json` |
| TF-IDF + logistic regression with a "not banking" class (`0.45` global; `0.20`/`0.25` fraud) | 0 | 3 | 31 / 1,733 (1.8%) | 1,733 / 2,096 (82.7%) | Rs 2,670 | PASS | `results/val/w14_oos78.json` |
| PyTorch model (per-queue cut-offs, temperature 1.24, no fraud rule) | 0 | 10 | 31 / 1,787 (1.7%) | 1,787 / 2,096 (85.3%) | Rs 2,360.69 | PASS | `results/val/neural.json` |

## The vendor's 93% accuracy claim

Accuracy does not tell the bank whether to ship: it counts a wrong queue for an ordinary message the same as a missed fraud, and it gives no credit for handing a doubtful message to a person. On our validation split (2,096 messages, 1,996 about banking, 100 not):

| Baseline setup | Banking messages in the right queue | Terms passed | Fraud sent to a wrong queue | Cost per 1,000 |
|---|---|---|---|---|
| No cut-off: every message auto-routed | 94.6% (1,889 of 1,996) | 1 of 5 | 19 of 159 | Rs 22,080 |
| "Not banking" class, 0.45 cut-off and fraud rule (ours) | 85.3% (1,702 of 1,996) | 5 of 5 | 0 of 159 | Rs 2,670 |

Sources: `results/val/baseline.json` and `results/val/w14_oos78.json`, with the right-queue counts read from the matching predictions files. The setup with the higher accuracy is the one the bank cannot ship, because it sends all 100 out-of-scope messages and 19 fraud messages to a queue. Ours gets fewer messages "right" only because it hands 266 banking messages to a person (and sends 28 to a wrong queue), which is what keeps fraud safe. On the 77 intents, the baseline's top guess is correct for 86.7% of banking messages (1,731 of 1,996), below 93%. We do not know which test set the vendor used, so we make no claim about it; our verdict comes from the frozen-test terms (see the table above), not from one accuracy figure.

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages written for another dataset | Baseline: 48.1% auto-routed (173/360), misroutes 8.7% (15/173), 3/90 fraud missed, Rs 24,567/1,000; Neural: 54.4% auto-routed (196/360), misroutes 12.8% (25/196), 5/90 fraud missed, Rs 36,022/1,000; Keyword: 72.5% auto-routed (261/360), misroutes 11.5% (30/261), 26/90 fraud missed, Rs 151,078/1,000 | `results/field/a_baseline.json`, `results/field/a_neural.json`, `results/field/a_keyword.json` |
| B | 40 messages written by people outside the team; labeller agreement 100% (kappa 1.00), no disagreements to settle | Baseline: 37.5% auto-routed (15/40), misroutes 26.7% (4/15), 1/8 fraud missed, Rs 61,500/1,000; Neural: 40.0% auto-routed (16/40), misroutes 25.0% (4/16), 1/8 fraud missed, Rs 61,200/1,000 | `results/field/b_baseline.json`, `results/field/b_neural.json` |

Field sample B does not support the client's third claim: on real customers' messages, auto-routing fell from 83.3%–85.3% (validation) to 37.5% (baseline) and 40.0% (neural), while misroutes jumped to 25.0%–26.7% (with 1 of 8 fraud missed), so by our PRD's rule we recommend a launch with a person checking only. On field sample A (360 messages), both trained models sharply cut fraud misses and cost compared to the keyword router (`3`–`5` of `90` vs `26` of `90`), though auto-routing drops to 48.1%–54.4% under distribution shift.

## Known limitations

- Field sample B agreement is 1.00 (40 of 40); the messages are mostly single-topic and may be easier than real inbox traffic.
- Field sample B has only 40 messages, 8 of them fraud, so one miss changes its rates a lot; it was not used to tune anything.
- On field sample B, English messages were handed to a person about as often as Hinglish ones (roughly 21 of 29 against 4 of 11, by a keyword count), so the gap comes from wording as well as language.
- The PyTorch model passes all five terms on validation, but with 10 of 100 out-of-scope messages auto-routed it sits exactly on the limit, and it has no separate fraud rule. As of 10 December its notebooks are in the repository but no saved model file is, so `src/predict.py` routes only with the TF-IDF baseline.
- A message with a FRAUD probability below 0.20 can still go to another queue: B09, an unrecognised ATM withdrawal, was sent to CASH (`results/field/b_baseline.csv`).

## Team and roles

| Member | GitHub | Role | Main video chapter |
|---|---|---|---|
| Harshal Patil | `harshalpatil-IITGN` | Data and Evaluation Owner | Pending |
| Shivam Singh | `Shiv-25-AI` | Baseline and Operating-Point Owner | Pending |
| Vasudev Kamath Mundkur | `vasudevkamath` | Neural Model Owner | Pending |
| Sharad Panchal | `sharad-o1` | Product and Field Owner | Pending |

Who did what, with pull request numbers: `docs/CONTRIBUTIONS.md`.

## Videos

Main video, `video/main.mp4`: not yet recorded; length and chapter times to be added once it is joined.

Top-up video, `video/topup.mp4`: due Sunday 13 December; changes and commits to be added then.

## How we used AI

The Product and Field Owner used Claude Code (Claude Sonnet 5.5) to prepare field sample B for labelling, write `src/predict.py` and `src/product_charts.py`, and draft parts of the PRD, DEC-003 and this README. We kept the two sets of field sample B labels human and independent, did not rewrite the Hinglish messages after seeing the score, and did not tune any cut-off on field sample B. Every number was checked against files written by `client/accept.py`, and `predict.py` was checked to reproduce the scored validation predictions on all 2,096 messages. Chat records go in `ai/`, one file per chat; the other members add theirs.

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: messages written for this project by people outside the team, with personal details removed.

The files in `client/` come from the client and are used unchanged.
