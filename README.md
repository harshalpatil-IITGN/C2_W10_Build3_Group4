# Support inbox triage for an Indian digital bank

The bank's support agents receive about 40,000 messages a week. For every message the system sends it to one of seven queues or hands it to a person. It routes with our PyTorch model A, which brings the validation cost to Rs 2,252 per 1,000 messages (the TF-IDF baseline: Rs 2,634). On messages written differently it is not good enough: it auto-routed only 37.5% of field sample B and sent 22 of 90 fraud messages in field sample A to a wrong queue, so our recommendation is to launch with a person checking.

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
python src/predict.py "UPI payment failed but money got debited"   # route one message with the saved model, no training
python src/predict.py --file data/field_b.csv --out results/field/b_neural_a.csv   # route a whole file
python client/accept.py score --gold data/field_b.csv --pred results/field/b_neural_a.csv --out results/field/b_neural_a.json
python src/run_tuesday.py         # retrain the baseline and rewrite results/val/ (Baseline Owner)
python src/plot_tradeoff.py       # regenerate the threshold trade-off chart
python src/product_charts.py      # regenerate the cost chart and the out-of-scope histogram
```

`predict.py` takes about 2.7 seconds for one message on one Mac; `product_charts.py` takes about 3.7 seconds on one Windows 11 laptop (Python 3.15). Neither is yet timed on a 2-core Codespace, and the other commands are not yet timed.

## Architecture

```mermaid
flowchart LR
  M[Customer message] --> P[src/predict.py]
  P --> E{Empty or no known word?}
  E -- yes --> H[HUMAN]
  E -- no --> V[Model A: average of word embeddings, 77 intents and out of scope<br/>models/neural_a.pt]
  V --> Q[Add probabilities into 7 queues and out of scope]
  Q --> O{Top is out of scope?}
  O -- yes --> H
  O -- no --> C{At or above that queue's cut-off?}
  C -- yes --> QU[That queue]
  C -- no --> H
  S[results/val/neural_a_policy.json] -.-> C
  P -. predictions file .-> A[client/accept.py scorer]
  A --> R[results/val, results/field, results/final]
```

A message goes through `src/predict.py`, which sends empty text, and text with no word the model knows, straight to a person. Otherwise model A gives a probability for each of 77 intents and for out of scope, which are added up by queue. The message goes to the most likely queue if its probability reaches that queue's cut-off in `results/val/neural_a_policy.json`, and to HUMAN otherwise. There is no separate fraud rule. The client's scorer, never our own code, turns the predictions files into the numbers in `results/`. The TF-IDF baseline's model and cut-offs (`config/thresholds.json`) stay in the repository for comparison.

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| Operating point for the baseline: 0.45 cut-off plus the two-cut-off fraud rule | No cut-off, Rs 22,080 per 1,000 (`results/val/baseline.json`); 0.45 alone, Rs 3,584 (`results/val/threshold_0.45.json`); one cut-off per queue, Rs 2,471 (`results/val/per_queue_thresholds.json`); chosen setup, Rs 2,634 with no fraud sent to a wrong queue (`results/val/fraud_two_cutoffs.json`) | `docs/DECISIONS.md` DEC-002, DEC-003 |
| Operating point for model A: one cut-off per queue (FRAUD 0.65, CARDS 0.90, CHARGES 0.80, TRANSFERS 0.40, TOPUPS 0.50, ACCOUNT 0.45, CASH 0.75) | No cut-off, Rs 17,622 per 1,000; one cut-off of 0.90, Rs 2,929; chosen per-queue cut-offs, Rs 2,252 | `results/val/neural_a_policy.json` |
| The one change from the error sheet | Pending: Baseline Owner, Thursday | |

**Stopping rule for the neural model:** stop when validation loss has not improved for 5 epochs (60 epochs at most) and keep the weights of the best epoch, which was epoch 23 for model A.

## Three-system comparison on validation

Each system at its own operating point on `data/splits/val.csv` (`2,096` messages: `159` fraud, `100` out-of-scope), copied from the scorer JSON files:

| System (cut-off) | Fraud missed (of 159) | OOS auto-routed (of 100) | Misroutes among auto-routed | Auto-routed | Cost per 1,000 | Validation terms | Source file |
|---|---|---|---|---|---|---|---|
| Keyword router (client rules) | 58 | 2 | 352 / 1,524 (23.1%) | 1,524 / 2,096 (72.7%) | Rs 65,335.88 | FAIL | `results/val/keyword.json` |
| TF-IDF + logistic regression (`0.45` global; `0.20`/`0.25` fraud) | 0 | 5 | 33 / 1,746 (1.9%) | 1,746 / 2,096 (83.3%) | Rs 2,633.59 | PASS | `results/val/fraud_two_cutoffs.json` |
| PyTorch model A (per-queue cut-offs) | 0 | 0 | 31 / 1,806 (1.7%) | 1,806 / 2,096 (86.2%) | Rs 2,251.91 | PASS | `results/val/neural_a.json` |

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages written for another dataset | Model A: 55.0% auto-routed (198/360), misroutes 26.3% (52/198), 22 of 90 fraud missed, Rs 133,400/1,000; Baseline: 48.1% auto-routed (173/360), misroutes 8.7% (15/173), 3 of 90 fraud missed, Rs 24,567/1,000; Keyword: 72.5% auto-routed (261/360), misroutes 11.5% (30/261), 26 of 90 fraud missed, Rs 151,078/1,000 | `results/field/a_neural_a.json`, `results/field/a_baseline.json`, `results/field/a_keyword.json` |
| B | 40 messages written by people outside the team; labeller agreement 100% (kappa 1.00), no disagreements to settle | Model A: 37.5% auto-routed (15/40), misroutes 26.7% (4 of 15), 0 of 8 fraud missed, Rs 11,500/1,000; Baseline: 37.5% auto-routed (15/40), misroutes 26.7% (4 of 15), 1 of 8 fraud missed, Rs 61,500/1,000 | `results/field/b_neural_a.json`, `results/field/b_baseline.json` |

Field sample B does not support the client's third claim: with model A, auto-routing fell from 86.2% on validation to 37.5% and the misroute rate rose from 1.7% to 26.7%, so by our PRD's rule we recommend a launch with a person checking only. On field sample A (360 messages), model A is much worse than the baseline on fraud: it sends 22 of 90 fraud messages to a wrong queue against the baseline's 3, and costs Rs 133,400 against Rs 24,567 per 1,000. We chose model A on validation, and its advantage there did not carry over to this sample.

## Known limitations

- Field sample B agreement is 1.00 (40 of 40); the messages are mostly single-topic and may be easier than real inbox traffic.
- Field sample B has only 40 messages, 8 of them fraud, so one miss changes its rates a lot; it was not used to tune anything.
- Model A has no separate fraud rule, and a confident wrong answer can send fraud to an ordinary queue: 22 of 90 on field sample A (`results/field/a_neural_a.csv`).
- On field sample B, 4 of the 15 auto-routed messages went to the wrong queue, for example "UPI payment failed but money got debited" (B35) went to CHARGES instead of TRANSFERS (`results/field/b_neural_a.csv`).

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

The Neural Model Owner used Claude Code (Claude Sonnet 5.5) to move `src/predict.py` to model A, score both field samples with it and update this README.

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: messages written for this project by people outside the team, with personal details removed.

The files in `client/` come from the client and are used unchanged.
