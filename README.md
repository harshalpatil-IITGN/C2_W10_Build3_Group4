# <Product name> Support inbox triage for an Indian digital bank

<One paragraph, three sentences at most. Who uses this, what it decides for every message, and what it saves the bank, in the client's money. Write it last, when you have the numbers.>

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
<command>                         # route one message with the saved model, no training
<command>                         # reproduce every result file from scratch
<command>                         # regenerate the threshold trade-off chart
```

<State how long each command takes on a 2-core Codespace. A stranger should be able to clone and run this in under five minutes.>

## Architecture

<Replace this paragraph with your own diagram, as an image in `docs/` or a Mermaid block: every component from an incoming message to a queue or a person, the saved models, the settings file and the scorer. Then explain in two or three sentences how a message flows through it.>

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| <operating point for the baseline> | | `docs/DECISIONS.md` DEC-00n |
| <operating point for the neural model> | | |
| <the one change from the error sheet> | | |

**Stopping rule for the neural model:** <the rule, and the epoch where it stopped>.

## Three-system comparison on validation

Each system at its own operating point on `data/splits/val.csv` (`2,096` messages: `159` fraud, `100` out-of-scope), copied from the scorer JSON files:

| System (cut-off) | Fraud missed (of 159) | OOS auto-routed (of 100) | Misroutes among auto-routed | Auto-routed | Cost per 1,000 | Validation terms | Source file |
|---|---|---|---|---|---|---|---|
| Keyword router (client rules) | 58 | 2 | 352 / 1,524 (23.1%) | 1,524 / 2,096 (72.7%) | Rs 65,335.88 | FAIL | `results/val/keyword.json` |
| TF-IDF + logistic regression (`0.45` global; `0.20`/`0.25` fraud) | 0 | 5 | 33 / 1,746 (1.9%) | 1,746 / 2,096 (83.3%) | Rs 2,633.59 | PASS | `results/val/fraud_two_cutoffs.json` |
| PyTorch model | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | `results/val/neural.json` |

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages written for another dataset | Baseline: 48.1% auto-routed (173/360), misroutes 8.7% (15/173), 3 of 90 fraud missed, Rs 24,567/1,000; Keyword: 72.5% auto-routed (261/360), misroutes 11.5% (30/261), 26 of 90 fraud missed, Rs 151,078/1,000 | `results/field/a_baseline.json`, `results/field/a_keyword.json` |
| B | 40 messages written by people outside the team; labeller agreement 100% (kappa 1.00), no disagreements to settle | 37.5% auto-routed (validation 83.3%); misroutes 26.7% (4 of 15); 1 of 8 fraud messages sent to a wrong queue | `results/field/b_baseline.json` |

Field sample B does not support the client's third claim: with the validated setup, auto-routing fell from 83.3% to 37.5% and the misroute rate rose from 1.9% to 26.7%, so by our PRD's rule we recommend a launch with a person checking only. On field sample A (360 messages), the baseline cuts fraud misses from 26/90 (keyword) to 3/90 and cost from Rs 151,078 to Rs 24,567 per 1,000, though auto-routing drops to 48.1% under distribution shift (`a_neural.json` pending Role 3).

## Known limitations

- Field sample B agreement is 1.00 (40 of 40); the messages are mostly single-topic and may be easier than real inbox traffic.
- Field sample B has only 40 messages, 8 of them fraud, so one miss changes its rates a lot; it was not used to tune anything.
- On field sample B, English messages were handed to a person about as often as Hinglish ones (roughly 21 of 29 against 4 of 11, by a keyword count), so the gap comes from wording as well as language.
- A message with a FRAUD probability below 0.20 can still go to another queue: B09, an unrecognised ATM withdrawal, was sent to CASH (`results/field/b_baseline.csv`).

## Team and roles

| Member | GitHub | Role | Main video chapter |
|---|---|---|---|
| | | Data and Evaluation Owner | |
| | | Baseline and Operating-Point Owner | |
| | | Neural Model Owner | |
| | | Product and Field Owner | |

Who did what, with pull request numbers: `docs/CONTRIBUTIONS.md`.

## Videos

Main video, `video/main.mp4`, <length>. Chapters: <mm:ss member, part>; <...>.

Top-up video, `video/topup.mp4`, <length>. Changes shown, each with its commits: <change: commit hashes>; <...>.

## How we used AI

<Three or four sentences: which tools, for what, what you rejected, and where the chats are kept (`ai/`).>

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: messages written for this project by people outside the team, with personal details removed.

The files in `client/` come from the client and are used unchanged.
