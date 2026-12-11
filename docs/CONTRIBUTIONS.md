# Who did what

Marks are individual. Each member's marks rest on that member's own commits, reviews, answers and chapter in the main video. A member whose contribution is thin can score lower than the team. This file is the map that points to that evidence; the evidence itself is the git history.

## Rules every member follows

1. Commit under your own GitHub account, with the name and email of that account.
2. Every change lands through a pull request reviewed by a named teammate. Nobody merges their own pull request.
3. Work done in a pair carries a `Co-authored-by:` line in the commit message for the second person.
4. Every member has a chapter in the main video and explains their own part in it.
5. Any member may be asked about any part of the project, so read every pull request your team merges.

## Roles

| Role | Owns in code | Owns as a decision |
|---|---|---|
| Role 1 · Data and Evaluation Owner | `src/data.py`, `tools/make_split.py`, `data/splits/`, `docs/DATA_AUDIT.md`, `results/final/`, `results/test_runs.log`, `v1-freeze` tag, `.gitignore`, `.gitattributes`, joined `video/main.mp4` | What counts as a fair test (split fraction, seed, duplicate handling, run validity) |
| Role 2 · Baseline and Operating-Point Owner | `src/keyword_router.py`, `src/baseline.py`, `src/chart.py`, `config/settings.yaml`, `results/val/keyword.json`, `results/val/baseline.json`, trade-off chart, `docs/ERROR_SHEET.csv` | The cut-off and any fraud rule; Thursday's single change |
| Role 3 · Neural Model Owner | `src/neural.py`, per-epoch loss log, loss curve, `models/neural_v1.pt` and vocabulary, `results/val/neural.json`, `tests/`, `requirements.txt`, `setup.sh` | The stopping rule and the model choice |
| Role 4 · Product and Field Owner | `docs/PRD.md`, `src/predict.py`, `data/field_b.csv`, `results/field/`, cost chart, `README.md`, `docs/CONTRIBUTIONS.md`, `docs/FEEDBACK_LOG.md` | Whether to ship, and which system to recommend in the client's money |

## Members

### Harshal Patil (`harshalpatil-IITGN`)

| Field | Entry |
|---|---|
| Role | Role 1 — Data and Evaluation Owner |
| Files I own | `tools/make_split.py`, `data/splits/train.csv`, `data/splits/val.csv`, `data/field_a.csv`, `data/frozen_test.csv`, `data/oos_train.csv`, `data/oos_val.csv`, `src/baseline_1.py`, `src/sl.py`, `data/wordcloud/`, `results/preprocessed/`, `results/val/keyword.json`, `docs/DATA_AUDIT.md` *(pending)*, `results/final/` *(pending)*, `results/test_runs.log` *(pending)* |
| Pull requests I authored | `#4` (`Harshal_Data_and_Evaluation_Owner` — split generation, leak-check validation, `src/keyword_router.py` fix, `src/baseline_1.py`, `results/val/keyword.json`, `results/preprocessed/`); plus wordcloud upsert & `src/sl.py` updates |
| Pull requests I reviewed | `#5` (`Shivam_Baseline_and_Operating_Point_Owner` — keyword router & `config/settings.yaml`), `#7` (`Sharad_Product_and_Field_Owner` — field sample B `label_2`, agreement `kappa 1.00`, README limitation) |
| Decisions I own | Fair test definition: split fraction, seed, duplicate handling, and run validity (`DEC-001` pending in `docs/DECISIONS.md`) |
| The one number I will defend, and its file | `0` validation/training text overlaps (`Leak check passed` on `8007` train / `2096` val rows via `client/accept.py leaks`), and keyword-router validation misroute rate `23.10%` (`352` of `1524` auto-routed, `58` fraud missed, `Rs 65,335.88` cost/1,000) in `results/val/keyword.json` |
| My chapter in the main video (start time) | Data, split, and leak check *(start time pending Wednesday's recording)* |

### Shivam Singh (`Shiv-25-AI`)

| Field | Entry |
|---|---|
| Role | Role 2 — Baseline and Operating-Point Owner |
| Files I own | `src/keyword_router.py`, `config/settings.yaml`, `results/val/keyword.json`, `src/baseline.py` *(pending)*, `src/chart.py` *(pending)*, `results/val/baseline.json` *(pending)*, trade-off chart *(pending)*, `docs/ERROR_SHEET.csv` *(pending)* |
| Pull requests I authored | `#5` (`Shivam_Baseline_and_Operating_Point_Owner` — `src/keyword_router.py`, `config/settings.yaml`) |
| Pull requests I reviewed | Pending *(assigned to review Role 1's data split & Role 4's `src/predict.py`)* |
| Decisions I own | Validation of the bank's "one in five" wrong-route estimate, baseline operating-point threshold selection, any fraud-specific routing rule, and Thursday's single change (`DEC-002`, `DEC-003`, `DEC-005`, `DEC-006` pending in `docs/DECISIONS.md`) |
| The one number I will defend, and its file | Keyword-router wrong-route rate on validation: `23.10%` (`352` of `1524` auto-routed; `+3.10` pp vs the client's `20%` estimate) in `results/val/keyword.json`; baseline threshold numbers pending `results/val/baseline.json` |
| My chapter in the main video (start time) | Keyword router, TF-IDF baseline, and threshold selection *(start time pending Wednesday's recording)* |

### Vasudev Kamath Mundkur (`vasudevkamath`)

| Field | Entry |
|---|---|
| Role | Role 3 — Neural Model Owner |
| Files I own | `src/neural.py` *(pending)*, per-epoch loss log & loss curve *(pending)*, `models/neural_v1.pt` and `models/neural_v1_vocab.json` *(pending)*, `results/val/neural.json` *(pending)*, `tests/` *(pending)*, `requirements.txt`, `setup.sh`, `README.md` (`f3fa657`, `bde94e8`) |
| Pull requests I authored | Direct commits `f3fa657`, `bde94e8` on `Vasudev_Neural_Model_Owner` (`README.md` updates); neural model PR pending |
| Pull requests I reviewed | Pending *(assigned to counter-sign Role 1's leak check, review Role 2's keyword router / baseline / `DEC-003`, and second-tag `docs/ERROR_SHEET.csv`)* |
| Decisions I own | Neural stopping rule (`DEC-004`, written before full training) and neural model choice |
| The one number I will defend, and its file | Validation loss at the stopping epoch and validation metrics in `results/val/neural.json` *(pending Stage 3 training)* |
| My chapter in the main video (start time) | Neural model, loss curve, and stopping rule *(start time pending Wednesday's recording)* |

### Sharad Panchal (`sharad-o1`)

| Field | Entry |
|---|---|
| Role | Role 4 — Product and Field Owner |
| Files I own | `docs/PRD.md`, `src/predict.py`, `src/product_charts.py` (cost chart `results/val/cost_chart.png` and histogram `results/val/oos_histogram.png`), `data/field_b.csv`, `results/field/` (`b_agreement.txt`, `b_baseline.json`), `README.md`, `docs/CONTRIBUTIONS.md`, `docs/COST_MODEL.md`, `docs/FEEDBACK_LOG.md` *(pending)*, `tools/snapshot.py`, `video/README.md`, `.gitattributes` |
| Pull requests I authored | `#1`, `#2`, `#6`, `#7`, `#8`, `#13`, `#14`, `#20`, `#21`, `#23`, `#30` (branch `Sharad_Product_and_Field_Owner`): PRD and cost model; client-built data files; field sample B messages, labels and agreement; PRD claims 2 and 3; moving `train.csv` and `val.csv` back to `data/splits/`; `src/predict.py`, cost chart and histogram; ruled-out options in the PRD; DEC-003; field sample B scored with `predict.py`; README |
| Commits pushed straight to `main` (11 Dec) | `3f48f6b` (DEC-005 setup in `predict.py`), `e37822b` (PRD v2), `5ed04c5` and `47541eb` (frozen-test runs for the keyword router and TF-IDF), `40290f8` (README verdict table), `1372c28` (PRD v3) |
| Pull requests I reviewed | Merged teammates' `#18`, `#26` (Harshal) and `#27` (Shivam), and `#15`, `#19` (from `staging`) |
| Decisions I own | Whether to ship, and which system to recommend to the bank in the client's money: TF-IDF plus logistic regression (DEC-005 setup), with a person checking at launch |
| The one number I will defend, and its file | Cost per 1,000 messages for the recommended system, Rs 3,444 on the frozen test (`results/final/baseline.json`); on field sample B only 37.5% of messages were auto-routed against 82.7% on validation (`results/field/b_baseline.json`, `results/val/w14_oos78.json`) |
| My chapter in the main video (start time) | Field samples, agreement, and what they say about the client's third claim *(start time pending recording)* |
