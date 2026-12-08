# Data audit

Owner: Data and Evaluation Owner (name to be added by that teammate). Due at the Stage 1 gate, Mon 7 Dec, 23:59 IST.

Numbers below were produced by a one-off analysis script run against the files already in this repo (`data/raw/*`, `data/splits/*`, `data/frozen_test.csv`, `client/intent_to_queue.csv`) and by `client/accept.py leaks`. Section 6 is left open: it needs two team members to actually read the 50 messages, which no script can do for them.

## 1. Sources and licences

| Source | Link you downloaded from | Licence | Rows you received | What the licence lets you do | How you will cite it |
|---|---|---|---|---|---|
| Banking77 train | `raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv` | CC BY 4.0 | 10,003 | Reproduce, adapt and redistribute, including commercially, with attribution | Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders", arXiv:2003.04807 |
| Banking77 test | `raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv` | CC BY 4.0 | 3,080 | Same as above | Same as above |
| CLINC150 | `raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json` | CC BY 3.0 Unported (per the `LICENSE` file in `clinc/oos-eval`) | 23,700 (all splits/categories in the full file; `client/build_data.py` draws 300 out-of-scope messages into `frozen_test.csv` and 100+100 into `oos_val.csv`/`oos_train.csv`) | Reproduce, adapt and redistribute, including commercially, with attribution and a mark on anything changed | Larson et al., "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP 2019 |

- `client/build_data.py` checks each raw download's sha256 against a value the client supplied before it will build anything. It ran clean: `data/frozen_test.csv` hashes to `6f0c377f...615f3fc8` and `data/field_a.csv` to `cda57b14...8c4a77da8`, both matching `EXPECTED_OUTPUT` in `client/build_data.py`. So the files in this repo are the client's reference copies, not a re-download that happened to look similar.
- Source matters because unofficial mirrors (forum posts, scraped copies, re-hosted "cleaned" versions) can silently drop rows, relabel them, or fix typos the client's scorer still expects — any of which would make our numbers incomparable to every other team's, even though the text looks the same at a glance.

## 2. Counts and balance

Training queue counts (`data/splits/train.csv`, 8,007 rows, via `client/intent_to_queue.csv`):

| Queue | Rows | Share |
|---|---|---|
| CHARGES | 2,050 | 25.6% |
| CARDS | 1,912 | 23.9% |
| TRANSFERS | 1,128 | 14.1% |
| TOPUPS | 951 | 11.9% |
| ACCOUNT | 810 | 10.1% |
| FRAUD | 640 | 8.0% |
| CASH | 516 | 6.4% |

By intent, smallest and largest five (training rows):

- Smallest: `contactless_not_working` (28), `virtual_card_not_working` (33), `card_acceptance` (47), `card_swallowed` (49), `lost_or_stolen_card` (66)
- Largest: `card_payment_fee_charged` (150), `direct_debit_payment_not_recognised` (146), `balance_not_updated_after_cheque_or_cash_deposit` (145), `wrong_amount_of_cash_received` (144), `cash_withdrawal_charge` (142)

Queue mix, training vs. frozen test (`data/frozen_test.csv`, 3,380 rows, banking + 300 out-of-scope):

| Queue | Train | Frozen test |
|---|---|---|
| CARDS | 23.9% | 24.9% |
| CHARGES | 25.6% | 20.1% |
| TRANSFERS | 14.1% | 11.8% |
| TOPUPS | 11.9% | 10.7% |
| ACCOUNT | 10.1% | 10.7% |
| FRAUD | 8.0% | 7.1% |
| CASH | 6.4% | 5.9% |
| OUT_OF_SCOPE | 0.0% | 8.9% |

The two mixes are close but not identical (CHARGES is 5.5 points lower in the frozen test; the frozen test also carries the 300 out-of-scope messages that training has none of, since `tools/make_split.py` only adds `oos_val.csv` to validation, not `oos_train.csv` to training). The difference comes from Banking77's own train/test split being drawn independently per intent rather than held to a fixed queue ratio, plus the out-of-scope messages the client adds only to evaluation sets.

CASH is the smallest training queue (516 rows, 6.4%). A queue with this few examples usually gives the model fewer chances to see its wording variety, so recall on CASH messages is the queue most likely to suffer relative to CHARGES or CARDS, and it is the queue where an unfamiliar phrasing is most likely to be misrouted.

## 3. Message length

Training message lengths in words (`data/splits/train.csv`): shortest 2, median 10, 95th percentile 30, longest 78. No empty messages (0 of 8,007).

Five longest (truncated) and five shortest:

- 78 words: "Hi! I'm a university student studying abroad and I noticed that when I was trying to cross-reference my budget for this ..."
- 70 words: "It can take between 10 minutes to an hour before you hear back from us about the verification result. Please try again ..."
- 70 words: "You will hear back from us about your verification results in 10 minutes to a one hour timeframe. If these verification ..."
- 69 words: "Hello-Can you please help me get a refund from this merchant? I ordered a product and would like to return it. I have b..."
- 66 words: "My account shows I have been charged twice for the same meal. How do I get the second payment voided and returned to me?"
- 2 words: "Cancel Transaction", "passcode retrieval", "Lost password", "Transfer declined.", "Supported countries"

The five shortest are themselves ambiguous out of context ("Cancel Transaction" could be CARDS, TRANSFERS or TOPUPS) — a keyword router has to guess from one or two words, and a neural model will need the surrounding class imbalance in training to break the tie. The five longest bury the actionable request inside scene-setting; a word-count cap (`docs/DECISIONS.md`) will need to keep whatever sentence contains the verb, not just truncate from the end. An empty message is not something this training data teaches the system to handle — it will be routed on zero signal, so the router/model should hand an empty or near-empty message straight to HUMAN rather than guess.

## 4. Repeats and conflicts

Normalisation rule (shared with `tools/make_split.py` and `client/accept.py`): lower-case, replace every run of characters outside `[a-z0-9 ]` with a space, collapse repeated whitespace, then strip — i.e. `re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()`.

After normalising, 28 distinct training texts repeat (56 rows total, so 28 of them are exact duplicates of another training row). None of the 28 repeated texts carry two different intents — every repeat keeps the same label both times.

Decision: keep repeats as-is, on whichever side of the split they land. `tools/make_split.py` already groups by normalised text before splitting, so every copy of a repeated message stays on one side (train or val) — a repeat can never leak across the split. Dropping or merging repeats was considered and rejected: at 28 out of 8,007 rows (0.35%) they are too few to bias training, and since none conflict in label there is no quality reason to merge them. (To log formally as a decision entry once the Data Owner records it in `docs/DECISIONS.md` — open.)

## 5. Overlaps between sets

Output of `python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv`:

```
Leak check: 8007 training rows, 2096 validation rows (text compared after lower-casing and removing punctuation)
-------------------------------------------------------------------------------------------------
Validation rows whose text also appears in training: 0   PASS
Rows of field_a.csv that appear in training: 0   PASS
Repeated texts inside training: 28   (for your data audit)
Training texts that also appear in the frozen test: 20   (decide what to do, and record it)
-------------------------------------------------------------------------------------------------
Leak check passed
```

Split method (`tools/make_split.py`): Banking77 train (10,003 rows) is normalised and grouped by text so that repeats move together; within each intent, groups are shuffled with `random.Random(42)` and the last 20% (`VAL_FRAC = 0.20`) of groups go to validation, the rest to training — this gives 8,007 train / 1,996 banking-validation rows, stratified by intent so each intent keeps roughly an 80/20 split. `oos_val.csv` (100 rows) is appended to validation only, giving 2,096 validation rows in total; `oos_train.csv` is deliberately left out of training by this script.

Yes: 20 training texts (after normalising) also appear in the frozen test. This is not something our split introduced — the same check against the client's raw files shows 25 overlapping normalised texts between the original Banking77 `train.csv` and `test.csv` before we touched them, so it is a pre-existing property of the source dataset (our split keeps 20 of those 25 groups on the training side; the other 5 fell into validation). At 20 of 3,380 frozen-test rows (0.6%), we will report it rather than hide it: any frozen-test accuracy we quote will note that up to 0.6 percentage points of it could come from messages the model has seen verbatim in training, so a claimed accuracy within that margin of another team's is not a real difference.

## 6. A 50-message read for label quality

`docs/audit_sample_50.csv` already holds the 50-message draw (ids S01–S50, with their text, intent and gold queue). This section is **open** — it needs two team members to each read all 50 against `client/queues.md` and `client/intent_to_queue.csv` and mark agree/disagree/unsure independently before anyone computes a disagreement rate; that judgement can't be produced by a script, so it is not filled in here. (DE and NM own this per `docs/SCRUM_PLAN.md`.) Record the fixed seed used to draw the sample, both members' raw marks, the agreed share disagreed with, where disagreements cluster, and the resulting honest accuracy ceiling once that read is done.

## 7. What the data lacks for an Indian bank

Searched `data/splits/train.csv` (8,007 messages, word-boundary match, case-insensitive) for: `upi`, `rupee`, `rupees`, `inr`, `neft`, `rtgs`, `imps`, `aadhaar`, `kyc`, `paytm`, `gpay`, `phonepe`, `rupay`, `hinglish`. **Every one of them occurs 0 times.** The training data is written in British/American English about GBP, EUR and USD cards and transfers; it has no UPI, no NEFT/RTGS/IMPS rails, no KYC/Aadhaar language, no Indian payment apps, and no Hinglish or code-switched text at all.

Field sample B (`data/field_b.csv`, in progress — see `docs/PRD.md` and the data README) is exactly the test for this gap: it is written by real people outside the team, Indian context explicitly welcome (UPI, rupees, KYC, Hinglish). A result that should worry us: if field sample B's agreement rate between the two labellers is high but the router/model's auto-routed accuracy on it is much lower than on `field_a.csv` or validation, that is direct evidence the model is failing on exactly the vocabulary training never showed it — not a labelling problem, a coverage problem — and HUMAN routing (or a keyword rule naming these terms) would be the safer default for messages containing them until the model sees training examples that use them.

## 8. Decisions taken from this audit

| Decision | Entry in `docs/DECISIONS.md` | Owner |
|---|---|---|
| Keep the 28 repeated training texts as-is; split tool already keeps each repeat's copies on one side | Open — to be logged by the Data and Evaluation Owner | Data and Evaluation Owner |
| Report the 20-row train/frozen-test overlap as a known ≤0.6pp accuracy margin rather than removing it | Open — to be logged by the Data and Evaluation Owner | Data and Evaluation Owner |
| Outcome of the 50-message label-quality read (section 6), once done | Open | DE / NM |
