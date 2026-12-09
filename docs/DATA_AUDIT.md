# Data audit

Owner: Harshal Patil (`harshalpatil-IITGN`), Role 1 — Data and Evaluation Owner.

All counts below were computed directly from `data/raw/`, `data/wordcloud/train.csv` (7,987 rows), `data/wordcloud/val.csv` (2,096 rows), `data/frozen_test.csv` (3,380 rows), `tools/make_split.py`, and `client/accept.py leaks`.

## 1. Sources and licences

| Source          | Link downloaded from                                                                                  | Licence   | Rows received | What the licence lets you do     | How we cite it                  |
| --------------- | ----------------------------------------------------------------------------------------------------- | --------- | ------------- | -------------------------------- | ------------------------------- |
| Banking77 train | `https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv` | CC BY 4.0 | 10,003        | Share and adapt with attribution | Casanueva et al. (2020), PolyAI |
| Banking77 test  | `https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv`  | CC BY 4.0 | 3,080         | Share and adapt with attribution | Casanueva et al. (2020), PolyAI |
| CLINC150        | `https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json`                       | CC BY 3.0 | 23,700        | Share and adapt with attribution | Larson et al. (2019), EMNLP     |

- **`client/build_data.py` verification:** Yes — `client/build_data.py` verified SHA-256 hashes for all raw downloads and confirmed `frozen_test.csv` and `field_a.csv` match the client's reference copies.
- **Why the source matters:** Public mirrors sometimes re-encode, deduplicate, or alter splits. Using the exact pinned URLs and SHA-256 checksums in `client/build_data.py` ensures our frozen test and field sample A are byte-for-byte identical to the client's evaluation data and properly licensed.

## 2. Counts and balance

Counts from `data/wordcloud/train.csv` (7,987 rows across 77 Banking77 intents and 7 queues; 20 frozen-test overlapping rows removed into `data/wordcloud/train_exclusions_test_overlap.csv`):

- **Smallest 5 intents in training:** `contactless_not_working` (28), `virtual_card_not_working` (33), `card_acceptance` (45), `card_swallowed` (49), `lost_or_stolen_card` (66).
- **Largest 5 intents in training:** `card_payment_fee_charged` (150), `direct_debit_payment_not_recognised` (146), `balance_not_updated_after_cheque_or_cash_deposit` (145), `wrong_amount_of_cash_received` (144), `cash_withdrawal_charge` (142).

| Queue            | Train (`data/wordcloud/train.csv`) |           Train % | Frozen test (`data/frozen_test.csv`) |     Frozen test % |
| ---------------- | -----------------------------------: | ----------------: | -------------------------------------: | ----------------: |
| `CARDS`        |                                1,908 |            23.89% |                                    840 |            24.85% |
| `CHARGES`      |                                2,049 |            25.65% |                                    680 |            20.12% |
| `TRANSFERS`    |                                1,127 |            14.11% |                                    400 |            11.83% |
| `TOPUPS`       |                                  941 |            11.78% |                                    360 |            10.65% |
| `ACCOUNT`      |                                  808 |            10.12% |                                    360 |            10.65% |
| `FRAUD`        |                                  639 |             8.00% |                                    240 |             7.10% |
| `CASH`         |                                  515 |             6.45% |                                    200 |             5.92% |
| `OUT_OF_SCOPE` |           0 *(100 in `val.csv`)* |             0.00% |                                    300 |             8.88% |
| **Total**  |                      **7,987** | **100.00%** |                        **3,380** | **100.00%** |

- **Why training and frozen test differ:** Banking77 train has unequal intent sizes (28–150 after splitting), whereas Banking77 test has a uniform 40 messages per intent (3,080 total), and `frozen_test.csv` appends 300 `OUT_OF_SCOPE` messages from CLINC150.
- **Smallest queue:** `CASH` (515 messages, 6.45%), followed closely by `FRAUD` (639 messages, 8.00%). Smaller queues receive fewer training examples and lower prior probability in unweighted classifiers, which raises false-negative risk—especially dangerous for `FRAUD`, where each misrouted fraud message costs Rs 2,040.

## 3. Message length

Measured in whitespace-separated words on `data/wordcloud/train.csv` (7,987 rows):

- **Shortest:** 2 words | **Median:** 10 words | **95th percentile:** 30 words | **Longest:** 78 words.
- **Five shortest messages (2 words each):** `"Cancel Transaction"`, `"passcode retrieval"`, `"Lost password"`, `"Transfer declined."`, `"Supported countries"`.
- **Five longest messages (66–78 words):** e.g., 78 words (`"Hi! I'm a university student studying abroad and I noticed that when I was tryin..."`), 70 words (`"You will hear back from us about your verification results in 10 minutes to a on..."` and `"It can take between 10 minutes to an hour before you hear back from us about the..."`), 69 words (`"Hello-Can you please help me get a refund from this merchant?  I ordered a produ..."`), 66 words (`"My account shows I have been charged twice for the same meal. How do I get the s..."`).
- **System handling:** Short 2-word messages carry little context and are routed to `HUMAN` when confidence falls below the operating threshold; empty or whitespace-only inputs always return `HUMAN`. Long messages up to 78 words are handled without truncation by TF-IDF and within standard neural sequence limits.

## 4. Repeats and conflicts

- **Normalization rule (`tools/make_split.py` & `client/accept.py`):**
  `re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()`
- **Repeats and conflicts:** Across raw `data/raw/banking77_train.csv` (10,003 rows), there are **31** repeated normalized messages and **1** intent conflict: `"has my top up gone through"` appears under both `top_up_reverted` and `pending_top_up` (both map to the `TOPUPS` queue). Inside `data/wordcloud/train.csv` (7,987 rows), `client/accept.py leaks` reports **28** repeated normalized texts.
- **Handling:** All copies of any normalized text were kept on the same side of the train/validation split (`tools/make_split.py`) so zero validation texts leak into training. In addition, 20 training messages that matched `frozen_test.csv` were moved to `data/wordcloud/train_exclusions_test_overlap.csv` (recorded in `docs/DECISIONS.md` `DEC-002`).

## 5. Overlaps between sets

Output of `python client/accept.py leaks --train data/wordcloud/train.csv --val data/wordcloud/val.csv`:

```text
Leak check: 7987 training rows, 2096 validation rows (text compared after lower-casing and removing punctuation)
-------------------------------------------------------------------------------------------------
Validation rows whose text also appears in training: 0   PASS
Rows of field_a.csv that appear in training: 0   PASS
Rows of field_b.csv that appear in training: 0   PASS
Repeated texts inside training: 28   (for your data audit)
Training texts that also appear in the frozen test: 0   (decide what to do, and record it)
-------------------------------------------------------------------------------------------------
Leak check passed
```

- **Split construction (`tools/make_split.py`):** `VAL_FRAC = 0.20`, `SEED = 42`, stratified across the 77 Banking77 intents (not the 7 queues). Messages were grouped by normalized text before splitting so repeats stay on one side, and 100 `OUT_OF_SCOPE` messages from `data/oos_val.csv` were appended to `val.csv` (giving 2,096 validation rows).
- **Frozen-test overlap:** 20 raw Banking77 train rows matched `data/frozen_test.csv`; those 20 rows were excluded into `data/wordcloud/train_exclusions_test_overlap.csv`, leaving **0** overlaps between `data/wordcloud/train.csv` and `data/frozen_test.csv`.

## 6. A 50-message read for label quality

- **Status:** Open (due Wed 9 Dec 2026) — Role 1 (Harshal Patil) and Role 3 (Vasudev Kamath Mundkur) to draw 50 training messages with a fixed seed, independently mark `agree` / `disagree` / `unsure` against `client/queues.md` and `client/intent_to_queue.csv`, and record the agreement rate and ceiling implication here.

## 7. What the data lacks for an Indian bank

- **Zero-count Indian banking terms in `data/wordcloud/train.csv`:**
  `upi`: 0, `neft`: 0, `rtgs`: 0, `imps`: 0, `rupee`: 0, `rupees`: 0, `rs`: 0, `inr`: 0, `aadhaar`: 0, `pan`: 0, `kyc`: 0, `ifsc`: 0, `otp`: 0.
- **Missing context:** Banking77 is UK/Europe-oriented English (`£`/`€`, contactless/PIN/IBAN phrasing) and lacks Indian payment rails, INR currency, KYC/Aadhaar/PAN workflows, and Hinglish/informal phrasing.
- **How Field Sample B tests this gap:** `data/field_b.csv` collects real messages written by people outside the team (Indian banking context included, independently labelled with `kappa 1.00` in `results/field/b_agreement.txt`). A sharp drop in auto-routing or rise in misroutes/OOS leaks on Field Sample B compared to validation would confirm that the training distribution does not cover real customer phrasing.

## 8. Decisions taken from this audit

| Decision                                                                                                                       | Entry in `docs/DECISIONS.md`                          | Owner                                  |
| ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------- | -------------------------------------- |
| Stratified 80/20 split (`SEED = 42`) with normalized-text grouping to prevent train/val leakage                              | `DEC-001` *(formal entry open, due Wed 9 Dec 2026)* | Harshal Patil (`harshalpatil-IITGN`) |
| Exclude 20 frozen-test overlapping rows (`train_exclusions_test_overlap.csv`) & select 77-intent TF-IDF per-queue thresholds | `DEC-002`                                             | Shivam Singh (`Shiv-25-AI`)          |
