

# Decision log

Write each decision on the day you take it, with the numbers that decided it. Each entry follows PROVE, the framework to do from the brief (our construction): which split the numbers came from, what the reference was, the one change, where it was verified, and what you decided. An entry without numbers is an opinion, and the strict PM will say so.

Rules:

1. One entry per decision, numbered DEC-001, DEC-002 and so on. Never edit an old entry; new evidence opens a new entry that refers back to it.
2. Every number names the file the client's scorer wrote it to.
3. The owner writes the entry and a teammate reviews it in the same pull request.
4. List at least three alternatives for the operating point decision, each with its number (requirement R4).

## Index

| ID | Date | Decision in one line | Owner | Reviewed by |
|---|---|---|---|---|
| DEC-000 | Example | Cap message length at 64 tokens | Example | Example |
| DEC-002 | 8 Dec 2026 | Select validation operating policy for TF-IDF baseline | Baseline Owner | Teammate reviewer (PR pending) |
| DEC-003 | 9 Dec 2026 | Replace per-queue cut-offs with the 0.45 cut-off plus the two-cut-off fraud rule | Product and Field Owner | Pending (Baseline Owner) |
| DEC-004 | 11 Dec 2026 | Keep the existing baseline after A1/A2 neural plan comparison | Team review pending | Pending |
| DEC-005 | 10 Dec 2026 | W14 one change: add OUT_OF_SCOPE as class 78 ahead of the DEC-003 policy | Baseline Owner | Pending (Role 3) |

## Entry format

### DEC-000 Cap message length at 64 tokens (EXAMPLE: the decision and its numbers are invented and unrelated to your client terms)

- **Date and owner:** <day>, <name>. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** numbers from validation split v1, `data/splits/val.csv`, unchanged since commit <hash>.
- **R, Reference first:** no cap: 2.4 seconds per epoch, validation loss 0.61 (`results/val/nocap.json`).
- **O, One change:** cap at 64 tokens: 1.6 seconds per epoch, validation loss 0.61 (`results/val/cap64.json`).
- **V, Verified where we did not tune:** field sample A: no change in the share of messages auto-routed.
- **Alternatives eliminated:** cap at 16 tokens (validation loss 0.70, cuts the end off 9% of messages); cap at 128 tokens (2.3 seconds per epoch, no gain over 64).
- **E, Explain and record:** cap at 64 tokens. It saves a third of the training time and loses nothing we can measure. We revisit it if the bank's own messages turn out longer than the training data.
- **What would change this decision:** <the result that would reopen it>.

### DEC-001 <your first decision>

- **Date and owner:**
- **P, Partition:**
- **R, Reference first:**
- **O, One change:**
- **V, Verified where we did not tune:**
- **Alternatives eliminated:**
- **E, Explain and record:**
- **What would change this decision:**

### DEC-002 Select the validation operating policy for the 77-intent TF-IDF baseline

- **Date and owner:** 8 Dec 2026, Shivam Singh (GitHub: Shiv-25-AI). **Reviewed by:** teammate reviewer (record the name and PR number after review).
- **P, Partition:** the client cost model charges Rs 40 for an ordinary misroute and Rs 2,000 extra for a fraud message waiting in the wrong queue, so a fraud leak costs Rs 2,040 (51 times an ordinary wrong route). Fixed split sourced from `wordcloud/with_sl_train.csv` and `wordcloud/with_sl_val.csv`. The validation file already contains 100 `OUT_OF_SCOPE` examples. The main model uses the original `raw_text` column, not the preprocessed `text` column. Twenty training messages duplicated in the frozen-test text were excluded into `data/splits/train_exclusions_test_overlap.csv`; the resulting `data/splits/train.csv` has 7,987 rows and `data/splits/val.csv` has 2,096 rows. `python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv` passes, with zero validation/train text overlap and zero train/frozen-test text overlap.
- **R, Reference first:** the unweighted 77-intent TF-IDF model with word uni- and bi-grams, no stop-word list, and no rejection threshold has validation cost **Rs 22,080.15 per 1,000**, 207 misroutes, 19 fraud messages sent to a wrong queue, 100/100 OOS messages auto-routed, and 100% auto-routing (`results/val/baseline.json`).
- **O, One change:** use a global queue-probability cut-off of **0.45**. Validation cost falls to **Rs 3,583.97 per 1,000**; fraud wrong-queue messages fall to 1/159; OOS auto-routes fall to 5/100; misroutes are 25/1,720 (1.45%); auto-routing is 1,720/2,096 (82.1%). All five client terms pass on validation (`results/val/threshold_0.45.json`).
- **Alternatives eliminated (each number is from the named validation result file):**
  1. **Balanced class weights:** cost Rs 22,099.24; 19 fraud wrong-queue messages; 100 OOS auto-routes; 208 misroutes (`results/val/balanced_argmax.json`). It does not improve the baseline decision.
  2. **Train directly on seven queues:** cost Rs 13,083.97; 11 fraud wrong-queue messages; 28 OOS auto-routes; 90 misroutes (`results/val/ablation_direct_7_queues.json`). It fails the fraud, OOS, misroute and cost limits.
  3. **Remove stop words and apply Porter stemming:** cost Rs 10,402.67; 8 fraud wrong-queue messages; 8 OOS auto-routes; 53 misroutes (`results/val/ablation_stopwords_stemming.json`). It fails the fraud and misroute limits. Negation words such as “not” are important, so the main model keeps them.
  4. **Character 3–5 grams:** cost Rs 5,017.18; 3 fraud wrong-queue messages; 2 OOS auto-routes; 28 misroutes (`results/val/ablation_char_3_5.json`). It narrowly fails the fraud limit.
  5. **Add OUT_OF_SCOPE as class 78:** cost Rs 3,620.23; 1 fraud wrong-queue message; 3 OOS auto-routes; 23 misroutes (`results/val/ablation_oos_78th_class.json`). It passes all validation terms but costs more than the selected per-queue policy.
  6. **Two-cutoff fraud rule:** cost Rs 2,633.59; 0 fraud wrong-queue messages; 5 OOS auto-routes; 33 misroutes (`results/val/fraud_two_cutoffs.json`). It passes all terms, but is slightly more costly than the seven-queue policy.
- **V, Verified where we did not tune:** no frozen-test, field sample A or field sample B data was used to fit models or choose thresholds. The frozen test remains sealed; no `accept.py test` command was run.
- **E, Explain and record:** keep the 77-intent word-level TF-IDF model with no stop-word list and the seven queue-specific thresholds in `config/thresholds.json`. The seven-threshold policy costs **Rs 2,471.37 per 1,000**, has zero fraud wrong-queue messages, 7/100 OOS auto-routes, 29/1,761 misroutes (1.65%), and auto-routes 1,761/2,096 (84.0%); all five client terms pass on validation (`results/val/per_queue_thresholds.json`). The separate two-cutoff fraud rule is retained as a documented, tested policy option; it is not layered on top of the per-queue policy because that combination was not the lowest-cost validation result.
- **What would change this decision:** a later validation-only comparison showing lower cost while still satisfying all five client terms, or evidence from field sample B that the current model's fraud or out-of-scope handling is unsafe. Do not change thresholds using frozen-test results.

### DEC-003 Use the 0.45 cut-off with the two-cut-off fraud rule (revises the choice in DEC-002)

- **Date and owner:** 9 Dec 2026, Sharad (GitHub: sharad-o1). **Reviewed by:** pending, Shivam Singh (Baseline Owner).
- **P, Partition:** validation split `data/splits/val.csv`, 2,096 messages (159 fraud, 100 out of scope). Contents unchanged by the move back into `data/splits/` (commit 18390c9).
- **R, Reference first:** DEC-002's choice, one cut-off per queue: Rs 2,471 per 1,000; 0 fraud messages to a wrong queue; 7 of 100 out-of-scope auto-routed; 29 of 1,761 misroutes (1.65%); 84.0% auto-routed (`results/val/per_queue_thresholds.json`).
- **O, One change:** use one cut-off of 0.45 for all queues, plus the fraud rule: a FRAUD probability of 0.25 or more routes to FRAUD, and from 0.20 to below 0.25 goes to HUMAN. Rs 2,634 per 1,000; 0 fraud messages to a wrong queue; 5 of 100 out-of-scope auto-routed; 33 of 1,746 misroutes (1.89%); 83.3% auto-routed (`results/val/fraud_two_cutoffs.json`). All five client terms pass.
- **V, Verified where we did not tune:** open, 9 Dec. Field samples A and B are not yet scored with this setup, and the frozen test has not been run.
- **Alternatives eliminated:** no cut-off (Rs 22,080; 19 fraud messages to a wrong queue, `results/val/baseline.json`); one cut-off of 0.45 without the fraud rule (Rs 3,584; 1 fraud message to a wrong queue, `results/val/threshold_0.45.json`); one cut-off per queue (Rs 2,471, the reference above).
- **E, Explain and record:** we pay Rs 163 more per 1,000 on validation than per-queue cut-offs. Per-queue cut-offs check fraud only when FRAUD is the top queue; the fraud rule also checks it when another queue scores higher, which matters because a missed fraud costs Rs 2,040. Both setups missed no fraud on validation, so this is a safety margin we have not measured, not a measured gain. Messages with a FRAUD probability below 0.20 can still go to another queue. `src/predict.py` implements this setup using `config/thresholds.json`.
- **Correction to DEC-002:** the stop-word removal and stemming experiment fails only the fraud term. Its misroute rate is 53 of 1,789 (2.96%), within the 3% limit (`results/val/ablation_stopwords_stemming.json`).
- **What would change this decision:** a fraud message sent to a wrong queue on a field sample, or a validation-only comparison showing a setup that keeps the separate fraud check at lower cost.

### DEC-004 Keep the existing baseline after the A1/A2 neural plan comparison

- **Date and owner:** 11 Dec 2026; implementation prepared with Codex, team owner and reviewer pending.
- **P, Partition:** fixed `data/splits/train.csv` (7,987) and `data/splits/val.csv` (2,096, including 100 out of scope). Validation intent loss uses 1,996 labelled rows. `client/accept.py leaks` passes with zero normalized text overlap between train and validation, field A, and field B. No field B or frozen-test evaluation was used for this choice.
- **R, Reference first:** the current 78-class TF-IDF baseline's validation operating point costs **Rs 2,669.85 per 1,000**, has 0 of 159 fraud missed, 3 of 100 out-of-scope messages auto-routed, 31 of 1,733 misroutes, and 82.7% auto-routing (`results/val/w14_oos78.json`). The earlier 77-intent policy cost Rs 2,633.59 (`results/val/fraud_two_cutoffs.json`). Field A fraud misses remained **3 of 90** after the 78-class change (DEC-005; earlier score in `results/field/a_baseline.json`). The pasted neural plan's Rs 2,046 baseline reference is from a different snapshot.
- **O, One change:** train A1, a 100-dimensional mean bag of word embeddings, then A2, the same mean bag with hashed character 2–5 grams and 64-dimensional embeddings. Both use the fixed training settings and 126-point validation search in `docs/NEURAL_PLAN_IMPLEMENTATION.md`; there is no calibration in the routing path.
- **Alternatives and validation numbers:** A1: **Rs 4,246.18**, 1 of 159 fraud missed, 5 of 100 OOS auto-routed, 18 of 1,581 misroutes, 75.4% auto-routing (`results/val/neural/a1_val.json`). A2: **Rs 4,461.83**, 1 of 159 fraud missed, 7 of 100 OOS auto-routed, 35 of 1,600 misroutes, 76.3% auto-routing (`results/val/neural/a2_val.json`). Both pass the five client terms on validation but cost more than the baseline. Existing Model C v2 costs Rs 2,360.69 on validation (`results/val/neural.json`) but misses 5 of 90 field A fraud messages (`results/field/a_neural.json`), more than the baseline's 3; it also does not meet the pasted plan's replacement rule.
- **V, Verified where we did not tune:** at each frozen validation point, A1 misses **15 of 90** field A fraud messages (`results/val/neural/a1_field_a.json`), and A2 misses **13 of 90** (`results/val/neural/a2_field_a.json`). Both exceed the plan's fixed reject bar of 5. Field A cost was not used to choose a threshold or rank the candidates. A1 took 7.96 seconds across 30 training epochs (0.27 seconds per epoch); A2 took 522.22 seconds (17.41 seconds per epoch), measured in their loss CSV files. The unknown-word share is 1.54% on validation and 5.91% on field A. Mean top-queue confidence falls from 0.859 to 0.722 for A1 and from 0.820 to 0.657 for A2 (`results/val/neural/diagnostics.csv`).
- **E, Explain and record:** neither new candidate survives the field A fraud gate, and neither beats the live baseline on validation cost. Keep the current baseline recommendation. The result is valid evidence for R3: the neural candidates, per-epoch losses, stopping rule, curves, saved checkpoints, predictions and client scores are all retained. The existing Model C figures remain separate. Do not score either new candidate on field B or the frozen test as a candidate for replacement.
- **What would change this decision:** a new candidate designed and fixed before field evaluation that passes the fraud reject gate at its validation-selected operating point and beats the baseline by more than Rs 200 per 1,000 without worsening field A fraud misses. Such a run would be a new decision, not a revision of this one.

### DEC-005 W14 one change: add OUT_OF_SCOPE as class 78 ahead of the DEC-003 policy

- **Date and owner:** 10 Dec 2026, Shivam Singh (GitHub: Shiv-25-AI). **Reviewed by:** Role 3, pending, in pull request <#27>.
- **P, Partition:** validation split `data/splits/val.csv`, 2,096 messages (159 fraud, 100 out of scope), unchanged. Training adds `data/oos_train.csv` (100 messages); no validation, field or frozen-test row is used for training.
- **Why this change (W13):** the 30 most confident misroutes of the DEC-003 policy, tagged in `docs/ERROR_SHEET.csv`: two_queues 14, other 6, oos_as_banking 5, one each for two_requests, unseen_word, too_short, label_noise and map_disagreement. Every row cost Rs 40, as no fraud was missed. two_queues is the most frequent but comes from ambiguous gold labels (three "currencies" messages with opposite gold), so it needs a change request, not a model change. oos_as_banking is the only tag that is tied to a client term and fixable with data we hold; it includes the most confident error on the sheet (0.889), which no cut-off can remove. Pricing table: `docs/W14_PREDICTION.md`.
- **Prediction, written before the run** (`docs/W14_PREDICTION.md`): out-of-scope auto-routed 5 → 2 to 3; fraud to a wrong queue stays 0; misroutes 33 → 29 to 31; handed to a person 350 → 360 to 370; cost Rs 2,634 → Rs 2,620 to 2,680. Adoption rule fixed in advance: out-of-scope falls, fraud stays 0, all terms pass, cost rises by no more than Rs 50 per 1,000.
- **R, Reference first:** DEC-003 policy: Rs 2,634 per 1,000; 0 of 159 fraud to a wrong queue; 5 of 100 out of scope auto-routed; 33 of 1,746 misroutes (1.89%); 350 to a person; 83.3% auto-routed (`results/val/fraud_two_cutoffs.json`).
- **O, One change:** 78-class model, HUMAN when P(OUT_OF_SCOPE) is at least the top queue probability, then the DEC-003 fraud rule and 0.45 cut-off unchanged. Rs 2,670 per 1,000; 0 of 159 fraud to a wrong queue; 3 of 100 out of scope auto-routed; 31 of 1,733 misroutes (1.8%); 363 to a person; 82.7% auto-routed. All five terms pass (`results/val/w14_oos78.json`, scored by `client/accept.py score`). Every number landed inside its predicted range.
- **What moved:** 13 messages changed, all to HUMAN. Two were out-of-scope errors (VA02022, which the old policy sent to the fraud desk, and VA02063). Eleven were correct in-scope routes (for example VA00924 "What ATM locations are near me?"). Net: 2 × Rs 40 saved, 13 × Rs 12 added, so Rs +36 per 1,000. Three out-of-scope errors remain (VA02067, VA02086, VA02041), all with confidence above 0.5.
- **V, Verified where we did not tune:** field sample A, 360 messages: fraud to a wrong queue 3 of 90 before and after; misroutes 15 → 13; auto-routed 173 → 170. Field sample B, 40 messages: identical before and after (1 of 8 fraud to a wrong queue, 0 of 4 out of scope auto-routed). The change neither helps nor harms fraud outside validation. The frozen test has not been run.
- **Alternatives eliminated:** fix two_queues by retraining (no: the labels disagree with each other, so we file a change request instead); tune the fraud cut-offs again (already searched in T8, `results/val/fraud_cutoff_search.json`; a guard of 0.25 lets 1 fraud through, so the guard has no slack to give); OUT_OF_SCOPE class with the 0.45 cut-off alone and no fraud rule (Rs 3,620, 1 fraud to a wrong queue, `results/val/ablation_oos_78th_class.json`).
- **E, Explain and record:** the change meets the adoption rule fixed in advance, so Role 2 recommends it. It buys out-of-scope safety (5 → 3 on validation; about 15 → 9 at the frozen test's 300 out-of-scope messages if the rate holds) for Rs 36 per 1,000. It is not yet adopted: `src/predict.py` (Role 4) still loads `models/tfidf_logreg_bundle.joblib`. The candidate is `models/tfidf_logreg_oos78_bundle.joblib`. Adopting it needs Role 4 to change `predict.py` and Role 3 to review, before the Thursday freeze.
- **Open risk this change does not touch:** 13 of 159 validation fraud messages score P(FRAUD) below the 0.20 guard and stay safe only because their top queue is below 0.45 (closest 0.426, 0.421, 0.406). FRAUD-against-rest AUC is 0.996, but recall of FRAUD as top queue is 0.88, the lowest of the seven (`results/val/fraud_auc.json`, `results/val/confusion_7x7.csv`). Field sample A already shows 3 fraud misses. This is the most expensive exposure we have, and the first candidate for Thursday's single change.
- **Correction to the earlier error sheet:** the previous `docs/ERROR_SHEET.csv` was exported from the per-queue policy that DEC-003 replaced, and one row (VA00913) was a hand-over to HUMAN, not a misroute. The sheet is now re-exported from the DEC-003 policy by `src/error_analysis.py`, with the fixed rule: the 30 most confident auto-routed misroutes, highest confidence first.
- **What would change this decision:** Role 3's independent tags putting a different tag first after pricing, or a fraud message reaching a wrong queue with the candidate bundle on any sample.
