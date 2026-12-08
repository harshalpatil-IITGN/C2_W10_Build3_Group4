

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
