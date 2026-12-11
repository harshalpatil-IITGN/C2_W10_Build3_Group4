# Neural plan experiment (A1 and A2)

The 9 December pasted plan is a design proposal, not the state of this repository. This experiment implements its first two recommended candidates alongside the existing Model C (`src/neural.py`). It does not replace the existing production path or overwrite its saved results.

## Source of truth and fixed setup

- Fixed inputs: `data/splits/train.csv` (7,987 rows), `data/splits/val.csv` (2,096 rows, including 100 out of scope). The 77-intent validation loss uses 1,996 rows. The pasted plan's 8,003 / 2,100 / 2,000 counts describe another snapshot.
- Vocabulary: lowercase ASCII alphanumeric words, built from training text alone; IDs 0 and 1 are padding and unknown. A2 adds fixed, Blake2b-hashed `char_wb` 2–5 grams in 131,072 buckets. It uses the plan's smaller 64-dimensional A2 option to keep the CPU run manageable. There is no vocabulary fitting on validation or field data.
- Both candidates: EmbeddingBag mean pooling, dropout 0.3, 77-intent linear output, unweighted cross-entropy, Adam at 0.001 with weight decay 0.00001, batch 64. A1 has 100-dimensional word embeddings; A2 has 64-dimensional word plus character embeddings. Seed 42, one CPU thread, deterministic PyTorch algorithms.
- Stopping rule, fixed before training: at most 30 epochs; stop after three epochs without a validation loss improvement of at least 0.001; save the weights with the lowest validation loss. Training and validation losses, intent accuracy, mean validation confidence, validation loss row count, and epoch seconds are logged to `results/val/neural/<candidate>_loss.csv`; the corresponding curve marks the kept epoch.
- Routing probabilities are raw softmax scores summed by the official intent-to-queue map. No temperature scaling or fitted calibrator enters this path. The 126 validation points are thresholds 0.10 through 0.95 in steps of 0.05 crossed with seven fraud rules declared in `src/neural_plan.py`. They are evaluated with `client.accept.metrics()` and its five-term verdict. A candidate with no passing point is rejected.
- Field A is scored at each candidate's already frozen validation point and can only reject a candidate if more than 5 of its 90 fraud messages go to a wrong queue. Among survivors, validation cost chooses, with a Rs 200 per 1,000 tie band favoring A1. A new model replaces the current baseline only if it is over Rs 200 cheaper on validation and has no more field A fraud misses than the baseline. Field B and the frozen test are never read by this experiment.

The current baseline reference is Rs 2,669.85 per 1,000 (`results/val/w14_oos78.json`), with 3 of 90 field A fraud missed (DEC-005). The previous 77-intent policy cost Rs 2,633.59 (`results/val/fraud_two_cutoffs.json`). The plan's Rs 2,046 reference belongs to an earlier snapshot and must not be used for a decision on this repository.

On this Windows CPU run, A1 took 7.96 seconds across 30 epochs and A2 took 522.22 seconds. Both passed the five validation terms, but their selected costs were Rs 4,246.18 and Rs 4,461.83. They missed 15 and 13 of 90 field A fraud messages, respectively, so both failed the plan's fixed reject gate. `results/val/neural/choice.json` records that neither replaces the baseline; the full comparison is DEC-004.

## Reproduce

```text
python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv
python src/neural_plan.py --train
python src/neural_plan.py --select
python src/neural_plan.py --model a1 --message "My card was stolen"
python src/neural_plan.py --model a2 --message "My card was stolen"
python -m unittest tests/test_neural_plan.py
```

`--select` can be run from the saved checkpoints without retraining. It writes `choice.json` and candidate field A scores under `results/val/neural/`. A3, H2, A5, and E1 are optional follow-up candidates in the proposal and have not been included in this first comparison. A6 and A7 are explicitly rejected by the plan.

## Limits

The validation set chooses the stopping epoch and operating point, so its selected cost is optimistic. Field A has already influenced earlier work and is only a fixed reject gate here. The field B and frozen-test evaluations belong to a later, locked choice. No field or test message is used to add training examples, choose features, or fit a calibrator.
