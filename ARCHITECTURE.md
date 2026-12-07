# Architecture

```mermaid
flowchart TD
  DATA[Official CSV splits] --> PRE[Shared target-aware preprocessing and cache]
  PRE --> LR[TF-IDF + LR]
  PRE --> HF[Shared transformer fine-tuning]
  LR --> DEV[Development metrics and predictions]
  HF --> DEV
  DEV --> SELECT[Choose follow-up controls by dev F1]
  SELECT --> ABL[10 controlled follow-up runs]
  ABL --> FREEZE[Freeze selections using dev only]
  DEV --> FREEZE
  FREEZE --> TEST[Official random/fixed test evaluation]
  TEST --> NUM[Charts and metrics]
  TEST --> MAN[Human error analysis]
  NUM --> REPORT[Report]
  MAN --> REPORT
```

## Implementation Overview

| File / function | Explanation |
|---|---|
| `data.py: load_split` | Parse multiline CSV documents; validate IDs and map the three labels to integers. |
| `preprocess.py: select_text` | Head or mention-centered paragraph prioritization; no gold labels. |
| `preprocess.py: prepare_row` | Reserve target/special-token budget, transform target mentions, encode a pair of text sequences. |
| `preprocess.py: cached_rows` | Hash tokenizer, input style, variant, split and file/code digests; reuse encoded inputs across seeds/subsets. |
| `models.py: train_lr` | scikit-learn pipeline: TF-IDF from train only, then logistic regression. |
| `models.py: train_transformer` | AutoModelForSequenceClassification + Trainer; train head and encoder; evaluate each epoch, retain best dev checkpoint. |
| `models.py: predict` | Warm up and run batched inference; return three probabilities. |
| `metrics.py: scores` | Macro F1 = average of the three class F1 scores; each class F1 balances precision and recall. |
| `plan.py: followups` | Rank core transformers by dev macro F1; define controlled ablation IDs. |
| `run.py: execute` | Run each job in its own subprocess; persist status, skip valid completions, keep logs and continue after errors. |
| `run.py: freeze` | Choose winners on development scores; never use test labels to select configurations. |
| `analysis.py: analyze` | Read results; build figures, tables, and stratified review cases. |