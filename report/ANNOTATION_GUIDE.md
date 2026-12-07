# Manual error analysis rubric

Read the full article and gold sentiment toward the specified target. Compare the four selected models' predictions. For incorrect predictions, decide the strongest *plausible* explanation using evidence. Do not infer internal attention or causal mechanisms from one example. When all predictions are correct, use `no_error`; when evidence is unclear, use `uncertain`. For mixed cases, prioritize the strongest explainable failure among incorrect models, and name the affected model(s) in notes. Use `make inspect ID=... DOC=... SPLIT=...` to check actual truncated input before claiming context omission.

| Code | Operational definition |
|---|---|
| entity_confusion | Sentiment toward someone else is attributed to target. |
| quoted_sentiment | A quoted speaker's view may be confused with the author's framing. |
| mixed_sentiment | Positive and negative evidence coexist, making the overall label difficult. |
| missing_context | Necessary evidence is absent from the relevant model's actual input. |
| implicit_sentiment | Evaluation is conveyed by implication/framing rather than explicit evaluative words. |
| neutrality_confusion | Factual reporting or event valence is confused with author attitude. |
| ambiguous_label | A reasonable reader could dispute the provided gold label or its interpretation. Do not relabel the dataset. |
| other | An identifiable alternative explanation; describe it. |
| no_error | All compared models correct; note what makes the case clear. |
| uncertain | Evidence is insufficient to choose a mechanism. |

Fill `primary_category`, optional `secondary_category`, `evidence` (short paraphrase or minimal excerpt), and `notes` (which models failed and why). Don't modify case IDs or assignment columns. Use one primary code per case. If both annotators review the same case, code independently before discussing disagreements. Report primary reviewer counts and agreement on the overlapping subset; distinguish these descriptive case frequencies from population prevalence. Keep article-containing files private.
