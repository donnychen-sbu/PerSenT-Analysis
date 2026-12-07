# PerSenT official CSVs (not redistributed)

`make data` downloads train.csv, dev.csv, random_test.csv, fixed_test.csv from the data repository linked by https://github.com/StonyBrookNLP/PerSenT . It validates the required columns and document IDs. If GitHub downloads are blocked, download those four files manually from https://github.com/MHDBST/PerSenT and put them here. The raw URLs are `https://raw.githubusercontent.com/MHDBST/PerSenT/main/<filename>`.

The pipeline uses DOCUMENT_INDEX, TARGET_ENTITY, DOCUMENT and TRUE_SENTIMENT. TITLE is for manual review only; MASKED_DOCUMENT is used as an optional mention-location aid when paragraph alignment holds. Paragraph sentiment labels are ignored in training and inference. The CSV files and locally generated article-containing annotations are not intended for public redistribution. `manifest.json` stores SHA-256 hashes for consistency across both computers.
