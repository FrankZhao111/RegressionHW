# Data dictionary and provenance

Both CSV files are copied byte-for-byte from the files supplied with this assignment. Their original collection or synthetic-generation method is not supplied. The period is described as the last year for retail sales and one recent auction; exact calendar dates are unknown.

| Field | Meaning and units | Role |
| --- | --- | --- |
| Sale_Price | Realized retail price, dollars | Regression outcome on the 240 sales |
| Mileage_K | Thousands of miles, e.g. 70 means 70,000 miles | v1 input |
| Age_Years | Age of car at sale, years | v1 input |
| Horsepower | Engine horsepower | v1 input |
| Accident | yes/no from vehicle history | v1 input, yes=1 and no=0 |
| Num_Owners | Number of prior owners | Tested in full model, omitted from selected v1 |
| Lot | Distinct auction lot number | Identifier only |
| Auction_Price | Recorded winning bid, dollars | Decision input only; never a price-model feature |
| Later_Sale_Price | Later retail sale figure from the assignment's market service | Used only to score realized auction profit |
| sale_id | Generated stable 1-based source row number | Trace split and predictions, excluded from model |

No source values are missing and no identical source rows occur. Required inputs are validated and unknown categories are rejected. No imputation, scaling or outlier deletion occurs. The split is random with seed 42, creating 168 training sales and 72 test sales. The 40 auction cars never enter training or model selection. Source-file SHA-256 hashes and installed package versions are recorded in `outputs/run_manifest.json`.
