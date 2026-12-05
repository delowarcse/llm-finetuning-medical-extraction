Documents: 200 (BC5CDR test split, same documents for every system). F1 with 95% bootstrap CI.

| System | Chemical F1 | Disease F1 | Relation F1 | Valid JSON | Hallucinated names | Tokens out | s / doc |
|---|---|---|---|---|---|---|---|
| zero-shot | 0.484 (0.430-0.526) | 0.274 (0.240-0.309) | 0.161 (0.121-0.210) | 99.0% | 6.9% | 73 | 9.2 |
| few-shot | 0.357 (0.299-0.412) | 0.237 (0.210-0.265) | 0.151 (0.112-0.195) | 91.5% | 5.6% | 65 | 11.2 |
| lora | 0.761 (0.725-0.794) | 0.642 (0.610-0.671) | 0.364 (0.313-0.420) | 96.5% | 5.4% | 89 | 9.3 |

Paired bootstrap p-values, each system vs **lora** (F1):

| System | chemicals | diseases | relations | entities |
|---|---|---|---|---|
| zero-shot | 0.0005 | 0.0005 | 0.0005 | 0.0005 |
| few-shot | 0.0005 | 0.0005 | 0.0005 | 0.0005 |

Precision / recall:

| System | Chem P / R | Disease P / R | Relation P / R |
|---|---|---|---|
| zero-shot | 0.727 / 0.362 | 0.598 / 0.178 | 0.190 / 0.140 |
| few-shot | 0.845 / 0.226 | 0.500 / 0.155 | 0.194 / 0.123 |
| lora | 0.853 / 0.686 | 0.656 / 0.629 | 0.538 / 0.275 |

Most frequent errors of **lora**:

| Missed | Spurious |
|---|---|
| disease: toxicity (10) | disease: hypertension (5) |
| disease: cancer (6) | disease: death (4) |
| disease: neurotoxic (5) | disease: injury (3) |
| chemical: sodium (5) | disease: relapsed/refractory multiple myeloma (2) |
| chemical: cholesterol (3) | disease: motor fluctuations (2) |
| chemical: creatine (3) | disease: renal failure (2) |
| chemical: triglyceride (3) | disease: cardiovascular complications (2) |
| disease: nephropathy (3) | disease: contrast-induced nephropathy (2) |
| disease: seizures (3) | disease: hypertensive (2) |
| chemical: ca (3) | disease: degeneration (2) |
| disease: seizure (3) | disease: cholesterol deficiency (2) |
| disease: pain (3) | disease: seizure (2) |
| chemical: gaba (3) | disease: mortality (2) |
| chemical: glutamate (3) | disease: toxicity (2) |
| disease: ulcers (2) | disease: stress ulcers (1) |
