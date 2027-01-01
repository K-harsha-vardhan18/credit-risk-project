# Credit risk project

Predicts the chance that a borrower becomes seriously overdue within two years, as a probability that can be trusted rather than just a ranking.

## Results

Scores on 30,000 borrowers kept aside until the end:

| Model | ROC-AUC (95% interval) | PR-AUC | Brier | Calibration error |
|---|---|---|---|---|
| Baseline: average default rate | 0.500 | 0.067 | 0.0624 | 0.000 |
| Logistic regression | 0.855 (0.846–0.864) | 0.380 | 0.0508 | 0.012 |
| **Random Forest (chosen)** | 0.865 (0.857–0.874) | 0.406 | 0.0488 | 0.005 |
| XGBoost | 0.864 (0.856–0.873) | 0.404 | 0.0488 | 0.002 |

**Takeaway:** Random Forest and XGBoost can't be told apart. What improved most over the first version of this project was the probabilities, not the ranking.

![Calibration before and after](results/calibration.png)

## Key decisions

- **Leakage:** the first version cleaned the data before splitting it. Now the split comes first (60% train, 20% calibration, 20% test) and cleaning learns from training rows only. In cross-validation the leak had changed ROC-AUC by about 0.0001, so it was a real mistake but hadn't inflated the scores.
- **`DebtRatio`:** in all 89,999 training rows, this column equals whole dollars of debt ÷ (income + 1). With no income it is just dollars, so the old cap at 1 discarded real information. The debt amount is now rebuilt as its own column. This gained at most 0.0011 ROC-AUC in cross-validation.
- **Calibration:** the old tree models used class weights, which inflated every predicted risk. On the test set, Random Forest's calibration error was 0.253 with the old settings and is 0.005 now. Platt and isotonic calibration were tried on the calibration set and didn't help further, so neither is used.

## Choosing who to approve

| Approve if risk is below | Approved | Default rate among approved | Good borrowers declined |
|---|---|---|---|
| 5% | 67.8% | 1.56% | 28.4% |
| 15% | 88.4% | 3.14% | 8.2% |
| 30% | 94.5% | 4.27% | 3.1% |
| Approve all | 100% | 6.68% | 0% |

The right threshold depends on what a default costs compared with losing a good customer, which this data doesn't say.

## Limitations

- The loss figures assume every loan is $10,000 and is lost entirely on default.
- Model settings were not tuned.
- The data comes from a 2011 competition, so it may not reflect borrowers today.
- It contains 609 exact duplicate rows, which were kept.
- Fairness across age groups was not checked.

## How to run it

1. Download `cs-training.csv` from Kaggle's [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data) competition (free account needed) and put it at `data/cs-training.csv`. It is not committed here.
2. With Python 3.14:

   ```bash
   pip install -r requirements.txt
   python -m src.compare   # cross-validation tables, several minutes
   python -m src.final     # final scores and chart, a minute or two
   python -m pytest
   ```

`credit_risk_analysis.ipynb` is a short walkthrough. Every score above is in `results/`.
