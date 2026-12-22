# Predicting Diabetes Disease Progression

How feature engineering, model complexity and regularization affect **OLS, Ridge and Lasso** regression, compared against Random Forest and Gradient Boosting.

The data is scikit-learn's `load_diabetes` set: 442 patients, 10 baseline measurements (age, sex, BMI, blood pressure and six blood serum measures), and the target is disease progression one year later.

## Method

- 80/20 train/test split (seed 42). Every model is tuned with 10-fold CV on the training set only, and the test set is used once at the end.
- Scaling and feature expansion are done inside scikit-learn `Pipeline`s, so nothing is learned from validation folds.
- Four feature sets: the original 10, degree 2, degree 3, and "powers + pairs".
- To check robustness there is a 50-split repeated nested CV, paired bootstrap confidence intervals on the test set, and a comparison of feature rankings across seven importance measures.

## Key results

| Model | Features | CV RMSE | Test RMSE | Test R² |
|---|---|---|---|---|
| Mean baseline | – | – | 73.2 | −0.01 |
| OLS | original 10 | 55.2 | 53.9 | 0.45 |
| Lasso | original 10 | 55.2 | 53.7 | 0.46 |
| Lasso | powers + pairs | 55.0 | **50.5** | **0.52** |
| Random Forest | original 10 | 56.6 | 52.6 | 0.48 |
| OLS | degree 3 | 592 | 279 | −13.7 |

- **A linear model explains about half the variance.** BMI, s5 (log-triglycerides) and blood pressure are the main predictors under every model.
- **Regularization matters most when there are many parameters per observation.** Unregularized OLS falls apart at degree 3 (285 terms for about 318 patients per fold), while Ridge and Lasso stay close to the linear baseline. On the original 10 features, regularization mainly stabilises the coefficients of the correlated serum measures; it doesn't improve prediction.
- **Nonlinearity is small compared with the noise.** Degree-2 Lasso wins on the test set, but repeated nested CV puts plain OLS first, and the tree ensembles don't beat the linear models.

The full analysis and the answers to six research questions are in [`report.pdf`](report.pdf) and the notebook.

## Files

| File | Contents |
|---|---|
| `diabetes_progression.ipynb` | Full analysis, executed, with plots inline |
| `report.pdf` | 12-page written report |
| `make_report.py` | Builds `report.pdf` from `figures/` and `results/` |
| `figures/`, `results/` | Plots and tables saved by the notebook |
| `requirements.txt` | Pinned package versions |

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace diabetes_progression.ipynb
python make_report.py
```

Python 3.12. The dataset ships with scikit-learn, so nothing needs to be downloaded.
