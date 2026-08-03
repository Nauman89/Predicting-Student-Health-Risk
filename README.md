# Predicting Student Health Risk

A machine learning project built for Kaggle's Playground Series (July 2026): predicting
whether a college student is `fit`, `at-risk`, or `unhealthy` based on lifestyle,
physiological, and psychological survey data.

**This project was built primarily as a learning exercise** -- the goal was to practice
a complete, professional-grade ML workflow end-to-end (exploratory analysis, baseline
modeling, hyperparameter tuning, cross-validation, and final submission), not to
maximize leaderboard rank. The notebook documents that full process, including dead
ends, corrected assumptions, and the reasoning behind each decision -- not just the
final result.

## Results

- **Balanced accuracy: 0.9479**
- Leaderboard: 2038 out of 3356
- 5-fold cross-validation: 0.9485 mean balanced accuracy (std 0.0014), confirming the
  result is stable and not dependent on any single data split

## What this project demonstrates

- **Rigorous, iterative EDA** -- distribution analysis, class-separation checks,
  missingness patterns (including catching a counterintuitive missingness direction),
  multicollinearity checks, and identifying likely artifacts of synthetic data
  generation
- **A proper baseline ladder** before reaching for a complex model -- majority-class
  floor, single/two-feature decision trees, ablation testing to isolate each feature's
  contribution
- **Leakage-safe validation** -- a clean train/validation/test split, with
  hyperparameter tuning and early stopping evaluated only on the validation set, never
  the held-out test set
- **Evidence-based stopping decisions** -- three separate hyperparameter tuning runs
  used to confirm a genuine performance plateau, rather than tuning indefinitely
- **Class-imbalance handling** for a real-world-relevant use case, where missing an
  at-risk student (false negative) is a more costly error than a false alarm
- **Honest documentation of limitations** -- e.g. noting where the dataset's patterns
  look more consistent with synthetic data generation than real-world student behavior,
  and being explicit about what the model's precision/recall tradeoffs mean in practice

## Methodology summary

1. **EDA** -- numeric and categorical feature analysis, class separation, missingness,
   multicollinearity
2. **Baselines** -- majority-class floor (0.333 balanced accuracy) -> two-feature
   decision tree (0.80) -> all-features decision tree (0.88)
3. **Model** -- CatBoost, chosen for its native categorical feature handling given the
   dataset's mix of ordinal and nominal categorical columns
4. **Tuning** -- Optuna-based hyperparameter search (learning rate, depth, L2
   regularization), confirmed to plateau around balanced accuracy 0.948-0.949
5. **Validation** -- 5-fold stratified cross-validation to confirm result stability
6. **Final model** -- retrained on the full training set and used to generate
   predictions for submission

## Repository structure

```
.
├── Predicting_Student_Health_Risk.ipynb   # main notebook
├── models/                                 # saved CatBoost models (.cbm)
├── Data/                                   # not included -- see below
├── .gitignore
└── README.md
```

## Running this notebook

The competition data isn't included in this repo, in line with Kaggle's competition
rules. To run the notebook yourself:

1. Download `train.csv` and `test.csv` from the
   Kaggle website (https://www.kaggle.com/competitions/playground-series-s6e7/data) and place them in a `Data/` folder at the repo root.
2. Install dependencies: `pip install -r requirements.txt` (see below), or install
   individually: `pandas`, `numpy`, `scikit-learn`, `seaborn`, `matplotlib`, `catboost`,
   `optuna`.
3. Open the notebook and run top to bottom. Model-fitting cells default to loading a
   previously-saved model (`run_training=False`) -- set to `True` if you want to
   retrain from scratch (takes several minutes to ~20 minutes depending on the cell).

## Tools

Python, pandas, scikit-learn, CatBoost, Optuna, seaborn/matplotlib.

## About

Built by Nauman Rasheed as part of a self-directed transition into data science and
applied ML, drawing on a background in economics, finance, and business development.
You can hire me for work pertaining to data science by finding me on Upwork ()
