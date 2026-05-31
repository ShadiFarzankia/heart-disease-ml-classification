# Heart Disease ML Classification

**Authors:** Shadi Farzankia, Mina Aminpour, Zoha Karimzadeh

An end-to-end machine learning workflow for binary classification of heart disease using clinical patient data. The project covers exploratory data analysis (EDA), preprocessing, model training and tuning, evaluation, and explainable AI (XAI) — all implemented in R with the tidymodels ecosystem.

---

## Dataset

The dataset originates from the **Cleveland Heart Disease Database** and was accessed via [Kaggle](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data). It contains 14 clinically relevant variables collected from patients across five medical centers.

| Variable | Description |
|---|---|
| `age` | Patient age in years |
| `sex` | Biological sex |
| `cp` | Chest pain type (4 categories) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG results |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression (exercise vs. rest) |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels (0–3) |
| `thal` | Thalassemia status |
| `target` | Heart disease severity (0 = healthy; 1–4 = unhealthy) |
| `source` | Hospital / research center |

The original multi-class target is recoded into a **binary outcome** (Healthy vs. Unhealthy) to reflect a clinically meaningful diagnostic task and address severe class imbalance at the extreme severity levels.

---

## Project Structure

```
heart-disease-ml-classification/
├── data/
│   └── heart.csv         # Raw dataset
├── EDA.Rmd               # Full analysis notebook (R Markdown)
├── EDA.html              # Rendered HTML report
└── ML2.pdf               # Project report (PDF)
```

---

## Workflow

### 1. Data Cleaning & EDA
- Standardize column names (`janitor`)
- Assess missingness with `naniar`; drop columns with > 50% missing values
- Visualize distributions (histograms, bar plots, z-score boxplots)
- Identify continuous vs. categorical-coded numeric variables

### 2. Preprocessing (tidymodels `recipe`)
Applied only to training data to prevent leakage:
1. Remove zero-variance predictors
2. Impute missing values (median for numeric, mode for categorical)
3. Winsorize outliers to the 1st–99th percentile
4. One-hot encode categorical predictors
5. Z-score normalize numeric predictors

### 3. Train / Validation / Test Split
Stratified 60 / 20 / 20 split on the binary target.

### 4. Models
| Model | Notes |
|---|---|
| Logistic Regression | Interpretable linear baseline |
| Random Forest | Ensemble; `mtry` and `min_n` tuned via space-filling grid |
| SVM (RBF kernel) | Non-linear; `cost` and `rbf_sigma` tuned |

All models share the same preprocessing recipe via tidymodels `workflow()`.

### 5. Tuning & Evaluation
- **Resampling:** Stratified 5-fold cross-validation
- **Tuning:** Space-filling grid search (25 configurations per model)
- **Selection criterion:** ROC AUC
- **Test metrics:** Accuracy, κ, Sensitivity, Specificity, Precision, Recall, F1, ROC AUC, PR AUC, Log Loss

### 6. Explainability (DALEX / ingredients)
Applied to the finalized Random Forest and SVM models:
- **Global feature importance** — permutation-based importance (30 repetitions)
- **Partial Dependence Plots (PDP)** — marginal effect of `age`
- **Local explanations (SHAP / Break Down)** — per-patient prediction breakdown

---

## Key Results

| Model | ROC AUC (CV) | Test Accuracy | Notes |
|---|---|---|---|
| Logistic Regression | ~0.898 | ~0.82 | Lowest log loss; strong baseline |
| Random Forest | ~0.900 | Best overall | Highest F1 & sensitivity |
| SVM (RBF) | ~0.902 | Competitive | Lower sensitivity; no clear advantage |

**Random Forest** was selected as the best model, offering the strongest balance between sensitivity and specificity.

**Top predictors** (consistent across both models):
1. Chest pain type (`cp`)
2. Exercise-induced angina (`exang`)
3. Data source (`source`)
4. Sex (`sex`)

---

## Requirements

- R ≥ 4.1
- Packages (auto-installed by the notebook):
  `tidyverse`, `janitor`, `skimr`, `naniar`, `corrplot`, `tidymodels`, `themis`, `doParallel`, `vip`, `DALEX`, `DALEXtra`, `ingredients`, `iBreakDown`, `broom`

---

## Reproducing the Analysis

Open `EDA.Rmd` in RStudio and click **Knit**, or run from the R console:

```r
rmarkdown::render("EDA.Rmd")
```

The rendered HTML report is already available at [EDA.html](EDA.html).

---

## References

1. Detrano et al. (1989). *International application of a new probability algorithm for the diagnosis of coronary artery disease.* American Journal of Cardiology, 64(5), 304–310.
2. Kaggle. *Heart Disease Dataset.* https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data
3. Kuhn & Wickham (2020). *Tidymodels.* https://www.tidymodels.org/
4. Biecek & Burzykowski (2021). *Explanatory Model Analysis.* Chapman and Hall/CRC.
5. Molnar (2023). *Interpretable Machine Learning.* https://christophm.github.io/interpretable-ml-book/
