# Credit Approval Classification

> 🚧 **Work in progress:** exploratory data analysis is complete; preprocessing pipeline, model training and evaluation are in development.

Predicting whether a credit card application will be **approved or rejected**, using real (anonymised) applications from the UCI Machine Learning Repository. The project is built as an end-to-end proof of concept, from raw data to an evaluated model.

## Problem

*Given a set of applicant characteristics, can we predict whether a credit application will be approved?*

This is a **binary classification** problem. In a credit setting the two possible mistakes have different costs:

- **Approving a risky applicant** can mean a financial loss
- **Rejecting a good applicant** means lost business

So besides accuracy, models will be compared on **precision, recall and F1-score**.

## Data

- Source: [Credit Approval dataset, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/27/credit+approval)
- **690 applications**, **15 features** (A1–A15) and a target column (`+` approved, `-` rejected)
- Feature names are **anonymised** for privacy, so the analysis relies on how each variable behaves statistically, not on what it means
- Mix of categorical, binary and continuous features
- Missing values are stored as `?` instead of being left empty, so pandas doesn't detect them until they are converted to `NaN`

The notebook loads the data directly from the UCI website, so no download is needed.

## Exploratory analysis: key findings

- **Classes are reasonably balanced:** 44.5% approved (307) vs 55.5% rejected (383), so accuracy is a meaningful metric
- **Missing values:** 67 in total, spread across 7 features (A1, A2, A4, A5, A6, A7, A14). With only 690 rows, they will be **imputed** instead of dropping rows
- **Strong outliers:** A15 has an extremely wide spread (standard deviation over 5,000 with a mean around 1,000)
- **No redundant features:** the highest correlation between numerical features is 0.4 (A2–A8), so all features are kept
- **Features that separate the classes** (from box plots):

  ![Numerical features by target](images/numerical_features_by_target.png)

  - **A2:** approved applicants have a slightly higher median (~30 vs ~28)
  - **A8:** rejected applicants cluster near 0, approved ones are spread higher
  - **A11:** rejected applicants are almost all at 0, approved ones are higher and more spread out
- Numerical features are on very different scales, so **scaling** will matter for Logistic Regression and KNN

## Next steps

- [ ] Build a preprocessing `Pipeline`: impute missing values, one-hot encode categorical features, scale numerical features
- [ ] Train and compare **Logistic Regression**, **K-Nearest Neighbours** and **Random Forest** against a majority-class baseline
- [ ] Tune hyperparameters with `RandomizedSearchCV` / `GridSearchCV`
- [ ] Evaluate with cross-validation, confusion matrix, classification report and ROC curve
- [ ] Analyse which features drive the predictions

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Credit_Approval_DS.ipynb
```

## Tools

Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, Jupyter Notebook
