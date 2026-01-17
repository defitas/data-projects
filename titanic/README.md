# Titanic Survival Prediction — Machine Learning Project

## 📌 Project Overview

This project explores the classic Kaggle dataset **Titanic: Machine Learning from Disaster**, with the goal of predicting passenger survival using supervised machine learning models.

Rather than focusing solely on leaderboard performance, this project emphasizes:

* **preprocessing decisions**
* **robust evaluation using cross-validation**
* **model comparison and interpretation**

The final model achieves approximately **83–84% cross-validation accuracy**, which is near the practical ceiling for this dataset without leakage or dataset-specific hacks.

---

## 📊 Dataset

* Source: Kaggle — *Titanic: Machine Learning from Disaster*
* Samples:

  * Train: 891 rows
  * Test: 418 rows
* Target variable: `Survived` (0 = No, 1 = Yes)

---

## 🧠 Approach & Methodology

### 1️⃣ Data Understanding & Assumptions

Key features considered:

* **Pclass**: Passenger class (ordinal)
* **Sex**: Binary categorical
* **Age**: Continuous (with missing values)
* **Fare**: Continuous (right-skewed)
* **SibSp / Parch**: Family-related counts
* **Embarked**: Port of embarkation
* **Cabin**: Presence / absence
* **Ticket_size**: Number of passengers sharing a ticket

Assumptions were explicitly stated and tested rather than blindly applied.

---

### 2️⃣ Feature Engineering

* Dropped non-informative identifiers (`PassengerId`, `Name`)
* Encoded categorical variables appropriately:

  * Binary encoding for `Sex` and `Cabin`
  * One-hot encoding for `Embarked`
* Created a `Ticket_size` feature to capture group travel patterns
* Preserved ordinal meaning for `Pclass`

---

### 3️⃣ Handling Missing Values

* **Fare** (1 missing value in test set):

  * Imputed using median (robust to skewness)
* **Age** (many missing values):

  * Used **group-based median imputation by passenger class**
  * This preserves realistic age distributions and avoids collapsing variance

---

### 4️⃣ Scaling & Data Leakage Prevention

* Applied feature scaling **only where necessary**
* Used **Scikit-learn Pipelines** to ensure scaling occurs **inside cross-validation folds**
* Prevented data leakage by separating preprocessing logic from model evaluation

---

## 🤖 Models Evaluated

The following models were trained and evaluated using **5-fold cross-validation**:

| Model               | CV Mean Accuracy | CV Std Dev |
| ------------------- | ---------------- | ---------- |
| Logistic Regression | ~0.80            | ~0.012     |
| Decision Tree       | ~0.78            | ~0.030     |
| Random Forest       | ~0.81            | ~0.034     |
| XGBoost             | ~0.83            | ~0.026     |
| AdaBoost            | ~0.81            | ~0.023     |
| Gradient Boosting   | ~0.83            | ~0.028     |

---

### 🔧 Hyperparameter Tuning

GridSearchCV was applied to each model. Improvements were marginal for already strong models, indicating diminishing returns.

**Final model selection:**
➡️ **XGBoost**, chosen for its strong performance–variance tradeoff.

---

## 🔍 Model Interpretation

### Feature Importance

Across models, the most influential features were:

* **Sex**
* **Pclass**
* **Age**
* **Fare**
* **Cabin**

XGBoost relied more heavily on **Pclass and Cabin** compared to Age and Fare.

### Partial Dependence Analysis

Partial dependence plots confirmed intuitive patterns:

* Higher survival probability for **females**
* Higher survival probability for **children**
* Strong survival advantage for **first-class passengers**
* Lower survival for passengers without cabin information

These patterns indicate the model learned **meaningful structure**, not noise.

### SHAP Analysis (Global & Local Interpretability)

To further interpret the final XGBoost model, SHAP (SHapley Additive exPlanations) values were used to quantify each feature’s contribution to individual predictions as well as overall model behavior.

#### Global Explanation

Global SHAP analysis confirms that **Sex** is the dominant driver of survival predictions, followed by **Fare**, **Age**, and **Pclass**. These features consistently exhibit the highest average absolute SHAP values, indicating that they have the greatest influence on the model’s output magnitude.

The SHAP summary plot also reveals the **directional effects** of features:

* Lower values of **Sex** (female) contribute positively to survival predictions, while higher values (male) contribute negatively.
* Higher **Fare** values generally push predictions toward survival, whereas lower fares push toward non-survival.
* Younger **Age** values contribute positively, with survival probability decreasing as age increases.
* Lower **Pclass** values (first class) contribute positively, while higher values (third class) contribute negatively.

---

## 📈 Final Results

* **Cross-validation accuracy:** ~83–84%
* **Kaggle public leaderboard score:** ~77.7%

---

## ⚠️ Limitations

* The dataset is small and historically specific
* Several survival outcomes are inherently unpredictable
* Further gains would require richer contextual features, not more complex models

---

## 🧪 Tools & Libraries

* Python
* pandas, numpy
* scikit-learn
* xgboost
* matplotlib, seaborn
* shap

---

## 🚀 Future Work

* Fully pipeline-based preprocessing (including imputation)
* Application of similar methodology to larger tabular datasets

---

## ✨ Author

This project was built as a learning-focused exercise in **predictive modeling, evaluation discipline, and model reasoning**.

---
