# Heart Disease Prediction Using Random Forest and SHAP Analysis

## A Machine Learning Approach

## 1. Introduction

Heart disease is a major global health concern. Machine learning techniques can be used to investigate clinical and demographic variables associated with heart disease and develop predictive models.

This project develops a binary classification model using the Random Forest algorithm to predict the presence of heart disease.

SHAP (SHapley Additive exPlanations) is incorporated to explain the model's predictions and investigate the contribution of individual features.

## 2. Project Objectives

The main objectives are:

1. Collect and prepare the UCI Heart Disease dataset.
2. Perform exploratory data analysis.
3. Develop a Random Forest classification model.
4. Optimize model hyperparameters using cross-validation.
5. Evaluate predictive performance using appropriate classification metrics.
6. Apply SHAP to explain global and individual predictions.

## 3. Dataset

The project uses the Kaggle dataset:

redwankarimsony/heart-disease-data

The dataset is based on the UCI Heart Disease dataset.

It contains clinical and demographic variables such as:

- Age
- Sex
- Chest pain type
- Resting blood pressure
- Cholesterol
- Fasting blood sugar
- Resting electrocardiographic results
- Maximum heart rate
- Exercise-induced angina
- ST depression
- ST segment slope
- Number of major vessels
- Thalassemia

### Target variable

The original target variable is `num`.

It represents heart disease severity, with values from 0 to 4.

For this project, it is converted into a binary target:

- 0: No heart disease
- 1: Heart disease present

## 4. Methodology

The project follows an end-to-end machine learning workflow.

### Data collection

The dataset is downloaded using KaggleHub.

### Data cleaning

Duplicate observations, missing target values, invalid measurements, and unnecessary columns are handled.

### Exploratory data analysis

Statistical summaries and visualizations are used to understand the dataset.

### Feature engineering

Numerical and categorical variables are identified and preprocessed.

### Model development

A Random Forest classifier is developed using scikit-learn.

RandomizedSearchCV is used to optimize hyperparameters through stratified cross-validation.

### Model evaluation

The final model is evaluated using:

- Accuracy
- Precision
- Recall
- Specificity
- F1-score
- ROC-AUC
- Confusion matrix

### Explainable AI

SHAP is used to examine:

- Global feature importance
- Feature contributions
- Individual predictions

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| pandas | Data manipulation |
| NumPy | Numerical computing |
| scikit-learn | Machine learning |
| Matplotlib | Visualization |
| Seaborn | Statistical visualization |
| SHAP | Model explainability |
| KaggleHub | Dataset download |
| joblib | Model persistence |
| pytest | Unit testing |
| Jupyter | Interactive analysis |

## 6. Repository Structure

See the repository directory structure for the complete organization of notebooks, source code, tests, data, models, and reports.

## 7. Installation

Clone the repository:

```bash
git clone https://github.com/MangarAthiek/heart-disease-prediction.git
cd heart-disease-prediction
