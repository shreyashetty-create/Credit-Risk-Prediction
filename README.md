# 💳 Credit Risk Prediction System

An end-to-end machine learning project for predicting credit risk using the German Credit dataset.

The project combines machine learning, mathematical implementation, model comparison, explainable AI (SHAP), automated testing, and an interactive Streamlit web application into a complete credit-risk prediction pipeline.

Link: [Credit Risk Prediction](https://shreyashetty-create-credit-risk-prediction-srcapp-2iktew.streamlit.app/)
---

## 🚀 Project Overview

Credit-risk assessment is the process of estimating whether an applicant is likely to be considered a good or bad credit risk based on their financial and personal information.

This project builds a complete machine learning pipeline that:

1. Loads and preprocesses credit data
2. Implements Logistic Regression from scratch
3. Trains multiple machine learning models
4. Compares their performance
5. Automatically selects the best production model
6. Generates predictions for new applicants
7. Explains predictions using SHAP
8. Generates model-driven counterfactual suggestions
9. Provides an interactive Streamlit web interface
10. Validates the complete pipeline using automated tests

---

# 🎯 Objectives

The main objectives of this project are:

- Understand the mathematical foundations of machine learning algorithms.
- Implement Logistic Regression from scratch.
- Build a reproducible preprocessing pipeline.
- Train and compare multiple classification algorithms.
- Select the best-performing production model using ROC-AUC.
- Explain individual predictions using SHAP.
- Provide human-readable interpretations of model outputs.
- Generate controlled counterfactual suggestions.
- Build an interactive web application using Streamlit.
- Add automated testing for pipeline reliability.
- Prepare the project for CI/CD and deployment.

---

# 🧠 Machine Learning Models

The project currently evaluates the following models:

### 1. Logistic Regression

Implemented both:

- Logistic Regression from scratch
- Scikit-learn Logistic Regression

The scratch implementation includes:

- Sigmoid activation
- Binary cross-entropy loss
- Gradient descent
- Weight updates
- Bias updates

The scratch implementation is primarily used for understanding the mathematical foundations of the algorithm.

---

### 2. Random Forest

An ensemble of decision trees trained using randomized subsets of data and features.

Random Forest is used as one of the candidate production models because it can capture nonlinear relationships between applicant characteristics.

---

### 3. Gradient Boosting

An ensemble method that builds trees sequentially, where each new tree attempts to correct the errors made by previous trees.

---

# 📊 Model Comparison

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Cross-validation ROC-AUC

The current production-model comparison is:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.795 | 0.811 | 0.921 | 0.863 | **0.8264** | 0.7831 |
| Logistic Regression | 0.760 | 0.774 | **0.929** | 0.844 | 0.8260 | 0.7682 |
| Gradient Boosting | 0.785 | 0.813 | 0.900 | 0.854 | 0.8220 | 0.7814 |

### Current Production Model

**Random Forest**

ROC-AUC:

```text
0.8264
