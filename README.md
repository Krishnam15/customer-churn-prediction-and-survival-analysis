# Customer Survival Analysis and Churn Prediction

## Problem Statement
Customer churn is a critical business problem across subscription-based industries such as telecom, SaaS, insurance, and media services. Retaining existing customers is significantly more cost-effective than acquiring new ones, making churn prediction and customer lifetime estimation essential for data-driven decision making.

The objective of this project is to:
- Analyze customer churn behavior over time
- Model customer survival probability
- Predict churn risk using machine learning
- Provide explainable insights into why a customer is likely to churn
- Estimate expected customer lifetime value through survival modeling

## Customer Churn Prediction App
<img src = "https://github.com/Krishnam15/customer-churn-prediction-and-survival-analysis/blob/main/app-pic.png">

## Solution Overview
This project combines **survival analysis** and **machine learning–based churn prediction** to model both *when* a customer is likely to churn and *whether* they will churn.

The solution includes:
- Statistical survival analysis to model churn over time
- A supervised machine learning model for churn classification
- Explainability techniques to interpret model predictions
- A Flask-based application to visualize churn risk, survival curves, and customer lifetime value

## Key Components

### 1. Survival Analysis
Survival analysis is used to model the time until a customer churns. This allows analysis beyond binary churn labels by incorporating tenure and time-based behavior.

**Techniques Used**
- Kaplan–Meier survival curves
- Log-rank tests for group-wise survival comparison
- Cox Proportional Hazards regression

**Insights Generated**
- How churn risk evolves over customer tenure
- Identification of customer attributes that significantly impact churn
- Survival and hazard curves for individual customers
- Expected remaining customer lifetime estimation

### 2. Churn Prediction Model
A supervised learning model is used to predict whether a customer will churn based on historical and behavioral features.

**Modeling Approach**
- Tree-based ensemble methods (Random Forest)
- Class imbalance handling through weighted loss
- Hyperparameter tuning using Grid Search with cross-validation
- Strict train–test separation to prevent data leakage

**Performance**
- F1 Score: ~0.62  
- ROC-AUC: ~0.85  

### 3. Model Explainability
To ensure interpretability and trust in predictions, multiple explainability techniques are applied:

- Permutation feature importance
- Partial Dependence Plots (PDP)
- SHAP (SHapley Additive exPlanations) values

These methods help explain both **global feature importance** and **individual customer-level predictions**.

### 4. Customer Lifetime Value Estimation
Customer lifetime value (CLV) is estimated using survival probabilities rather than static heuristics.

Approach:
- Expected customer lifetime is derived from survival curves
- Conservative churn threshold applied to avoid overestimation
- CLV calculated as a function of monthly charges and expected lifetime

## Application Layer
The trained models are deployed using a **Flask web application** that allows users to:

- Input customer attributes
- View churn probability and severity
- Visualize survival and hazard curves
- Inspect SHAP-based explanations
- Estimate expected customer lifetime value

This layer bridges model outputs with business-facing insights.

## Tech Stack

**Programming & Frameworks**
- Python
- Flask

**Data Analysis & Modeling**
- Pandas, NumPy
- scikit-learn
- lifelines (survival analysis)

**Visualization**
- Matplotlib
- SHAP

**Machine Learning**
- Random Forest
- Cox Proportional Hazards Model

## Repository Structure
- Jupyter notebooks for EDA, survival analysis, and modeling
- Saved trained models for inference
- Flask application for deployment and visualization
- Static assets for plots and explanations

## Results & Impact
- Enabled time-aware churn analysis using survival modeling
- Achieved strong churn prediction performance on imbalanced data
- Provided explainable, customer-level insights into churn drivers
- Demonstrated an end-to-end ML workflow from analysis to deployment

## Future Improvements
- Incorporate time-varying covariates in survival models
- Extend churn prediction with gradient boosting models
- Add cohort-level churn monitoring
- Improve UI and deployment scalability
