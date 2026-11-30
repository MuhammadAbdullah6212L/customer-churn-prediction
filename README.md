# Customer Churn Prediction

## Project Overview
This project uses Machine Learning to predict whether a telecom customer is likely to leave the company (churn) or continue using its services.

The goal is to identify customers who are more likely to churn so businesses can take proactive steps to improve customer retention.

## Dataset
- **Source:** [Telco Customer Churn Dataset – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Original Records:** 7,043
- **Records After Cleaning:** 7,032
- **Features:** Customer demographics, services, contract details, and billing information.
- **Target Variable:** Churn (Yes/No)

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Google Colab

## Project Workflow

1. **Data Cleaning:** Handled missing values, converted data types, and removed unnecessary columns.
2. **Exploratory Data Analysis (EDA):** Analyzed churn patterns across customer demographics, services, contracts, and billing.
3. **Data Preprocessing:** Applied One-Hot Encoding and train-test splitting.
4. **Model Training:** Trained and compared Logistic Regression, Balanced Logistic Regression, and Random Forest.
5. **Model Evaluation:** Evaluated models using Accuracy, Precision, Recall, F1-score, and ROC-AUC.
6. **Threshold Tuning:** Adjusted the classification threshold to improve the detection of potential churn customers.
7. **Model Saving:** Saved the trained model, scaler, threshold, and feature information using Joblib.

## Model Performance

The following models were evaluated:

| Model | Accuracy | Churn Precision | Churn Recall | Churn F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 80% | 65% | 57% | 61% |
| Balanced Logistic Regression | 73% | 49% | 80% | 61% |
| Random Forest | 79% | 63% | 49% | 55% |
| Balanced LR (Threshold 0.4) | 68% | 45% | 87% | 59% |

The scaled Logistic Regression model achieved a **ROC-AUC score of 0.835**.

## Key Findings

- Customer tenure, Total Charges, and Monthly Charges were among the most important features identified by the Random Forest model.
- Customers with month-to-month contracts showed higher churn tendencies.
- Senior citizens had a higher churn rate than non-senior customers in this dataset.
- Threshold tuning increased Churn Recall, helping identify more potential churn customers.

## Model Artifact

The trained model is saved as:

`customer_churn_model.pkl`

It contains:
- Trained Logistic Regression model
- StandardScaler
- Classification threshold
- Expected feature names

## Repository Contents

- `Customer_Churn_Prediction.ipynb` – Complete project notebook, including data analysis, preprocessing, model training, and evaluation.
- `customer_churn_model.pkl` – Saved model artifact.

## Conclusion

This project demonstrates an end-to-end Machine Learning classification workflow for customer churn prediction. Multiple models were trained and evaluated, with particular attention to identifying potential churn customers.

The project highlights the importance of model evaluation, class imbalance handling, and threshold tuning in solving real-world business problems.
