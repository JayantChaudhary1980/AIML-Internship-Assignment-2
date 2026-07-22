# Customer Churn Prediction using Logistic Regression

**Name:**
Jayant Chaudhary

**Application No.:**
IN26011386

**University Registration No.:**
23BCE10085

**University:**
VIT Bhopal University

**Internship:**
Artificial Intelligence and Machine Learning Internship – Batch 2(B) - 6:00 PM - 8:00 PM

## Objective
To predict whether a telecom customer is likely to churn (leave the company) using Logistic Regression, based on demographic information and service usage data.

## Dataset Link
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Libraries Used
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

## Methodology
1. Loaded the dataset and checked first 5 rows, shape and column info.
2. Identified numerical features (tenure, MonthlyCharges, TotalCharges), categorical features (gender, Partner, Contract, PaymentMethod, etc.) and the target variable (Churn).
3. Checked for missing values. Found 11 blank values in TotalCharges (converted to NaN) and filled them with the median.
4. Dropped customerID column since it's not useful for prediction.
5. Encoded the target variable (Yes/No to 1/0) and all categorical columns using Label Encoding.
6. Split data into 80% train and 20% test (5634 training rows, 1409 testing rows).
7. Trained a Logistic Regression model on the training data.
8. Predicted churn on test data and evaluated using Accuracy, Precision, Recall, F1-Score and Confusion Matrix.

## Results
Accuracy: 0.8148
Precision: 0.6772
Recall: 0.5737
F1 Score: 0.6212

Confusion Matrix:
[[934 102]
[159 214]]

Observations:
- The model achieves good overall accuracy (~81%), but recall for the churn class (57%) is noticeably lower than precision (68%), meaning the model misses a good number of customers who actually churn (159 false negatives).
- Out of all customers predicted to churn, about 68% actually did churn, showing decent precision but room for improvement.
- There is class imbalance in the dataset since fewer customers churn compared to those who stay, which likely affects recall for the minority (churn) class.

## Conclusion
We built a Logistic Regression model to predict customer churn using demographic and service usage features from the Telco Customer Churn dataset. After handling 11 missing values in TotalCharges and encoding all categorical columns, the model was trained and evaluated using accuracy, precision, recall, F1-score and a confusion matrix. The model achieved an accuracy of about 81%, with a precision of 68% and recall of 57%, indicating it is better at avoiding false churn predictions than at catching all actual churn cases. Factors like contract type, tenure and monthly charges likely play a significant role in influencing churn, since customers with shorter tenure and month-to-month contracts tend to leave more often. One limitation of Logistic Regression is that it assumes a linear relationship between features and the log-odds of churn, so it may not fully capture complex, non-linear interactions between features like contract type and tenure. More advanced models such as Random Forest or XGBoost could potentially improve recall and overall performance on this dataset.