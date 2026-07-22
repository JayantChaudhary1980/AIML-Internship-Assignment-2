# Assignment 2 - Customer Churn Prediction
# Logistic Regression

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ---------- Task 1: Data Understanding ----------

data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("First 5 rows of dataset:")
print(data.head())

print("\nShape of dataset:", data.shape)

print("\nColumn info:")
print(data.info())

# target variable
target = 'Churn'

# TotalCharges is read as object type because of blank strings, need to fix
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')

num_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
cat_features = [col for col in data.columns if col not in num_features + [target, 'customerID']]

print("\nNumerical features:", num_features)
print("Categorical features:", cat_features)
print("Target variable:", target)

# ---------- Task 2: Data Preprocessing ----------

print("\nMissing values:")
print(data.isnull().sum())

# TotalCharges had some blank values which became NaN, fill with median
data['TotalCharges'] = data['TotalCharges'].fillna(data['TotalCharges'].median())

print("\nMissing values after handling:")
print(data.isnull().sum().sum())

# drop customerID, not useful for prediction
data = data.drop('customerID', axis=1)

# encode target variable
data['Churn'] = data['Churn'].map({'Yes': 1, 'No': 0})

# encode remaining categorical columns
le = LabelEncoder()
for col in cat_features:
    data[col] = le.fit_transform(data[col])

print("\nData after encoding:")
print(data.head())

# features and target
X = data.drop('Churn', axis=1)
y = data['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# ---------- Task 3: Model Development ----------

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ---------- Task 4: Model Evaluation ----------

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nAccuracy =", acc)
print("Precision =", prec)
print("Recall =", rec)
print("F1 Score =", f1)
print("\nConfusion Matrix:")
print(cm)

# plot confusion matrix
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Customer Churn")
plt.savefig("confusion_matrix.png")
plt.show()

# Observations:
# 1. The model gives decent accuracy but recall for churn class is usually lower,
#    meaning it misses some customers who actually churned.
# 2. Contract type and tenure seem to be strong indicators of churn based on the data.
# 3. There is some class imbalance since fewer customers churn compared to those who stay,
#    which affects precision and recall values.

# ---------- Task 5: Conclusion ----------

# Conclusion:
# In this assignment we built a Logistic Regression model to predict customer churn
# using demographic and service usage features from the Telco dataset. After
# preprocessing the data (handling missing TotalCharges values and encoding
# categorical columns), the model was trained and evaluated using accuracy,
# precision, recall and F1 score, along with a confusion matrix. Features like
# contract type, tenure and monthly charges appeared to influence churn the most.
# The model performed reasonably well but recall for the churn class was not
# very high, meaning some churned customers were not identified correctly. One
# limitation of Logistic Regression is that it assumes a linear relationship
# between the features and the log-odds of churn, so it may not capture more
# complex, non-linear patterns in customer behavior. Models like Random Forest
# or XGBoost could potentially improve performance on this dataset.