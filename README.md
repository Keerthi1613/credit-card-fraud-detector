Credit Card Fraud Detection using Machine Learning

Project Overview:
This project implements a Machine Learning model to detect fraudulent credit card transactions.
Credit card fraud is a major financial problem worldwide. The goal of this system is to automatically classify transactions as Genuine (0) or Fraudulent (1), helping improve financial security and prevent monetary losses.

Objective:
To build a Binary Classification model that predicts whether a transaction is:
0 → Genuine Transaction
1 → Fraudulent Transaction

Dataset Information:
Source: Kaggle – Credit Card Fraud Detection Dataset
Contains anonymized transaction data

Features:
Time
Amount
V1 to V28 (PCA-transformed features)

Target Column:
Class
0 = Normal
1 = Fraud

Machine Learning Details:
Type: Supervised Learning
Problem Type: Binary Classification
Algorithm Used: Logistic Regression
Class Imbalance Handling: class_weight='balanced'
Feature Scaling: Applied on Amount column using StandardScaler.

Steps Performed:
Loaded dataset using Pandas.
Checked dataset shape and class distribution.
Separated features (X) and target (y).
Applied feature scaling.
Split dataset into:
80% Training Data
20% Testing Data
Trained Logistic Regression model.

Evaluated model using:
Accuracy:97.5%
Confusion Matrix:[[55462  1402]
                  [    8    90]]
Classification Report

Model Evaluation:
The model performance was evaluated using:
Accuracy Score
Confusion Matrix
Precision, Recall, and F1-Score
In fraud detection, minimizing False Negatives is very important because missing a fraud transaction can cause financial loss.

Real-World Applications:
Banking fraud detection systems
Online payment security
E-commerce transaction monitoring
Financial cybersecurity systems

How to Run the Project:
Clone the repository:
git clone https://github.com/keerthi1613/credit-card-fraud-detector.git

Install required libraries:
pip install pandas numpy scikit-learn matplotlib seaborn
Download the dataset from Kaggle and place creditcard.csv in the project folder.
Run the model:
python fraud_model.py

Conclusion:
This project demonstrates how Machine Learning can be used in real-world financial systems to detect fraudulent transactions. By handling class imbalance and applying classification techniques, the model helps improve banking security and reduce fraud risks.
