# Titanic Survival Prediction - Machine Learning Classification Project

## Overview

This project implements a machine learning classification model to predict passenger survival on the Titanic dataset.

## Objectives

* Perform data preprocessing
* Handle missing values
* Encode categorical variables
* Split data into training and testing sets
* Compare multiple classification algorithms
* Evaluate model performance using standard metrics

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn

## Models Implemented

### 1. Logistic Regression

* Accuracy: 82.12%
* Precision: 79.17%
* Recall: 77.03%
* F1 Score: 78.08%
* ROC-AUC: 87.98%

### 2. Random Forest Classifier

* Accuracy: 83.80%
* Precision: 84.62%
* Recall: 74.32%
* F1 Score: 79.14%
* ROC-AUC: 90.10%

## Cross Validation

Mean Accuracy: 84.07%

## Conclusion

Random Forest achieved the best overall performance with the highest Accuracy, F1 Score, and ROC-AUC value. Therefore, it was selected as the final model for Titanic survival prediction.

## Project Structure

ML-Classification-Project/
├── data/
│ └── Titanic-Dataset.csv
├── ml_classification.py
├── README.md
└── requirements.txt
