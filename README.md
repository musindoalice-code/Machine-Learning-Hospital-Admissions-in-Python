# Patient Readmission Prediction

### Healthcare Analytics | Python | Machine Learning

## 1. Project Overview

Hospital readmissions are an important consideration in healthcare because they can affect patient recovery, hospital resources and continuity of care.

In this project, I explored whether patient and admission information could be used to predict hospital readmission using machine learning.

I worked through the process of understanding the dataset, preparing the information, exploring patterns, developing classification models and evaluating their performance.

An important part of the project was investigating why some models achieved relatively high accuracy but failed to identify patients who were actually readmitted.

I then tested class weighting to investigate whether the models could improve their ability to identify readmission cases.

## 2. Business Problem

The project was built around the following question:

**Can patient information be used to predict whether a patient will be readmitted to hospital?**

The analysis considered variables such as:

- Age and gender.
- Admission type.
- Length of hospital stay.
- Number of diagnoses.
- Blood pressure.
- Blood sugar levels.
- Previous admissions.

The objective was to investigate whether these variables contained useful patterns for predicting readmission.

## 3. Project Objectives

- Inspect and understand the dataset.
- Investigate data quality and distributions.
- Explore relationships between patient variables.
- Prepare the data for machine learning.
- Develop and compare classification algorithms.
- Evaluate models using multiple performance measures.
- Investigate the effect of class imbalance.
- Test whether class weighting improves readmission detection.
- Explain the findings and limitations.

## 4. Dataset Description

The project uses a synthetic patient readmission dataset containing 3,000 records and 10 columns.

| Variable | Description |
|---|---|
| Patient ID | Unique patient identifier |
| Age | Patient age |
| Gender | Patient gender |
| Admission Type | Type of hospital admission |
| Length of Stay | Number of days in hospital |
| Number of Diagnoses | Recorded diagnoses |
| Blood Pressure | Recorded blood pressure |
| Blood Sugar Levels | Recorded blood sugar level |
| Previous Admissions | Previous hospital admissions |
| Readmission | Readmission outcome |

The target variable was encoded as:

- 0 = Not readmitted
- 1 = Readmitted

The initial dataset inspection reported no missing values.

### Readmission Distribution

I examined the target variable to understand the balance between the two outcomes.

| Outcome | Number of patients | Percentage |
|---|---:|---:|
| Not readmitted | 2,134 | 71.13% |
| Readmitted | 866 | 28.87% |
| **Total** | **3,000** | **100%** |

The dataset contained more non-readmission cases than readmission cases. This was important when interpreting the model results.

## 5. Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Databricks / Jupyter Notebook

## 6. Project Methodology

### Stage 1: Data Loading and Inspection

I loaded the dataset using Pandas and inspected its dimensions, column names, data types and overall structure.

I also checked for missing values and duplicates to understand the quality of the available data.

### Stage 2: Exploratory Data Analysis

I explored the patient information and readmission outcomes using descriptive statistics and visualisations.

This helped me understand the distribution of the variables and identify areas that required further investigation.

### Stage 3: Data Preparation

I prepared the dataset for modelling by encoding categorical information and converting the target variable into numerical values.

Patient ID was removed because it serves as a record identifier rather than a meaningful predictive feature.

The modelling dataset contained eight features.

### Stage 4: Training and Testing Split

I divided the dataset into training and testing sets using an 80:20 split.

- Training records: 2,400
- Testing records: 600

I used stratified sampling (`stratify=y`) to maintain the distribution of readmission outcomes in both datasets.

The training distribution was:

- Not readmitted: 71.125%
- Readmitted: 28.875%

The testing distribution was:

- Not readmitted: 71.17%
- Readmitted: 28.83%

### Stage 5: Feature Scaling

I used StandardScaler to standardise the modelling features.

The scaler was fitted on the training data only and then applied to the testing data using the same fitted scaler.

This prevented the testing data from influencing the scaling parameters.

### Stage 6: Machine Learning Models

I trained and compared seven classification algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Classifier
5. K-Nearest Neighbours
6. Naive Bayes
7. Gradient Boosting

### Stage 7: Model Evaluation

I used the following measures to evaluate the models:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

I paid particular attention to recall because the project focused on identifying patients who were readmitted.

### Stage 8: Class Weighting Experiment

The initial evaluation showed that several models were predicting every patient as not readmitted.

I investigated the target distribution and introduced class weighting in three additional experiments:

- Weighted Logistic Regression
- Weighted Decision Tree
- Weighted Random Forest

The purpose was to give greater importance to the minority class during model training and investigate whether readmission detection would improve.

## 7. Final Model Comparison

The following table presents the ten model experiments completed.

| Model | Experiment | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | Weighted | 49.50% | 28.04% | 47.98% | 35.39% | 0.4924 |
| Decision Tree | Original | 59.50% | 30.11% | 30.64% | 30.37% | 0.5092 |
| Decision Tree | Weighted | 60.17% | 30.36% | 29.48% | 29.91% | 0.5104 |
| KNN | Original | 64.33% | 24.69% | 11.56% | 15.75% | 0.4900 |
| Gradient Boosting | Original | 71.00% | 42.86% | 1.73% | 3.33% | 0.4869 |
| Random Forest | Original | 69.50% | 14.29% | 1.16% | 2.14% | 0.4734 |
| Random Forest | Weighted | 69.83% | 10.00% | 0.58% | 1.09% | 0.4822 |
| Logistic Regression | Original | 71.17% | 0% | 0% | 0% | 0.4920 |
| Support Vector Classifier | Original | 71.17% | 0% | 0% | 0% | 0.4794 |
| Naive Bayes | Original | 71.17% | 0% | 0% | 0% | 0.4885 |

*Results are from the consolidated model evaluation output. Metrics are rounded to two decimal places, except ROC-AUC.*

## 8. Key Findings

### Finding 1: Accuracy alone was misleading

Three original models achieved 71.17% accuracy but recorded zero precision, recall and F1-score.

Further investigation showed that Logistic Regression, Support Vector Classifier and Naive Bayes predicted all 600 testing records as not readmitted.

The test dataset actually contained 173 readmission cases.

This demonstrated why accuracy alone was not sufficient for evaluating the models.

### Finding 2: The original Decision Tree performed best among the original models

The original Decision Tree achieved an F1-score of 30.37% and recall of 30.64%.

Its confusion matrix showed:

- True negatives: 304
- False positives: 123
- False negatives: 120
- True positives: 53

The model correctly identified 53 of the 173 actual readmission cases.

### Finding 3: Class weighting improved Logistic Regression recall

The weighted Logistic Regression achieved:

- Accuracy: 49.50%
- Precision: 28.04%
- Recall: 47.98%
- F1-score: 35.39%
- ROC-AUC: 0.4924

Compared with the original Logistic Regression, recall increased from 0% to 47.98%.

This showed that class weighting helped the model identify more readmission cases.

However, accuracy decreased and ROC-AUC remained close to 0.50.

### Finding 4: The improvement was not sufficient

The weighted Logistic Regression produced the highest F1-score among the ten experiments.

However, the results still showed limited predictive performance.

The ROC-AUC results across all ten experiments remained close to 0.50, indicating weak discrimination between the two outcomes.

## 9. Final Model Selection

I selected Weighted Logistic Regression as the strongest experimental candidate based on its F1-score of 35.39%.

It also achieved the highest recall of the ten experiments, at 47.98%.

However, its accuracy of 49.50% and ROC-AUC of 0.4924 show that its overall predictive performance remains limited.

The model should therefore not be considered a reliable or production-ready healthcare prediction solution.

## 10. Limitations

- The dataset is synthetic and does not
