# Patient Readmission Prediction

### Machine Learning | Python | Healthcare Analytics

## Project Overview

Hospital readmissions are an important area of healthcare because they can affect patient recovery, hospital resources and the overall quality of care.

For this project, I worked with a patient readmission dataset to explore whether machine learning could help identify patients who may be readmitted to hospital.

The main objective was to understand the information available in the dataset, prepare it for analysis and build classification models that could predict whether a patient would be readmitted.

I approached the project step by step, starting with data exploration and cleaning before moving into feature preparation, model development and performance evaluation.

## Business Problem

Healthcare providers need to understand the factors associated with patients returning to hospital after receiving care.

The challenge I explored was whether information such as age, admission type, length of hospital stay, number of diagnoses, blood pressure, blood sugar levels and previous admissions could help identify possible readmissions.

The project focused on answering this question:

**Can patient information be used to predict the likelihood of hospital readmission using machine learning?**

## Project Objectives

The objectives were to:

- Understand the structure and quality of the patient dataset.
- Explore patterns within patient and admission information.
- Prepare categorical and numerical variables for machine learning.
- Identify relationships between the available features.
- Develop and compare different classification algorithms.
- Evaluate model performance using appropriate classification metrics.
- Generate predictions for the readmission outcome.

## Dataset Description

The project uses a synthetic patient readmission dataset containing 3,000 records and 10 columns.

The information includes:

| Column | Description |
|---|---|
| Patient ID | Unique patient identifier |
| Age | Patient age |
| Gender | Patient gender |
| Admission Type | Emergency or elective admission |
| Length of Stay | Number of days in hospital |
| Number of Diagnoses | Number of recorded diagnoses |
| Blood Pressure | Recorded blood pressure |
| Blood Sugar Levels | Recorded blood sugar level |
| Previous Admissions | Number of previous admissions |
| Readmission | Whether the patient was readmitted |

The target variable is `Readmission`, which contains two possible outcomes: Yes and No.

For the modelling process, these outcomes were converted into numerical values:

- No = 0
- Yes = 1

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook / Google Colab

## Project Methodology

I followed a structured process to move from raw data to machine learning predictions.

### 1. Data Loading and Inspection

I imported the dataset using Pandas and examined its dimensions, column names, data types and general structure.

I also checked for missing values and duplicate records to understand whether the data required additional cleaning.

### 2. Exploratory Data Analysis

I explored the categorical and numerical variables to understand the distribution of patient information.

I used visualisations to examine:

- Gender distribution.
- Admission type distribution.
- Readmission outcomes.
- Numerical characteristics of patients.

This stage helped me become more familiar with the dataset before building the models.

### 3. Data Preparation and Feature Engineering

I prepared the dataset for machine learning by encoding the target variable and converting categorical predictors into numerical representations.

I also removed Patient ID because it identifies a record rather than providing a meaningful clinical prediction feature.

### 4. Correlation Analysis

I used a correlation matrix and heatmap to examine relationships between the numerical features and the readmission outcome.

This helped me explore whether some variables had stronger relationships with the target than others.

### 5. Feature Scaling and Data Splitting

I separated the dataset into training and testing sets.

The training data was used to develop the models, while the testing data was reserved for evaluating how well they performed on unseen records.

I used StandardScaler to standardise the features, fitting it on the training data before applying it to the testing data to avoid data leakage.

### 6. Machine Learning Models

I explored different classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Classifier
- K-Nearest Neighbours
- Naive Bayes
- Gradient Boosting

The purpose of comparing different algorithms was to understand how their predictive performance differed on the same dataset.

### 7. Model Evaluation

I evaluated model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

I paid particular attention to recall because identifying patients who may be readmitted is an important part of this prediction problem.

### 8. Prediction

After training and evaluating the models, I used the selected model to generate predictions on the testing dataset.

The prediction results were organised into a separate table containing the actual and predicted readmission outcomes.

## Model Evaluation

The following results were recorded during an earlier model evaluation run:

| Model | Accuracy | Recall | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 78.4% | 72% | 0.812 |
| K-Nearest Neighbours | 74.2% | 65% | 0.765 |
| Decision Tree | 81.6% | 78% | 0.843 |

The Decision Tree achieved the strongest results among these three previously reported models.


## What I Learned

This project helped me understand how machine learning can be applied to a healthcare-related problem.

Some of the practical skills I developed include:

- Working with structured datasets using Pandas.
- Investigating data quality before modelling.
- Performing exploratory data analysis.
- Preparing categorical variables for machine learning.
- Understanding the importance of feature scaling.
- Separating training and testing data correctly.
- Training and comparing classification models.
- Interpreting classification performance metrics.
- Using model predictions to support further analysis.

I also gained a better understanding of why accuracy alone is not always sufficient when evaluating a classification model.

## Limitations and Considerations

This project uses synthetic data and is intended for learning and analytical demonstration.

The results should not be interpreted as evidence of clinical effectiveness. The models have not been validated for real hospital environments.

Further work would require independent real-world data, appropriate approvals, clinical expertise and careful evaluation before any practical healthcare application.

## Future Improvements

Possible improvements include:

- Further investigating the most useful predictive features.
- Testing additional classification algorithms.
- Comparing model performance using cross-validation.
- Evaluating class imbalance and different decision thresholds.
- Improving model interpretability.
- Testing the approach on independently validated data.

## Conclusion

This project gave me an opportunity to work through a complete machine learning process using a healthcare-related dataset.

Rather than focusing only on building a model, I worked on understanding the data, preparing it correctly, comparing different algorithms and interpreting their results.

It strengthened my practical experience in Python, data analysis and machine learning, while helping me understand how analytical methods can be applied to problems in healthcare.

---

**Project category:** Healthcare Analytics / Machine Learning

**Skills demonstrated:** Python, Data Cleaning, EDA, Feature Engineering, Classification, Model Evaluation and Data Interpretation.
