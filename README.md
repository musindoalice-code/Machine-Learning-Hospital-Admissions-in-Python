# Patient Readmission Prediction

### Healthcare Analytics | Python | Machine Learning

## 1. Project Overview

Healthcare providers need reliable information to understand patient outcomes and identify areas where additional attention may be required.

For this project, I explored how machine learning could be used to predict hospital readmission using patient and admission information.

The aim was to investigate whether patterns in the available data could help distinguish between patients who were readmitted and those who were not.

I approached the project by first understanding the dataset, exploring the information it contained, preparing the variables and developing different classification models. I then compared their performance and investigated ways to improve the results.

The project gave me an opportunity to apply Python and machine learning techniques to a healthcare-related problem while learning how to interpret model performance critically.

## 2. Business Problem

Hospital readmissions are an important healthcare consideration because they can affect patient recovery, healthcare resources and the continuity of care.

The question I wanted to investigate was:

**Can patient and admission information be used to predict whether a patient will be readmitted to hospital?**

The analysis focused on exploring whether variables such as length of stay, admission type, number of diagnoses, blood pressure, blood sugar levels and previous admissions could provide useful information for predicting readmission.

## 3. Project Objectives

The main objectives were to:

- Understand the structure and quality of the patient dataset.
- Explore the distribution of patient and admission information.
- Investigate the relationship between available features and readmission.
- Prepare the dataset for machine learning.
- Develop and compare different classification algorithms.
- Evaluate model performance using multiple classification metrics.
- Investigate the effect of class imbalance on model predictions.
- Test whether class weighting could improve the identification of readmitted patients.

## 4. Dataset Description

The project uses a synthetic patient readmission dataset containing 3,000 records and 10 columns.

The dataset includes:

| Variable | Description |
|---|---|
| Patient ID | Unique patient identifier |
| Age | Patient age |
| Gender | Patient gender |
| Admission Type | Type of hospital admission |
| Length of Stay | Number of days spent in hospital |
| Number of Diagnoses | Number of recorded diagnoses |
| Blood Pressure | Recorded blood pressure |
| Blood Sugar Levels | Recorded blood sugar level |
| Previous Admissions | Number of previous admissions |
| Readmission | Patient readmission outcome |

The target variable was `Readmission`, with two possible outcomes:

- 0 = Not readmitted
- 1 = Readmitted

### Readmission Distribution

During exploratory analysis, I examined the distribution of the target variable.

| Outcome | Patients | Percentage |
|---|---:|---:|
| Not readmitted | 2,134 | 71.13% |
| Readmitted | 866 | 28.87% |
| **Total** | **3,000** | **100%** |

This showed that the dataset contained more non-readmission cases than readmission cases.

I considered this imbalance when interpreting the model evaluation results.

## 5. Tools and Technologies

The following tools and libraries were used:

- Python – Data analysis and machine learning.
- Pandas – Data manipulation and preparation.
- NumPy – Numerical operations.
- Matplotlib – Data visualisation.
- Seaborn – Exploratory data visualisation.
- Scikit-learn – Machine learning and model evaluation.
- Databricks / Jupyter Notebook – Development and execution environment.

## 6. Project Methodology

I followed a structured process to move from the original dataset to model evaluation.

### Stage 1: Data Loading and Inspection

I loaded the dataset using Pandas and examined its dimensions, column names, data types and general structure.

I also checked for missing values and duplicates to understand the quality of the available information.

### Stage 2: Exploratory Data Analysis

I explored the dataset to understand the distribution of patient information and readmission outcomes.

Visualisations were used to examine the available variables and identify patterns that could be investigated further.

### Stage 3: Data Preparation

I prepared the dataset for modelling by converting categorical information into numerical representations.

I also removed Patient ID because it is an identifier rather than a meaningful predictive feature.

The target variable was encoded as a binary outcome, with 0 representing no readmission and 1 representing readmission.

### Stage 4: Correlation Analysis

I used correlation analysis and visualisations to examine relationships between numerical variables.

This helped me investigate how the available features related to one another and the target variable.

### Stage 5: Training and Testing

Training, Testing and Feature Scaling

I divided the dataset into training and testing sets using an 80:20 split, resulting in 2,400 training records and 600 testing records.

I used stratified sampling (stratify=y) to maintain the original distribution of the readmission outcome in both datasets.

The training data contained approximately 71.13% non-readmission cases and 28.87% readmission cases. The testing data contained approximately 71.17% non-readmission cases and 28.83% readmission cases.

I then applied StandardScaler to standardise the numerical features. The scaler was fitted on the training data and subsequently used to transform the testing data.

This approach prevented information from the testing dataset from influencing the scaling process and helped avoid data leakage during preprocessing.

### Stage 6: Machine Learning

I developed and compared seven classification algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Classifier
5. K-Nearest Neighbours
6. Naive Bayes
7. Gradient Boosting

The objective was to compare how different algorithms performed when predicting patient readmission.

### Stage 7: Model Evaluation

I evaluated the models using five main performance measures:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

I also examined confusion matrices to understand the number of correct and incorrect predictions made by each model.

## 7. Model Evaluation Results

The initial evaluation revealed that some models achieved relatively high accuracy but struggled to identify patients who were actually readmitted.

The following table presents the original model results alongside the additional class-weighted experiments.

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

*Results are based on the model evaluation outputs from the project.*

## 8. Key Findings

### Finding 1: Accuracy alone did not provide a complete picture

Some models achieved approximately 71% accuracy but recorded zero recall.

Further investigation showed that Logistic Regression, Support Vector Classifier and Naive Bayes predicted every patient in the test dataset as not readmitted.

This helped me understand why accuracy alone can be misleading when working with imbalanced classification problems.

### Finding 2: The Decision Tree performed best among the original models

The original Decision Tree achieved:

- Accuracy: 59.50%
- Precision: 30.11%
- Recall: 30.64%
- F1-score: 30.37%

It performed better than the other original models based on F1-score.

However, it still missed a considerable number of actual readmission cases.

### Finding 3: Class weighting improved Logistic Regression recall

I conducted an additional experiment using class weighting to give greater importance to the minority class during model training.

The weighted Logistic Regression achieved:

- Accuracy: 49.50%
- Precision: 28.04%
- Recall: 47.98%
- F1-score: 35.39%
- ROC-AUC: 0.4924

Recall increased from 0% in the original Logistic Regression model to 47.98%.

This showed that the model identified more actual readmission cases after class weighting was introduced.

However, accuracy decreased and ROC-AUC remained close to 0.50, indicating that the model still had significant limitations.

### Finding 4: Model performance still needs improvement

Although class weighting improved some of the evaluation measures, none of the models demonstrated strong overall predictive performance.

The results showed that additional investigation and model optimisation would be necessary before considering practical application.

## 9. Final Model Selection

Based on the experiments conducted, the weighted Logistic Regression achieved the highest F1-score of 35.39%.

I selected it as the strongest experimental candidate because it provided a better balance between precision and recall than the other models evaluated.

However, its ROC-AUC of 0.4924 indicated that its ability to distinguish between readmission and non-readmission cases remained limited.

For this reason, the model should be viewed as an experimental result rather than a reliable healthcare prediction solution.

## 10. Limitations

There are several limitations to consider:

- The dataset is synthetic and does not represent independently validated hospital records.
- The models showed limited ability to distinguish between readmission outcomes.
- Class imbalance affected the initial prediction results.
- Class weighting improved recall but did not produce strong overall predictive performance.
- Further feature investigation and model optimisation are required.
- The models have not been validated for real-world clinical use.

The predictions should not be used to make clinical decisions or replace professional medical judgement.

## 11. Future Improvements

If I continue developing this project, I would focus on:

- Investigating the predictive value of individual features.
- Examining possible relationships and interactions between variables.
- Testing different classification thresholds using validation data.
- Applying cross-validation for more reliable model comparisons.
- Investigating additional class imbalance techniques.
- Improving model interpretability.
- Testing the approach on independent, appropriately approved real-world data.
- Working with healthcare professionals to assess whether the approach has practical value.

## 12. What I Learned

This project helped me develop practical experience in applying machine learning to a healthcare-related problem.

I gained experience in:

- Loading and inspecting structured datasets.
- Data cleaning and preparation using Pandas.
- Exploratory data analysis and visualisation.
- Categorical encoding and feature scaling.
- Training different classification algorithms.
- Evaluating models using classification metrics.
- Understanding confusion matrices.
- Investigating class imbalance.
- Comparing original and class-weighted models.
- Interpreting results and identifying model limitations.

One of my biggest takeaways was that developing a machine learning model is not simply about achieving the highest accuracy.

It is also about understanding the problem, choosing appropriate evaluation measures, investigating unexpected results and being honest about what the model can and cannot do.

## 13. Conclusion

This project gave me an opportunity to work through a complete machine learning workflow using a healthcare-related dataset.

I started by exploring patient information and understanding the readmission outcome. I then prepared the data, trained seven classification algorithms and compared their performance.

When the initial results showed that several models were failing to identify readmission cases, I investigated the target distribution and tested class weighting as an improvement.

Although the weighted Logistic Regression improved recall, the overall results showed that more work is needed before the model could be considered useful for practical prediction.

The experience strengthened my understanding of Python, exploratory data analysis, classification modelling and model evaluation.

Most importantly, it taught me to look beyond model scores and use the available evidence to explain analytical findings and recommend improvements.

---

**Project:** Patient Readmission Prediction

**Category:** Healthcare Analytics / Machine Learning

**Primary tools:** Python, Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn

**Key skills demonstrated:** Data Preparation, Exploratory Data Analysis, Feature Engineering, Classification, Model Evaluation and Analytical Interpretation.
