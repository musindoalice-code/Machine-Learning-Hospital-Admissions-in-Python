# Patient Readmission Prediction

## Machine Learning Classification Project | Healthcare Analytics

python machine-learning *healthcare-analytics *data-analytics classification *scikit-learn *pandas exploratory-*data-analysis *databricks *predictive-analytics

## 1. Project Overview

Hospital readmissions are an important consideration in healthcare because they can affect patient outcomes, hospital capacity and the cost of providing care.

The purpose of this project was to explore whether machine learning classification models could identify patients who may be readmitted to hospital within 30 days.

Using a synthetic patient dataset, I worked through the data analytics and machine learning process, from data inspection and preparation to model training, evaluation and comparison.

I also investigated how class weighting could affect the models' ability to identify patients in the readmission class.

The results showed that identifying readmissions was challenging with the available dataset. Although some experiments improved recall, overall model performance remained weak. This was an important finding because it demonstrated why accuracy alone is not enough when evaluating a classification model.

## 2. Project Objectives

The main objectives were to:

- Explore patient information and understand the structure of the dataset.
- Investigate the distribution of patients who were and were not readmitted.
- Prepare the data for machine learning.
- Identify the features available for predicting readmission.
- Explore relationships between the available features and the target variable.
- Train and compare different classification algorithms.
- Investigate whether class weighting could improve the identification of readmitted patients.
- Evaluate the models using appropriate classification metrics.
- Identify the limitations of the results and areas for further improvement.

## 3. Dataset Description

The project used a synthetic healthcare dataset containing 3,000 patient records and 10 original columns.

The target variable was `Readmission`, which indicated whether a patient was readmitted within 30 days.

The target variable was converted into binary format:

| Value | Meaning |
|---|---|
| 0 | Not readmitted |
| 1 | Readmitted |

The dataset contained the following target distribution:

| Readmission Status | Number of Patients | Percentage |
|---|---:|---:|
| Not readmitted (0) | 2,134 | 71.13% |
| Readmitted (1) | 866 | 28.87% |
| **Total** | **3,000** | **100%** |

The dataset was imbalanced because the number of patients who were not readmitted was considerably higher than the number who were readmitted.

This imbalance was important when selecting evaluation metrics and comparing model performance.

*Note: The dataset was synthetic and does not represent real patient records.*

## 4. Tools and Technologies

The following tools and Python libraries were used:

- **Python:** Data preparation and machine learning.
- **Pandas:** Data manipulation and analysis.
- **NumPy:** Numerical operations.
- **Matplotlib:** Data visualisation.
- **Seaborn:** Exploratory analysis and correlation heatmap.
- **Scikit-learn:** Data preparation, model training and evaluation.
- **Databricks:** Notebook environment for running the analysis.

## 5. Project Methodology

The project followed a structured machine learning workflow.

### Step 1: Data Loading and Inspection

I started by loading the dataset and examining its structure.

The initial inspection included:

- Checking the number of rows and columns.
- Reviewing column names and data types.
- Examining sample records.
- Checking for missing values.
- Reviewing the distribution of the target variable.

The initial inspection reported no missing values.

This step helped establish the condition of the dataset before carrying out further analysis.

### Step 2: Exploratory Data Analysis

Exploratory Data Analysis (EDA) was used to understand the dataset and identify patterns worth investigating.

The analysis included:

- Examining the distribution of readmission outcomes.
- Reviewing numerical variables.
- Exploring categorical variables.
- Investigating the relationship between patient characteristics and readmission.
- Creating visualisations to support the analysis.

One of the important observations was the imbalance between the two target classes.

This meant that a model could achieve relatively high accuracy by predicting the majority class while failing to identify patients who were actually readmitted.

### Step 3: Data Preparation and Feature Engineering

Before training the models, I prepared the dataset for machine learning.

The preparation process included:

**Removing the Patient ID**

Patient ID was removed because it was an identifier rather than a meaningful patient characteristic for the prediction task.

**Encoding the Target Variable**

The `Readmission` column was converted into binary values:

- 0 = Not readmitted
- 1 = Readmitted

**Encoding Categorical Variables**

I used `pd.get_dummies()` to convert categorical variables into numerical columns that could be used by the machine learning algorithms.

**Final Modelling Features**

After data preparation, the modelling dataset contained eight features:

| Feature | Description |
|---|---|
| Age | Patient age |
| Length of Stay | Number of days spent in hospital |
| Number of Diagnoses | Number of recorded diagnoses |
| Blood Pressure | Recorded blood pressure measurement |
| Blood Sugar Levels | Recorded blood sugar measurement |
| Previous Admissions | Number of previous hospital admissions |
| Gender_Male | Encoded gender category |
| Admission Type_Emergency | Encoded emergency admission category |

These eight features were retained for the modelling experiments.

### Step 4: Correlation Analysis

I conducted correlation analysis to investigate the linear relationships between the available features and the readmission outcome.

The results were:

| Feature | Correlation with Readmission |
|---|---:|
| Age | 0.0295 |
| Length of Stay | 0.0214 |
| Blood Sugar Levels | 0.0167 |
| Gender_Male | 0.0149 |
| Blood Pressure | 0.0104 |
| Number of Diagnoses | 0.0090 |
| Previous Admissions | -0.0073 |
| Admission Type_Emergency | -0.0115 |

All the correlation coefficients were close to zero.

Age had the highest positive correlation at 0.0295, while Admission Type_Emergency had the lowest correlation at -0.0115.

This suggested that the individual features had very weak linear relationships with the readmission outcome.

I retained all eight features rather than removing variables based on correlation alone.

Correlation analysis was used as an exploratory technique. It does not establish causation, and weak individual linear correlations do not necessarily mean that a feature has no predictive value. Nonlinear relationships and interactions between features may also be important.

No formal feature selection process or correlation-based feature removal was performed.

### Step 5: Train-Test Split

The dataset was divided into training and testing sets using an 80:20 split.

| Dataset | Number of Records |
|---|---:|
| Training set | 2,400 |
| Testing set | 600 |
| Total | 3,000 |

I used stratified sampling through `train_test_split(..., stratify=y)`.

This helped preserve the original target-class proportions in both datasets.

The training set contained approximately:

- 71.13% patients who were not readmitted.
- 28.88% patients who were readmitted.

The testing set contained approximately:

- 71.17% patients who were not readmitted.
- 28.83% patients who were readmitted.

The test data was kept separate from model training so that the models could be evaluated on records they had not been trained on.

### Step 6: Feature Scaling

I applied `StandardScaler` to standardise the numerical feature values.

The scaler was fitted using the training data only. The same fitted scaler was then used to transform the testing data.

This helped prevent information from the test dataset from influencing the scaling process.

The final shapes were:

- Training data: 2,400 records and 8 features.
- Testing data: 600 records and 8 features.

### Step 7: Model Training

I experimented with seven classification algorithms to compare their performance.

The original models were:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Classifier (SVC)
5. K-Nearest Neighbours (KNN)
6. Naive Bayes
7. Gradient Boosting

I also conducted three additional experiments using class weighting:

- Logistic Regression (Weighted)
- Decision Tree (Weighted)
- Random Forest (Weighted)

This resulted in ten model experiments.

The purpose was to investigate whether different algorithms and class-weighting approaches could improve the identification of patients in the minority readmission class.

### Step 8: Model Evaluation

I evaluated the models using the following metrics:

**Accuracy**

Measures the proportion of all predictions that were correct.

**Precision**

Measures how many patients predicted as readmitted were actually readmitted.

**Recall**

Measures how many of the patients who were actually readmitted were correctly identified by the model.

**F1-score**

Combines precision and recall into a single metric.

**ROC-AUC**

Measures how well a model distinguishes between the two classes across different classification thresholds.

I also examined confusion matrices to understand the number of correct and incorrect predictions for each class.

For this project, recall and F1-score were particularly important because a model that predicts most patients as not readmitted can still achieve reasonable accuracy while missing readmissions.

## 6. Model Performance Comparison

The following table presents the results from the ten model experiments.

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
| SVC | Original | 71.17% | 0% | 0% | 0% | 0.4794 |
| Naive Bayes | Original | 71.17% | 0% | 0% | 0% | 0.4885 |

## 7. Key Findings

### 7.1 Accuracy Did Not Tell the Full Story

Some models achieved accuracy of approximately 71%.

However, Logistic Regression, SVC and Naive Bayes predicted every test record as not readmitted.

Although these models correctly classified many patients in the majority class, they failed to identify any patients who were actually readmitted.

Their recall and F1-scores were therefore zero.

This demonstrated why accuracy should not be used as the only measure of model performance when working with imbalanced classification data.

### 7.2 Class Weighting Improved Recall in Logistic Regression

The original Logistic Regression model had:

- Accuracy: 71.17%
- Recall: 0%
- F1-score: 0%

After applying class weighting, the results changed to:

- Accuracy: 49.50%
- Recall: 47.98%
- F1-score: 35.39%

This was an improvement in the model's ability to identify patients in the readmission class.

However, the improvement came with a considerable reduction in accuracy.

The model also produced a relatively low precision score of 28.04%, indicating that many patients predicted as readmitted were not actually readmitted.

### 7.3 Decision Tree Performance

The original Decision Tree achieved an F1-score of 30.37%, while the weighted Decision Tree achieved an F1-score of 29.91%.

The weighted experiment did not improve the F1-score or recall.

The original Decision Tree therefore performed slightly better than its weighted version based on these metrics.

### 7.4 Random Forest Performance

The original and weighted Random Forest experiments achieved relatively high accuracy compared with some other models.

However, their recall scores were extremely low:

- Original Random Forest: 1.16% recall.
- Weighted Random Forest: 0.58% recall.

This indicated that both experiments missed almost all actual readmission cases.

Their accuracy scores therefore did not reflect useful performance in identifying the minority class.

### 7.5 ROC-AUC Results

The ROC-AUC values across all ten experiments were close to 0.5.

A value around 0.5 indicates performance close to random discrimination.

This suggested that the models struggled to distinguish between patients who were readmitted and those who were not.

Even though weighted Logistic Regression improved recall, its ROC-AUC remained 0.4924.

This showed that improving recall at the selected classification threshold did not translate into strong overall class discrimination.

## 8. Best Experimental Candidate

Based on the evaluation results, Weighted Logistic Regression was the strongest experimental candidate when comparing F1-score and recall.

| Metric | Weighted Logistic Regression |
|---|---:|
| Accuracy | 49.50% |
| Precision | 28.04% |
| Recall | 47.98% |
| F1-score | 35.39% |
| ROC-AUC | 0.4924 |

It achieved the highest recall and F1-score among the ten experiments.

However, this does not mean it is a reliable prediction model.

Its low precision, reduced accuracy and ROC-AUC close to 0.5 indicate that its predictive performance remains weak.

For this reason, I would treat it as the best experimental candidate from the models tested, rather than a final model suitable for real healthcare use.

## 9. Limitations

There were several limitations to this project.

**Synthetic Dataset**

The dataset was synthetic and may not reflect the complexity, quality or variation of real hospital records.

**Limited Predictive Features**

The modelling process used eight available features. Additional patient history, clinical information, treatment details and other relevant variables might provide further information.

**Weak Correlations**

The correlation analysis showed very weak individual linear relationships between the available features and readmission.

However, this alone does not establish that the features are unsuitable for prediction.

**Class Imbalance**

The dataset contained more patients who were not readmitted than patients who were readmitted. This affected the models' ability to identify the minority class.

**Weak Model Performance**

The ROC-AUC results were close to 0.5, indicating limited ability to distinguish between the two outcomes.

**Further Validation Required**

The experiments were evaluated using a single stratified train-test split. Further validation would be needed to assess how consistently the models perform on different samples.

The results should not be used to make clinical decisions or guide patient treatment.

## 10. Recommendations for Future Improvement

If I were to continue developing this project, I would consider the following improvements:

1. **Improve the dataset:** Investigate additional relevant patient and clinical variables.
2. **Investigate feature relationships:** Explore nonlinear relationships and interactions between features.
3. **Use cross-validation:** Evaluate model performance across multiple data splits rather than relying on a single train-test split.
4. **Investigate classification thresholds:** Examine whether changing the decision threshold can produce a more suitable balance between precision and recall.
5. **Compare additional approaches:** Test other classification methods and imbalance-handling techniques.
6. **Review model errors:** Investigate false positives and false negatives to understand where the models struggle.
7. **Validate on appropriate data:** Test any improved model using suitable, representative and independently validated healthcare data.

Any future model intended for healthcare use would require careful clinical, ethical and technical validation.

## 11. Skills Demonstrated

Through this project, I practised and developed skills in:

- Python programming for data analysis.
- Data inspection and cleaning.
- Exploratory Data Analysis.
- Data visualisation.
- Feature engineering.
- Categorical variable encoding.
- Correlation analysis.
- Stratified train-test splitting.
- Feature scaling.
- Classification model development.
- Model comparison and evaluation.
- Confusion matrix interpretation.
- Handling imbalanced classification data.
- Communicating analytical findings and limitations.

## 12. Conclusion

This project gave me practical experience in applying machine learning to a healthcare-related classification problem.

I worked through the process of preparing a dataset, exploring relationships between variables, training multiple classification algorithms and evaluating their results.

One of the most important findings was that a high accuracy score does not necessarily mean that a classification model performs well.

Some models achieved approximately 71% accuracy but failed to identify any readmitted patients. Applying class weighting to Logistic Regression improved recall, although the overall predictive performance remained weak.

The project reinforced the importance of selecting appropriate evaluation metrics, understanding class imbalance and being transparent about model limitations.

Overall, this was a valuable exercise in developing my practical data analytics and machine learning skills, while learning to communicate results responsibly.

---

## Project Structure

A suggested repository structure is:

```text
Patient-Readmission-Prediction/
│
├── README.md
│
├── notebooks/
│   └── patient_readmission_prediction.ipynb
│
├── data/
│   └── README.md
│
├── visuals/
│   ├── readmission_distribution.png
│   ├── correlation_heatmap.png
│   ├── model_comparison.png
│   └── confusion_matrices.png
│
└── requirements.txt
```

*The structure above is a suggested organisation. Include only files and folders that are actually present in your repository.*

## Project Note

This project was completed for educational and portfolio purposes using synthetic data. It is not a clinically validated system and should not be used to make real patient-care decisions.
